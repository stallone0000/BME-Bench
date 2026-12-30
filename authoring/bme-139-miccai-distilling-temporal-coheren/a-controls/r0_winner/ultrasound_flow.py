import cv2
import numpy as np
from scipy import ndimage


def _coordinates(shape):
    y, x = np.indices(shape, dtype=np.float32)
    return np.stack((x, y))


def _basis(grid, shape, degree):
    """Legendre modes on the fixed aperture, with coordinates in x, y order."""
    height, width = shape
    x = 2 * grid[0] / max(width - 1, 1) - 1
    y = 2 * grid[1] / max(height - 1, 1) - 1
    px = [np.ones_like(x), x]
    py = [np.ones_like(y), y]
    for n in range(2, degree + 1):
        px.append(((2 * n - 1) * x * px[-1] - (n - 1) * px[-2]) / n)
        py.append(((2 * n - 1) * y * py[-1] - (n - 1) * py[-2]) / n)
    return np.stack([px[i] * py[n - i] for n in range(degree + 1)
                     for i in range(n, -1, -1)], axis=-1)


def _texture(image, blur, highpass=2.8):
    low = ndimage.gaussian_filter(image, blur)
    centered = low - ndimage.gaussian_filter(low, highpass)
    power = ndimage.gaussian_filter(centered * centered, 5.0)
    floor = max(float(np.median(power)) * 0.14, 1e-7)
    return centered / np.sqrt(power + floor)


def _spline(image):
    # The spline extends beyond the last observed samples for interpolation
    # near the boundary. The fitting weights exclude those extrapolations.
    padded = np.pad(image, 8, mode="edge")
    return ndimage.spline_filter(padded, order=5, output=np.float32, mode="nearest")


def _sample_spline(coefficients, locations):
    return ndimage.map_coordinates(
        coefficients, locations[::-1] + 8, order=5, mode="nearest", prefilter=False)


def _initial_motion(previous, current, grid, modes):
    # The dense initializer only supplies the affine modes. The fine fit
    # estimates displacements directly from the original float-valued data.
    def encode(image):
        return np.clip(127 + 39 * image, 0, 255).astype(np.uint8)

    displacement = cv2.calcOpticalFlowFarneback(
        encode(current), encode(previous), None, 0.5, 3, 23, 4, 7, 1.5, 0)
    observed = -displacement[3:-3, 3:-3].reshape(-1, 2)
    affine = modes[3:-3, 3:-3, :3].reshape(-1, 3)
    coef = np.linalg.lstsq(affine, observed, rcond=None)[0]
    # Re-express the current-grid affine field in midpoint coordinates.
    scale = (np.array(grid.shape[:0:-1]) - 1) / 2
    linear = coef[1:].T / scale
    midpoint = np.linalg.inv(np.eye(2) - 0.5 * linear)
    result = np.zeros((modes.shape[-1], 2), np.float32)
    result[1:3] = (midpoint @ linear * scale).T
    result[0] = midpoint @ coef[0]
    return result


def _translation(previous, current, modes):
    height, width = previous.shape
    window = np.sqrt(np.outer(np.hanning(height), np.hanning(width)))
    old = np.fft.rfft2(previous * window)
    new = np.fft.rfft2(current * window)
    correlation = np.fft.fftshift(np.fft.irfft2(new * old.conj(), s=previous.shape))
    y0, x0 = height // 2, width // 2
    ry, rx = min(24, y0), min(24, x0)
    search = correlation[y0 - ry:y0 + ry + 1, x0 - rx:x0 + rx + 1]
    iy, ix = np.unravel_index(search.argmax(), search.shape)
    result = np.zeros((modes.shape[-1], 2), np.float32)
    result[0] = ix - rx, iy - ry
    return result


def _match_cost(previous, current, grid, modes, coef):
    displacement = (modes @ coef).transpose(2, 0, 1)
    a = ndimage.map_coordinates(previous, (grid - displacement / 2)[::-1], order=1)
    b = ndimage.map_coordinates(current, (grid + displacement / 2)[::-1], order=1)
    margin = max(3, min(12, min(previous.shape) // 6))
    error = (a - b)[margin:-margin, margin:-margin]
    return np.mean(np.minimum(error**2, 3.0))


def _refine(previous, current, grid, modes, coef, iterations, stiffness):
    height, width = previous.shape
    modes_flat = modes.reshape(-1, modes.shape[-1])
    # Quartic modes explain broad bends while the penalty keeps their
    # derivatives small where the image supplies little information.
    penalty = np.array([
        (0, 0), (0.01, 0.01), (0.01, 0.01),
        (22., 0.18), (28., 24.), (22., 15.),
        (48., 1.6), (85., 70.), (85., 70.), (48., 55.),
        (80., 8.), (100., 100.), (120., 120.), (100., 100.), (80., 70.)
    ], dtype=np.float32) * stiffness
    prior = 3.0 * penalty[:len(coef)].ravel()
    margin = np.array([width - 1, height - 1], dtype=np.float32)[:, None, None]
    prev, now = map(_spline, (previous, current))
    prev_grad = [_spline(np.gradient(previous, axis=axis)) for axis in (1, 0)]
    now_grad = [_spline(np.gradient(current, axis=axis)) for axis in (1, 0)]
    for _ in range(iterations):
        displacement = (modes @ coef).transpose(2, 0, 1)
        earlier = grid - 0.5 * displacement
        later = grid + 0.5 * displacement
        a = _sample_spline(prev, earlier)
        b = _sample_spline(now, later)
        residual = (b - a).ravel()
        gradient = np.stack([
            0.5 * (_sample_spline(da, earlier) + _sample_spline(db, later))
            for da, db in zip(prev_grad, now_grad)], axis=-1).reshape(-1, 2)
        jac = (modes_flat[:, :, None] * gradient[:, None, :]).reshape(residual.size, -1)
        edge = np.minimum(np.minimum(earlier, later),
                          margin - np.maximum(earlier, later)).min(axis=0)
        valid = np.clip((edge - 1.5) * 0.5, 0, 1).ravel()
        samples = residual[valid > 0]
        if not samples.size:
            break
        noise = max(float(np.median(np.abs(samples))) * 1.6, 0.1)
        weight = valid / np.sqrt(1 + (residual / (2 * noise)) ** 2)
        weighted = jac.T * weight
        hessian = weighted @ jac
        # A clear non-affine displacement can overcome the smoothness prior.
        effective_prior = prior / np.sqrt(1 + (coef.ravel() / 0.2)**2)
        hessian.flat[::hessian.shape[0] + 1] += effective_prior + 0.025
        step = np.linalg.solve(
            hessian, -(weighted @ residual + effective_prior * coef.ravel()))
        step = step.reshape(coef.shape)
        change = np.max(np.abs(modes @ step))
        coef += step * min(0.85, 2.0 / max(float(change), 1e-6))
        if change < 0.004:
            break
    return coef


def _bounded(displacement):
    """Limit strain and absolute displacement while retaining translation."""
    if not np.isfinite(displacement).all():
        return np.zeros_like(displacement)
    u, v = displacement
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    translation = displacement[:, displacement.shape[1] // 2,
                               displacement.shape[2] // 2, None, None]
    deformation = displacement - translation

    def strain_ok(scale):
        determinant = (1 - scale * ux) * (1 - scale * vy) - scale**2 * uy * vx
        return determinant.min() >= 0.55001 and determinant.max() <= 1.54999

    spread = np.ptp(deformation, axis=(1, 2)).max()
    scale = min(1., 47.999 / max(float(spread), 1e-6))
    if not strain_ok(scale):
        lower, upper = 0., scale
        for _ in range(16):
            middle = 0.5 * (lower + upper)
            if strain_ok(middle):
                lower = middle
            else:
                upper = middle
        scale = lower
    if scale == 1. and np.abs(displacement).max() <= 24:
        return displacement
    deformation *= scale
    minimum = deformation.min(axis=(1, 2), keepdims=True)
    maximum = deformation.max(axis=(1, 2), keepdims=True)
    bounded = deformation + np.clip(translation, -24 - minimum, 24 - maximum)
    return np.clip(bounded, -24, 24)


def _sweep_fit(textures, pairwise, grid, modes):
    """Refine pair estimates against the texture shared by the sweep."""
    count = len(textures)
    anchor = count // 2
    shape = textures[0].shape
    coordinates = np.broadcast_to(grid, (count, *grid.shape)).copy()

    def field(displacement, points):
        return np.stack([ndimage.map_coordinates(channel, points[::-1], order=1, mode="nearest")
                         for channel in displacement])

    for t in range(anchor - 1, -1, -1):
        points = coordinates[t + 1]
        coordinates[t] = points - field(pairwise[t], points)
    for t in range(anchor + 1, count):
        earlier = coordinates[t - 1]
        current = earlier
        for _ in range(6):
            current = earlier + field(pairwise[t - 1], current)
        coordinates[t] = current

    # Use the same polynomial basis for direct maps to each frame.
    matrix = modes.reshape(-1, modes.shape[-1])
    interior = np.zeros(shape, bool)
    interior[8:-8, 8:-8] = True
    if interior.sum() < 4 * len(matrix.T):
        return pairwise
    coefficients = np.stack([
        np.linalg.lstsq(modes[interior], (points - grid)[:, interior].T, rcond=None)[0]
        for points in coordinates
    ])
    initial = coefficients.copy()
    splines = [_spline(texture) for texture in textures]
    gradients = [[_spline(np.gradient(texture, axis=axis)) for axis in (1, 0)]
                 for texture in textures]
    margin = np.array([shape[1] - 1, shape[0] - 1], np.float32)[:, None, None]
    prior = np.array([
        (.06, .06), (.08, .08), (.08, .08),
        (22., .3), (28., 24.), (22., 15.),
        (48., 2.), (85., 70.), (85., 70.), (48., 50.),
        (80., 8.), (100., 100.), (120., 120.), (100., 100.), (80., 70.)
    ], np.float32).ravel()

    for _ in range(7):
        coordinates = grid + (matrix @ coefficients).transpose(0, 2, 1).reshape(count, 2, *shape)
        aligned = np.stack([_sample_spline(spline, points)
                            for spline, points in zip(splines, coordinates)])
        edges = np.minimum(coordinates, margin - coordinates).min(axis=1)
        valid = np.clip((edges - 2.0) / 3, 0, 1)
        support = valid.sum(axis=0)
        atlas = (aligned * valid).sum(axis=0) / np.maximum(support, 1)
        residual = aligned - atlas
        observed = residual[valid > 0.5]
        if not observed.size:
            return pairwise
        noise = max(float(np.median(np.abs(observed))) * 1.6, 0.08)
        robust = valid / np.sqrt(1 + (residual / (2.1 * noise))**2)
        atlas = (aligned * robust).sum(axis=0) / np.maximum(robust.sum(axis=0), 1)
        atlas_grad = np.stack([np.gradient(atlas, axis=axis) for axis in (1, 0)])
        for t, (points, derivatives) in enumerate(zip(coordinates, gradients)):
            if t == anchor:
                continue
            error = (aligned[t] - atlas).ravel()
            grad = np.stack([_sample_spline(part, points) for part in derivatives])
            grad = (0.65 * grad + 0.35 * atlas_grad).reshape(2, -1).T
            jac = (matrix[:, :, None] * grad[:, None, :]).reshape(error.size, -1)
            weight = (robust[t] * np.clip((support - 1) / 3, 0, 1)).ravel()
            weighted = jac.T * weight
            hessian = weighted @ jac
            hessian.flat[::len(hessian) + 1] += prior + 0.08
            residual = error * (count / (count - 1))
            step = np.linalg.solve(hessian, -(weighted @ residual
                                   + prior * (coefficients[t] - initial[t]).ravel()))
            coefficients[t] += 0.8 * step.reshape(-1, 2)

    result = []
    for k, direct in enumerate(pairwise):
        estimate = grid.copy()
        for _ in range(8):
            basis = _basis(estimate, shape, 4)
            estimate = grid - (basis @ coefficients[k + 1]).transpose(2, 0, 1)
        basis = _basis(estimate, shape, 4)
        refined = (basis @ (coefficients[k + 1] - coefficients[k])).transpose(2, 0, 1)
        result.append(_bounded(0.20 * direct + 0.80 * refined))
    return result


def preprocess_ultrasound_for_flow(img):
    img_denoised = cv2.bilateralFilter((img * 255).astype(np.uint8), 9, 75, 75).astype(np.float32) / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_enhanced = clahe.apply((img_denoised * 255).astype(np.uint8)).astype(np.float32) / 255.0
    img_smooth = cv2.GaussianBlur(img_enhanced, (3, 3), 0.5)
    return img_smooth


def median_filter_flow(flow, kernel_size=3):
    return ndimage.median_filter(flow, size=kernel_size)


def compute_farneback_flow(img1, img2):
    img1_uint8 = (img1 * 255).astype(np.uint8)
    img2_uint8 = (img2 * 255).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(
        img1_uint8, img2_uint8, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    flow_u = median_filter_flow(flow[:, :, 0])
    flow_v = median_filter_flow(flow[:, :, 1])
    return np.stack([flow_u, flow_v], axis=0)


def register(images):
    """Estimate consecutive-frame displacements on each later frame's grid."""
    _, height, width = images.shape
    if len(images) < 2 or min(height, width) < 9:
        return np.zeros((max(len(images) - 1, 0), 2, height, width), np.float32)

    grid = _coordinates((height, width))
    shape = (height, width)
    modes = _basis(grid, shape, 4)
    coarse = [_texture(frame, 1.35, 4.0) for frame in images]
    fine = [_texture(frame, 0.28) for frame in images]
    result = []
    for k in range(len(images) - 1):
        a, b = coarse[k:k + 2]
        affine = _initial_motion(a, b, grid, modes)
        translation = _translation(a, b, modes)
        affine_cost = _match_cost(a, b, grid, modes, affine)
        translation_cost = _match_cost(a, b, grid, modes, translation)
        coef = affine if affine_cost <= 1.06 * translation_cost else translation
        _refine(a, b, grid, modes[:, :, :3], coef[:3], 9, 1.)
        _refine(a, b, grid, modes, coef, 9, 1.4)
        cost = _match_cost(a, b, grid, modes, coef)
        if cost > 0.18:
            # A large rotation can leave the first initializer in a local
            # maximum. Broader texture and affine-only steps give a second
            # route to the same fine registration.
            wider = [_texture(frame, 2.2, 5.5) for frame in images[k:k + 2]]
            alternative = _translation(*wider, modes)
            _refine(*wider, grid, modes[:, :, :3], alternative[:3], 16, 1.)
            _refine(a, b, grid, modes, alternative, 15, 1.4)
            if _match_cost(a, b, grid, modes, alternative) < cost:
                coef = alternative
        _refine(fine[k], fine[k + 1], grid, modes, coef, 14, 1.0)
        midpoint = grid.copy()
        for _ in range(6):
            displacement = (_basis(midpoint, shape, 4) @ coef).transpose(2, 0, 1)
            midpoint = grid - 0.5 * displacement
        result.append(_bounded(displacement))
    return np.ascontiguousarray(_sweep_fit(fine, result, grid, modes), dtype=np.float32)
