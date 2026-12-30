"""Robust calibration and native-grid inversion for the line scanner."""
import numpy as np
from scipy.fft import dct, dctn, idctn
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg


def estimate_illumination(optics):
    modes = optics["modes"]
    vectors, singular_values, _ = np.linalg.svd(modes, full_matrices=False)
    modes = vectors[:, singular_values > singular_values[0] * 1e-12]
    witness = np.log(optics["witness"]).transpose(1, 0, 2)
    width, strips, bands = witness.shape
    if not modes.shape[1]:
        return np.ones((width, bands)), None

    ref = max(float(optics["ref"]), 1e-8)
    design = np.tile(modes, (strips, 1))
    observed = witness.reshape(width, -1)
    coefficients = np.median(witness, axis=1) @ modes
    for iteration in range(9):
        residual = (observed - coefficients @ design.T) / ref
        if iteration < 3:
            weight = np.minimum(1, 2.5 / np.maximum(np.abs(residual), 1e-8))
        else:
            weight = 1 / (1 + (residual / 4.5) ** 8)
        weighted_design = weight[..., None] * design
        coefficients = np.linalg.solve(
            design.T @ weighted_design + 1e-10 * np.eye(modes.shape[1]),
            ((observed * weight) @ design)[..., None],
        )[..., 0]

    unit = ref / np.sqrt(strips)
    noise = 1 / np.maximum(weight.mean(axis=1), 0.15)
    values = coefficients / unit
    mean = values.mean(axis=0)
    values -= mean
    sites = np.arange(width)
    distances = np.abs(sites[:, None] - sites)
    # A stationary drift, a white component and occasional persistent steps.
    steps = (sites[:, None] > sites[:-1]).astype(float)
    steps -= steps.mean(axis=0)
    jump_covariance = np.zeros((width, width))
    variance = np.mean(values**2)
    initial = np.log([max(variance, 0.1), min(8, width), 0.05])
    bounds = [(-10, np.log(100 + 10 * variance)), (0, np.log(max(2, 2 * width))),
              (-12, np.log(10 + 2 * variance))]
    dimension = values.shape[1]

    def factor(parameters):
        amplitude, length, jitter = np.exp(parameters)
        distance = np.sqrt(5) * distances / length
        kernel = amplitude * (1 + distance + distance**2 / 3) * np.exp(-distance)
        covariance = kernel + jump_covariance + max(100, variance) + np.diag(jitter + noise)
        return cho_factor(covariance, check_finite=False)

    def likelihood(parameters):
        cholesky = factor(parameters)
        precision_values = cho_solve(cholesky, values, check_finite=False)
        return (dimension * np.log(cholesky[0].diagonal()).sum()
                + 0.5 * np.sum(precision_values * values))

    parameters = initial
    for _ in range(min(6, width // 7) + 1):
        parameters = minimize(likelihood, parameters, method="L-BFGS-B",
                              bounds=bounds, options={"maxiter": 35}).x
        cholesky = factor(parameters)
        precision_values = cho_solve(cholesky, values, check_finite=False)
        if not steps.shape[1]:
            break
        precision_steps = cho_solve(cholesky, steps, check_finite=False)
        information = np.sum(steps * precision_steps, axis=0)
        evidence = np.sum((steps.T @ precision_values)**2, axis=1) / information
        best = np.argmax(evidence)
        if evidence[best] < 18 + 1.2 * np.log(max(1, width / 20)):
            break
        jump_variance = (evidence[best] / dimension - 1) / information[best]
        jump_covariance += jump_variance * np.outer(steps[:, best], steps[:, best])
    cholesky = factor(parameters)
    fitted = values - noise[:, None] * cho_solve(cholesky, values, check_finite=False)
    covariance = np.diag(noise) - noise[:, None] * cho_solve(
        cholesky, np.diag(noise), check_finite=False)
    log_gain = ((fitted + mean) * unit) @ modes.T
    gain = np.clip(np.exp(np.clip(log_gain, -1, 1)), 0.4, 2.5)
    return gain, (modes, covariance * unit**2)


def spectral_gram(weight, products):
    return (weight @ products).reshape(*weight.shape[:-1], 5, 5)


def solve_pixels(gram, gradient):
    return np.linalg.solve(gram + 1e-5 * np.eye(5), gradient[..., None])[..., 0]


def point_estimate(mixed, precision, valid, basis, products):
    """Fit apparent spectra to initialize the spatial inverse and its prior."""
    log_return = np.log(np.clip(mixed, 0.012, 1.6))
    weight = valid * np.minimum(np.maximum(mixed, 0.025), 1.2)**2 * precision**2
    z = solve_pixels(spectral_gram(weight, products), (-log_return * weight) @ basis)
    for cutoff in (18, 10, 6, 4.5, 4.5):
        reflectance = np.exp(np.clip(-z @ basis.T, -8, 1))
        residual = (mixed - reflectance) * precision
        reliable = valid / (1 + (residual / cutoff)**6)
        slope = reflectance * precision
        weight = reliable * slope**2
        z -= solve_pixels(spectral_gram(weight, products), (residual * reliable * slope) @ basis)
    gram = spectral_gram(weight, products)
    information = np.linalg.eigvalsh(gram)[..., 0]
    threshold = max(0.08, 0.20 * np.median(information))
    weak = information < threshold
    if np.any(weak):
        support = np.clip(information / threshold, 0, 1)
        neighbors = gaussian_filter(z * support[..., None], (1.8, 1.8, 0))
        support = gaussian_filter(support, 1.8)
        background = np.median(z, axis=(0, 1))
        target = (neighbors + 1e-3 * background) / (support[..., None] + 1e-3)
        # Retain the well-measured components at pixels with missing bands.
        shrinkage = (threshold - information[weak])[:, None, None]
        local_gram = gram[weak]
        rhs = local_gram @ z[weak, :, None] + shrinkage * target[weak, :, None]
        z[weak] = np.linalg.solve(local_gram + shrinkage * np.eye(5), rhs)[..., 0]
    return z, weight


def spatial_transform(image):
    return dctn(image, axes=(0, 1), norm="ortho", workers=2)


def inverse_transform(spectrum):
    return idctn(spectrum, axes=(0, 1), norm="ortho", workers=2)


def frequency_prior(estimate, noise, response, previous=None):
    """Estimate tissue covariance from spatial frequencies visible through the optics."""
    height, width, _ = estimate.shape
    fy = np.pi * np.arange(height) / height
    fx = np.pi * np.arange(width) / width
    radius = np.hypot(fy[:, None], fx)
    response_inverse = np.linalg.pinv(response, rcond=0.2)
    spectrum = np.einsum("xij,yxj->yxi", response_inverse, spatial_transform(estimate))
    if previous is not None:
        spectrum += previous
    noise = response_inverse @ noise @ response_inverse.transpose(0, 2, 1)

    # Near-vertical frequencies reveal fine structure without aggressive deblurring.
    visibility = np.exp(-(fx / 0.74)**4)
    visibility *= np.minimum(1, (np.linalg.svd(response, compute_uv=False)[:, -1] / 0.66)**4)
    selection = visibility[None, :] * np.ones((height, 1))
    selection[0, :] *= 0.55
    selection[0, 0] = 0

    centers = np.array([0.12, 0.23, 0.37, 0.54, 0.74, 0.97, 1.23, 1.53, 1.86, 2.22, 2.60, 3.02])
    moments = []
    for center in centers:
        bandwidth = 0.10 + 0.075 * center
        weights = selection * np.exp(-0.5 * ((radius - center) / bandwidth)**2)
        weights /= max(weights.sum(), 1e-20)
        # Use a matrix-valued spectrum to preserve correlated vessel contrast.
        signal = np.einsum("yx,yxi,yxj->ij", weights, spectrum, spectrum)
        background = np.einsum("x,xij->ij", weights.sum(axis=0), noise)
        covariance = signal - 0.97 * background
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        floor = 0.06 + 0.04 * np.trace(background) / 5
        moments.append((eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T)

    right = np.clip(np.searchsorted(centers, radius), 1, len(centers) - 1)
    left = right - 1
    fraction = np.clip((radius - centers[left]) / (centers[right] - centers[left]), 0, 1)
    moments = np.asarray(moments)
    covariance = (1 - fraction[..., None, None]) * moments[left] + fraction[..., None, None] * moments[right]
    covariance *= (1 + np.maximum(centers[0] - radius, 0) * 35)[..., None, None]
    covariance /= (1 + np.maximum(radius - centers[-1], 0) * 2)[..., None, None]
    prior = np.linalg.inv(covariance)
    prior[0, 0] = np.eye(5) * 1e-7
    return prior


def apply_frequency(matrix, image):
    return inverse_transform(np.einsum("yxij,yxj->yxi", matrix, spatial_transform(image)))


def local_penalty(z_spectrum, prior, curvature):
    """Allow extra high-frequency power near resolved tissue structures."""
    height, width = prior.shape[:2]
    radius = np.hypot(np.pi * np.arange(height)[:, None] / height,
                      np.pi * np.arange(width)[None, :] / width)
    powers, directions = np.linalg.eigh(prior)
    information = np.diagonal(directions.swapaxes(-1, -2) @ curvature[None] @ directions,
                              axis1=-2, axis2=-1)
    reliability = information / (information + powers)
    bandpass = np.exp(-0.5 * ((radius - 0.94) / 0.42)**2) * np.minimum(1, radius / 0.45)
    whitening = np.sqrt(powers) * reliability * bandpass[..., None]
    resolved = inverse_transform(np.einsum(
        "yxij,yxj->yxi", (directions * whitening[..., None, :]) @ directions.swapaxes(-1, -2),
        z_spectrum))
    energy = gaussian_filter(np.sum(resolved**2, axis=-1), 1.65)
    scale = max(np.median(energy), 1e-9)
    weights = np.clip(((energy / scale + 0.6) / 1.6)**-0.32, 0.58, 1.25)
    fraction = 0.82 * (1 - np.exp(-(radius / 0.55)**4))
    root = (directions * np.sqrt(fraction[..., None] * powers)[..., None, :]) @ directions.swapaxes(-1, -2)
    return prior * (1 - fraction[..., None, None]), root, weights[..., None]


def bound_coefficients(z, to_coordinates, from_coordinates):
    """Project out-of-range pixels in the noise-scaled spectral coordinates."""
    coefficients = z @ from_coordinates
    total = coefficients[..., 2:4].sum(axis=-1)
    invalid = np.any((coefficients < 0) | (coefficients > 1), axis=-1) | (total < 0.1) | (total > 1)
    if np.any(invalid):
        blood = np.array([0, 0, 1, 1, 0])
        normals = np.vstack((-np.eye(5), np.eye(5), -blood, blood)) @ from_coordinates.T
        lengths = np.linalg.norm(normals, axis=1)
        normals /= lengths[:, None]
        limits = np.array([0.] * 5 + [1.] * 5 + [-0.1, 1.]) / lengths
        interior = np.array([0.5, 0.5, 0.25, 0.25, 0.5]) @ to_coordinates
        for y, x in zip(*np.nonzero(invalid)):
            target = z[y, x]
            point = interior.copy()
            active = []
            for _ in range(30):
                direction = target - point
                if active:
                    selected = normals[active]
                    multipliers = np.linalg.lstsq(selected.T, direction, rcond=1e-10)[0]
                    direction -= selected.T @ multipliers
                if np.linalg.norm(direction) < 1e-9:
                    if not active or multipliers.min() >= -1e-9:
                        break
                    del active[np.argmin(multipliers)]
                    continue
                rate = normals @ direction
                allowed = rate > 1e-10
                allowed[active] = False
                times = np.full(len(limits), np.inf)
                np.divide(limits - normals @ point, rate, where=allowed, out=times)
                hit = np.argmin(times)
                point += np.clip(times[hit], 0, 1) * direction
                if times[hit] >= 1:
                    break
                active.append(hit)
            coefficients[y, x] = point @ from_coordinates

    np.clip(coefficients, 0, 1, out=coefficients)
    blood = coefficients[..., 2:4]
    total = blood.sum(axis=-1, keepdims=True)
    blood *= np.minimum(1, (1 - 1e-15) / np.maximum(total, 1e-15))
    blood += 0.5 * np.maximum(0, 0.1 + 1e-15 - total)
    return coefficients


class SpatialOptics:
    def __init__(self, psf):
        width = psf.shape[0]
        self.psf = psf
        self.indices = np.clip(np.arange(width)[:, None] + np.arange(-2, 3), 0, width - 1)
        self.shifts = [(index, offset, min(width, max(0, -offset)),
                        max(0, min(width, width - offset)))
                       for index, offset in enumerate(range(-2, 3)) if offset]

    def blur(self, field):
        result = field * self.psf[:, 2]
        for index, offset, start, stop in self.shifts:
            if stop > start:
                result[:, start:stop] += (field[:, start + offset:stop + offset]
                                          * self.psf[start:stop, index])
            if offset < 0:
                result[:, :start] += field[:, :1] * self.psf[:start, index]
            else:
                result[:, stop:] += field[:, -1:] * self.psf[stop:, index]
        return result

    def adjoint(self, field):
        result = field * self.psf[:, 2]
        for index, offset, start, stop in self.shifts:
            product = field * self.psf[:, index]
            if stop > start:
                result[:, start + offset:stop + offset] += product[:, start:stop]
            if offset < 0:
                result[:, 0] += product[:, :start].sum(axis=1)
            else:
                result[:, -1] += product[:, stop:].sum(axis=1)
        return result

    def modal_response(self):
        cosines = dct(np.eye(self.psf.shape[0]), axis=1, norm="ortho")
        transfer = np.einsum("xjk,xjf->xfk", self.psf, cosines[self.indices])
        return cosines, transfer


def frequency_calibration(weight, products, cosines, transfer):
    """Compute diagonal-in-frequency approximations for inference and preconditioning."""
    width = weight.shape[1]
    gram = spectral_gram(weight, products)
    power, directions = np.linalg.eigh(gram)
    noise = ((directions / np.maximum(power, 0.12)[..., None, :])
             @ directions.swapaxes(-1, -2)).mean(axis=0)
    average = weight.mean(axis=0)
    inverse = np.linalg.inv(spectral_gram(average, products) + 1e-5 * np.eye(5))
    weighted_transfer = transfer * average[:, None, :]
    coupling = spectral_gram(weighted_transfer, products)
    response = np.einsum("xf,xfij->fij", cosines, inverse[:, None] @ coupling)
    modal_noise = ((cosines**2).T @ noise.reshape(width, 25)).reshape(width, 5, 5)
    modal_curvature = spectral_gram(np.sum(weighted_transfer * transfer, axis=0), products)
    return modal_noise, response, modal_curvature


class TissueInverse:
    def __init__(self, path, mixed, gain, lamp=None):
        optics = path.optics
        self.optics = SpatialOptics(optics["psf"])
        self.mixed = mixed
        self.reference_gain = gain
        self.log_gain_offset = 0
        self.valid = path.raw < 1023
        white = path.calibration.white_image
        # Include rounding variance alongside the pre-ADC detector variance.
        self.precision = white * gain / np.sqrt(optics["sd"]**2 + 1 / 12)
        self.width = mixed.shape[1]
        basis = optics["basis"]
        typical_return = np.clip(np.median(np.where(self.valid, mixed, 1.0), axis=(0, 1)), 0.025, 1.0)
        typical_slope = np.median(self.precision, axis=(0, 1)) * typical_return
        reference_basis = typical_slope[:, None] * basis
        self.coordinates = np.linalg.cholesky(reference_basis.T @ reference_basis + 1e-8 * np.eye(5))
        self.from_coordinates = np.linalg.inv(self.coordinates)
        self.basis = solve_triangular(self.coordinates, basis.T, lower=True).T.copy()
        self.products = (self.basis[:, :, None] * self.basis[:, None, :]).reshape(-1, 25)
        self.cosines, self.transfer = self.optics.modal_response()

        self.modes = None
        if lamp is not None:
            modes, covariance = lamp
            scale = np.sqrt(max(1e-12, np.mean(covariance.diagonal())))
            self.modes = modes * scale
            self.lamp_prior = np.kron(
                np.linalg.inv(covariance / scale**2 + 1e-5 * np.eye(self.width)),
                np.eye(modes.shape[1]),
            )

    def initialize(self):
        z, weight = point_estimate(self.mixed, self.precision, self.valid, self.basis, self.products)
        noise, response, curvature = frequency_calibration(
            weight, self.products, self.cosines, self.transfer)
        prior = frequency_prior(z, noise, response)
        lamp = None if self.modes is None else np.zeros((self.width, self.modes.shape[1]))
        for cutoff in (10, 6, 4.8):
            z, lamp = self.step(z, lamp, prior, curvature, cutoff)
        return z, lamp, prior, curvature

    def set_observations(self, mixed, gain):
        ratio = gain / self.reference_gain
        self.mixed = mixed
        self.precision *= ratio
        self.log_gain_offset = np.log(ratio)

    def finish(self, z, lamp, prior, curvature):
        z, lamp = self.step(z, lamp, prior, curvature, 4.5)

        # Refine the power estimate with residuals from the physical model, so
        # space-varying and asymmetric blur does not look like tissue texture.
        reflectance, correction, _, residual, robust_precision = self.observation(z, lamp, 4.5)
        slope = reflectance * correction
        projected = (robust_precision * residual * slope) @ self.basis
        point_weight = robust_precision * slope**2
        gram = spectral_gram(point_weight, self.products)
        innovations = -solve_pixels(gram + 0.025 * np.eye(5), projected)
        noise, response, curvature = frequency_calibration(
            point_weight, self.products, self.cosines, self.transfer)
        z_spectrum = spatial_transform(z)
        prior = frequency_prior(innovations, noise, response, z_spectrum)
        penalty = local_penalty(z_spectrum, prior, curvature)
        for _ in range(2):
            z, lamp = self.step(z, lamp, prior, curvature, 4.5, penalty)

        return bound_coefficients(z, self.coordinates, self.from_coordinates)

    def observation(self, z, lamp, cutoff):
        reflectance = np.exp(np.clip(-z @ self.basis.T, -8, 1))
        correction = (1 if lamp is None else
                      np.exp(np.clip(lamp @ self.modes.T, -0.2, 0.2) - self.log_gain_offset))
        prediction = correction * self.optics.blur(reflectance)
        residual = self.mixed - prediction
        standardized = self.precision * residual
        robust = self.valid / (1 + (standardized / cutoff)**8)
        weight = self.precision**2 * robust
        return reflectance, correction, prediction, residual, weight

    def step(self, z, lamp, prior, curvature, cutoff, penalty=None):
        reflectance, correction, prediction, residual, weight = self.observation(z, lamp, cutoff)

        def tissue_forward(delta):
            return -correction * self.optics.blur(reflectance * (delta @ self.basis.T))

        def tissue_adjoint(data):
            return -(reflectance * self.optics.adjoint(correction * data)) @ self.basis

        if lamp is not None:
            # Eliminate the small lamp block from the Gauss-Newton system.
            def lamp_forward(delta):
                return prediction * (delta.reshape(lamp.shape) @ self.modes.T)

            def lamp_adjoint(data):
                return ((data * prediction).sum(axis=0) @ self.modes).ravel()

            lamp_blocks = np.einsum("xk,ki,kj->xij", (weight * prediction**2).sum(axis=0),
                                    self.modes, self.modes)
            lamp_matrix = self.lamp_prior.copy().reshape(self.width, lamp.shape[1],
                                                         self.width, lamp.shape[1])
            columns = np.arange(self.width)
            lamp_matrix[columns, :, columns, :] += lamp_blocks
            lamp_factor = cho_factor(lamp_matrix.reshape(lamp.size, lamp.size), check_finite=False)

            def solve_lamp(rhs):
                return cho_solve(lamp_factor, rhs, check_finite=False)

            def eliminate_lamp(data):
                return data - weight * lamp_forward(solve_lamp(lamp_adjoint(data)))

            lamp_penalty = self.lamp_prior @ lamp.ravel()
        else:
            def eliminate_lamp(data):
                return data

        preconditioner = np.linalg.inv(prior + curvature[None] + 1e-5 * np.eye(5))

        if penalty is None:
            def regularize(image):
                return apply_frequency(prior, image)
        else:
            stationary, root, local_weight = penalty

            def regularize(image):
                spectrum = spatial_transform(image)
                detail = inverse_transform(np.einsum("yxij,yxj->yxi", root, spectrum))
                return inverse_transform(
                    np.einsum("yxij,yxj->yxi", stationary, spectrum)
                    + np.einsum("yxij,yxj->yxi", root, spatial_transform(local_weight * detail))
                )

        def precondition(vector):
            return apply_frequency(preconditioner, vector.reshape(z.shape)).ravel()

        def normal(vector):
            delta = vector.reshape(z.shape)
            data = eliminate_lamp(weight * tissue_forward(delta))
            return (tissue_adjoint(data) + regularize(delta)).ravel()

        data = eliminate_lamp(weight * residual)
        if lamp is not None:
            data += weight * lamp_forward(solve_lamp(lamp_penalty))
        rhs = tissue_adjoint(data) - regularize(z)
        size = (z.size, z.size)
        delta, _ = cg(LinearOperator(size, matvec=normal, dtype=float), rhs.ravel(),
                      M=LinearOperator(size, matvec=precondition, dtype=float),
                      rtol=3e-4, maxiter=38)
        delta = delta.reshape(z.shape)
        if lamp is not None:
            lamp += solve_lamp(lamp_adjoint(weight * (residual - tissue_forward(delta)))
                               - lamp_penalty).reshape(lamp.shape)
        z += delta
        return z, lamp


def initialize_reconstruction(path, gain, uncertainty):
    if uncertainty is None:
        return gain, None
    calibration = path.calibration
    mixed = (path.raw - calibration.dark_image) / (calibration.white_image * gain)
    inverse = TissueInverse(path, mixed, gain, uncertainty)
    initial = inverse.initialize()
    log_correction = np.clip(initial[1] @ inverse.modes.T, -0.2, 0.2)
    gain = np.clip(gain * np.exp(log_correction), 0.4, 2.5)
    # Reuse the joint initialization when the driver requests the tissue image.
    return gain, (inverse, initial)


def recover_tissue(path, mixed, gain):
    prepared = getattr(path, "_initial_reconstruction", None)
    if prepared is None:
        inverse = TissueInverse(path, mixed, gain)
        initial = inverse.initialize()
    else:
        inverse, initial = prepared
        # Express the same count likelihood in the driver's calibrated units.
        inverse.set_observations(mixed, gain)
        path._initial_reconstruction = None
    return inverse.finish(*initial)
