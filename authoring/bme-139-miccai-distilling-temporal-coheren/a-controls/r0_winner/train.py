import numpy as np
import torch
from scipy import ndimage
from scipy.special import expit

from .engine import adapt
from .utils.ultrasound_flow import _coordinates


def _pull(frame, grid, order=1):
    return ndimage.map_coordinates(frame, grid[::-1], order=order, mode="nearest")


def _transport(flow, grid, anchor):
    """Build maps to and from the reference grid by composing adjacent maps."""
    count = len(flow) + 1
    into_frame = np.empty((count, *grid.shape), np.float32)
    into_reference = np.empty_like(into_frame)
    into_frame[anchor] = into_reference[anchor] = grid

    def interpolate(field, points):
        return np.stack([_pull(part, points) for part in field])

    def forward(field, points):
        estimate = points.copy()
        for _ in range(7):
            estimate = points + interpolate(field, estimate)
        return estimate

    for t in range(anchor - 1, -1, -1):
        points = into_frame[t + 1]
        into_frame[t] = points - interpolate(flow[t], points)
        points = forward(flow[t], grid)
        into_reference[t] = points + interpolate(into_reference[t + 1] - grid, points)

    for t in range(anchor + 1, count):
        into_frame[t] = forward(flow[t - 1], into_frame[t - 1])
        points = grid - flow[t - 1]
        into_reference[t] = points + interpolate(into_reference[t - 1] - grid, points)
    return into_frame, into_reference


def _solve_correction(data, residual, weight, ridge):
    data = data.reshape(-1, data.shape[-1])
    weighted = data.T * weight.ravel()
    gram = weighted @ data
    gram.flat[::len(gram) + 1] += ridge
    return np.linalg.solve(gram, weighted @ residual.ravel())


def _average(values, weight):
    if values.ndim == 4:
        weight = weight[..., None]
    return np.sum(values * weight, axis=0) / np.maximum(weight.sum(axis=0), 1.e-6)


def _shape_coordinates(logits, grid):
    probability = expit(logits / 1.1)
    # Use a connected interior to prevent small isolated teacher responses
    # from changing the radial coordinate system.
    labels, size = ndimage.label(logits > 0)
    if size:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        component = labels == sizes.argmax()
        probability *= ndimage.binary_dilation(component, iterations=3)
    total = probability.sum()
    if total < 5:
        probability = np.ones_like(logits)
        total = probability.sum()
    center = np.sum(grid * probability, axis=(1, 2)) / total
    delta = grid - center[:, None, None]
    axes = 2 * np.sqrt(np.sum(delta**2 * probability, axis=(1, 2)) / total)
    axes = np.maximum(axes, 3.0)
    scale = axes / np.sqrt(np.prod(axes))
    return center, scale, np.sqrt(np.prod(axes))


def _angular_modes(theta, order):
    n = np.arange(1, order + 1)
    angles = theta[..., None] * n
    return np.concatenate((np.ones_like(theta)[..., None], np.cos(angles), np.sin(angles)),
                          axis=-1)


def _smooth_radius(theta, values, weights, order, smoothing):
    modes = _angular_modes(theta, order)
    n = np.arange(1, order + 1) / 4
    penalty = smoothing * np.r_[0, n**4, n**4]
    coef = np.zeros(modes.shape[-1])
    robust = weights
    for _ in range(5):
        weighted = modes.T * robust
        gram = weighted @ modes + np.diag(penalty + 1e-5)
        coef = np.linalg.solve(gram, weighted @ values)
        robust = weights / np.sqrt(1 + ((values - modes @ coef) / 0.7)**2)
    return coef


def _closed_trace(score, spacing):
    """Trace a continuous radial maximum, including continuity at the seam."""
    count, width = score.shape
    shifts = np.arange(-5, 6)
    columns = np.arange(width)
    indices = columns[None, :] + shifts[:, None]
    allowed = (indices >= 0) & (indices < width)
    indices = indices.clip(0, width - 1)
    transition = np.where(allowed, 0.9 * (shifts[:, None] * spacing)**2, 1.e6)
    values = score[-1].copy()
    choices = np.empty((2 * count, width), np.int16)
    for i in range(2 * count):
        candidates = values[indices] - transition
        best = candidates.argmax(axis=0)
        values = score[i % count] + candidates[best, columns]
        values -= values.max()
        choices[i] = indices[best, columns]
    result = np.empty(count, np.intp)
    j = values.argmax()
    for i in range(2 * count - 1, count - 1, -1):
        result[i - count] = j
        j = choices[i, j]
    return result


def _capsule(atlas, logits, grid):
    center, scale, radius = _shape_coordinates(logits, grid)
    theta = np.arange(192) * (2 * np.pi / 192)
    directions = scale[:, None, None] * np.stack([np.cos(theta), np.sin(theta)])[:, :, None]

    def rays(radii):
        return center[:, None, None] + directions * radii

    broad = np.linspace(0.2 * radius, 1.85 * radius, 100)
    profiles = _pull(logits, rays(broad), order=3)
    crossing = np.argmax(profiles < 0, axis=1)
    has_crossing = crossing > 0
    r0 = np.full(len(theta), radius)
    rows = np.arange(len(theta))[has_crossing]
    outer = crossing[rows]
    inner_value = profiles[rows, outer - 1]
    fraction = inner_value / np.maximum(inner_value - profiles[rows, outer], 1e-5)
    r0[rows] = broad[outer - 1] + fraction * (broad[1] - broad[0])
    order = 10
    modes = _angular_modes(theta, order)
    baseline = modes @ _smooth_radius(theta, r0, 0.15 + 0.85 * has_crossing, order, 0.7)

    step = 0.25
    offsets = np.arange(-13., 14. + step, step)
    radii = baseline[:, None] + offsets
    samples = _pull(atlas, rays(radii), order=3)
    # Smooth along the contour before scoring the radial peak. The broader
    # radial filter removes the local background underneath the narrow echo.
    profile = ndimage.gaussian_filter1d(samples, 1.25, axis=0, mode="wrap")
    narrow = ndimage.gaussian_filter1d(profile, 0.55 / step, axis=1)
    broad_echo = ndimage.gaussian_filter1d(profile, 1.65 / step, axis=1)
    echo = narrow - broad_echo

    def shifted(values, distance):
        idx = np.arange(len(offsets)) + round(distance / step)
        return values[:, idx.clip(0, len(offsets) - 1)]

    inside = sum(shifted(narrow, d) for d in (-5., -4., -3., -2.)) / 4
    outside = sum(shifted(narrow, d) for d in (2., 3., 4., 5.)) / 4
    magnitude = max(float(np.quantile(np.abs(echo), 0.88)), 0.003)
    ridge = echo / magnitude
    # An earlier echo with a tissue-to-exterior intensity transition is
    # evidence against choosing the parallel return farther out.
    transition = np.clip((outside - inside) / (3 * magnitude), -1.5, 1.5)
    earlier = np.maximum.reduce([
        shifted(ridge + 0.35 * transition, d) for d in (-7., -6., -5., -4., -3.)])
    score = (np.clip(ridge, -2, 3.5) + 0.48 * transition
             - 0.48 * np.maximum(earlier - 0.65, 0)
             - 0.020 * offsets**2 - 0.028 * offsets)
    line = _closed_trace(score, step)

    # Localize the subpixel maximum in the echo response itself.
    rows = np.arange(len(theta))
    left = ridge[rows, np.maximum(line - 1, 0)]
    middle = ridge[rows, line]
    right = ridge[rows, np.minimum(line + 1, len(offsets) - 1)]
    curvature = np.maximum(2 * middle - left - right, 0)
    peak_offset = np.clip(0.5 * (right - left) / np.maximum(curvature, 1e-3), -1, 1)
    confidence = np.clip((middle - 0.18) / 0.9, 0, 1)
    weights = 0.10 + confidence * np.clip(curvature / 0.035, 0.25, 2.0)
    boundary = radii[rows, line] + step * peak_offset
    coeff = _smooth_radius(theta, boundary, weights, order, 0.48)

    points = (grid - center[:, None, None]) / scale[:, None, None]
    angles = np.arctan2(points[1], points[0])
    distance = np.hypot(points[0], points[1])
    shape = _angular_modes(angles, order) @ coeff - distance
    quality = np.clip((np.median(middle) - 0.28) / 0.85, 0., 1.)
    return shape.astype(np.float32), quality, rays((modes @ coeff)[:, None])


def _radial_model(points, geometry, radius, harmonics, derivatives=False):
    dx, dy = points - geometry[:2, None]
    nx, ny = dx / radius, dy / radius
    sx, sy = np.exp(geometry[2:4])
    u = sx * dx
    v = (sy * dy + geometry[4] * dx + radius *
         (geometry[5] * nx**2 + geometry[6] * nx**3 +
          geometry[7] * nx * ny + geometry[8] * ny**2))
    theta = np.arctan2(v, u)
    distance = np.maximum(np.hypot(u, v), 0.5)
    order = (len(harmonics) - 1) // 2
    modes = _angular_modes(theta, order)
    logits = modes @ harmonics - distance
    if not derivatives:
        return logits

    n = np.arange(1, order + 1)
    slope = (modes[:, 1:order + 1] @ (n * harmonics[order + 1:]) -
             modes[:, order + 1:] @ (n * harmonics[1:order + 1]))
    gu = -u / distance - slope * v / distance**2
    gv = -v / distance + slope * u / distance**2
    dv_dx = geometry[4] + 2 * geometry[5] * nx + 3 * geometry[6] * nx**2 + geometry[7] * ny
    dv_dy = sy + geometry[7] * nx + 2 * geometry[8] * ny
    derivative = np.stack([
        -gu * sx - gv * dv_dx, -gv * dv_dy, gu * u, gv * sy * dy, gv * dx,
        gv * radius * nx**2, gv * radius * nx**3, gv * radius * nx * ny,
        gv * radius * ny**2
    ], axis=1)
    return logits, np.concatenate((derivative, modes), axis=1)


def _fit_material(grid, shape, boundary, mean_logit, response, correction, drift_gram, valid):
    center, scale, radius = _shape_coordinates(shape, grid)
    order = 8
    geometry = np.r_[center, -np.log(scale), np.zeros(5)]
    relative = (boundary[:, :, 0] - center[:, None]) / scale[:, None]
    angles = np.arctan2(relative[1], relative[0])
    harmonics = _smooth_radius(angles, np.hypot(*relative), np.ones_like(angles), order, 0.5)
    n_geometry = len(geometry)
    n_model = n_geometry + len(harmonics)
    n_channels = response.shape[-1]
    logit = mean_logit[::2, ::2].ravel().astype(np.float64)
    design = response[::2, ::2].reshape(-1, n_channels).astype(np.float64)
    points = grid[:, ::2, ::2].reshape(2, -1)
    initial_shape = shape[::2, ::2].ravel()
    weight = (np.exp(-0.5 * (initial_shape / 27)**2)
              * np.clip((radius - initial_shape - 3) / 4, 0, 1)
              * (valid[::2, ::2].ravel() >= 2))
    # The image boundary supplies the absolute radial offset. The logits
    # are more informative about shape and radial slope over the whole band.
    edge_points = boundary[:, :, 0]
    edge_weight = 0.28
    prior = np.zeros((n_model + n_channels, n_model + n_channels))
    n = np.arange(1, order + 1) / 4
    prior[:n_model, :n_model] = np.diag(
        np.r_[0.15, 0.15, 20., 20., 22., 48., 140., 140., 140., 1e-5, 3.5 * n**4, 3.5 * n**4])
    prior[n_model:, n_model:] = 0.12 * drift_gram + 0.22 * np.eye(n_channels)
    prior_center = np.r_[geometry, radius, np.zeros(2 * order), correction]
    params = np.r_[geometry, harmonics, correction]

    for _ in range(14):
        geometry = params[:n_geometry]
        harmonics = params[n_geometry:n_model]
        predicted, derivative = _radial_model(points, geometry, radius, harmonics, True)
        error = predicted - logit - design @ params[n_model:]
        jac = np.concatenate((derivative, -design), axis=1)
        robust = weight / np.sqrt(1 + (error / 0.45)**2)
        weighted = jac.T * robust
        gram = weighted @ jac + prior
        gradient = weighted @ error + prior @ (params - prior_center)

        edge_error, edge_jac = _radial_model(edge_points, geometry, radius, harmonics, True)
        weighted_edge = edge_jac.T * (edge_weight / np.sqrt(1 + (edge_error / 0.8)**2))
        gram[:n_model, :n_model] += weighted_edge @ edge_jac
        gradient[:n_model] += weighted_edge @ edge_error

        gram.flat[::len(gram) + 1] += 0.025
        update = np.linalg.solve(gram, -gradient)
        amount = min(0.9, 1.0 / max(np.max(np.abs(update[:2])), 1.),
                     0.055 / max(np.max(np.abs(update[2:n_geometry])), 0.055))
        params += amount * update
        if np.max(np.abs(update)) < 0.005:
            break

    return params[:n_geometry], params[n_geometry:n_model], params[n_model:], radius


def _echo_adjustment(atlas, shape, grid, geometry, radius, harmonics, influence):
    """Measure the echo across the fitted contour, pooling along its length."""
    center, scale, r = _shape_coordinates(shape, grid)
    theta = np.arange(192) * (2 * np.pi / 192)
    unit = scale[:, None] * np.stack((np.cos(theta), np.sin(theta)))
    distance = np.full(len(theta), r)
    for _ in range(6):
        pts = center[:, None] + unit * distance
        value = _radial_model(pts, geometry, radius, harmonics)
        displaced = _radial_model(pts + 0.1 * unit, geometry, radius, harmonics)
        slope = np.clip((value - displaced) / 0.1, 0.5, 1.6)
        distance += np.clip(value / slope, -7, 7)

    step = 0.2
    offsets = np.arange(-9., 9. + step, step)
    points = center[:, None, None] + unit[..., None] * (distance[:, None] + offsets / slope[:, None])
    profiles = _pull(atlas, points, order=3)
    narrow = ndimage.gaussian_filter1d(profiles, 0.48 / step, axis=1)
    broad = ndimage.gaussian_filter1d(profiles, 1.65 / step, axis=1)
    contrast = narrow - broad
    # Pool the return across sectors. Clipping the sector responses limits
    # the influence of specular returns present only on a short arc.
    sectors = contrast.reshape(12, -1, len(offsets)).mean(axis=1)
    norm = np.maximum(np.quantile(np.abs(sectors), 0.85, axis=1), 0.022)
    strength = np.clip(sectors / norm[:, None], -2, 2.5).mean(axis=0)
    profile = narrow.mean(axis=0)
    delta = round(3.5 / step)
    columns = np.arange(len(offsets))
    outside = profile[np.minimum(columns + delta, len(offsets) - 1)]
    inside = profile[np.maximum(columns - delta, 0)]
    slope_score = np.clip((outside - inside) / max(float(np.median(norm)) * 3, 0.045), -1.5, 1.5)
    prior = 0.029 * offsets**2 + 0.025 * offsets
    score = strength + 0.22 * slope_score - prior
    peak = np.argmax(score)
    # When there are two coherent peaks, prefer the inner one if it is
    # visible in several sectors and has an outward brightness transition.
    alternatives = ((offsets >= offsets[peak] - 7.5) &
                    (offsets <= offsets[peak] - 2.5) &
                    (strength > 0.42) & (slope_score > 0.08))
    if np.any(alternatives):
        inner = np.argmax(np.where(alternatives, score, -np.inf))
        local_peak = strength[inner] >= max(strength[max(inner - 1, 0)], strength[inner + 1])
        if local_peak and score[inner] > score[peak] - 0.47:
            peak = inner

    if peak == 0 or peak == len(offsets) - 1 or strength[peak] < 0.19:
        return 0.
    left, middle, right = strength[peak - 1:peak + 2]
    fraction = np.clip(0.5 * (right - left) / max(2 * middle - left - right, 1e-3), -1, 1)
    shift = offsets[peak] + step * fraction
    shift *= 0.8 + 0.2 * min(abs(shift), 1.)

    # Resolve small angular deviations in the same radial band. Fitting a
    # few harmonics lets reliable arcs inform sectors with weak echoes.
    local = ndimage.gaussian_filter1d(contrast, 2.8, axis=0, mode="wrap")
    rows = np.arange(len(theta))
    indices = np.clip(peak + np.arange(-6, 7), 1, len(offsets) - 2)
    relative = offsets[indices] - shift
    ray_scale = np.maximum(np.max(np.abs(local[:, indices]), axis=1), 0.09)
    best = indices[np.argmax(local[:, indices] / ray_scale[:, None] - 0.22 * relative**2, axis=1)]
    center_response = local[rows, best]
    left_response = local[rows, best - 1]
    right_response = local[rows, best + 1]
    curvature = np.maximum(2 * center_response - left_response - right_response, 0.)
    subpixel = np.clip(0.5 * (right_response - left_response) /
                       np.maximum(curvature, 0.001), -1., 1.)
    measured = offsets[best] + step * subpixel - shift
    confidence = (np.clip(center_response / 0.25, 0., 1.) *
                  np.clip(curvature / 0.006, 0., 1.))
    modes = _smooth_radius(theta, measured, confidence, 5, 3.5)
    modes[0] = 0.
    coordinates = (grid - center[:, None, None]) / scale[:, None, None]
    angles = np.arctan2(coordinates[1], coordinates[0])
    variation = _angular_modes(angles, 5) @ modes
    return shift + influence * np.clip(variation, -0.9, 0.9)


def _condition_target(images, teacher, restored, features, flow, target, logits, correction):
    """Make small probability adjustments when the fixed head fit is biased."""
    channels = features.shape[1]
    design = np.moveaxis(features, 1, -1).reshape(-1, channels)
    fitted_logits = logits.ravel()
    band = np.abs(fitted_logits) < 6.
    if not np.any(band):
        return target

    # The material fit gives a reference residual head. Account for the
    # final echo adjustment by updating it with pixels near the capsule.
    local = design[band]
    weight = np.exp(-np.abs(fitted_logits[band]) / 2.1)
    weighted = (local.T * weight) / weight.sum()
    covariance = weighted @ local
    metric = covariance + np.eye(channels, dtype=np.float32) * 0.065
    reference = correction + np.linalg.solve(
        metric, weighted @ (fitted_logits[band] - teacher.ravel()[band] - local @ correction))

    def run(candidate):
        with torch.inference_mode(False), torch.enable_grad():
            weights = adapt(images, teacher, restored, features, flow, candidate).numpy()
        error = reference - weights
        return error, float(error @ metric @ error)

    error, loss = run(target)
    if loss < 0.027:
        return target

    # Correct the aggregate feature responses with a bounded probability
    # change. The strongest evidence at the boundary limits its adjustment.
    gram = design.T @ design / len(design)
    gram.flat[::channels + 1] += 0.06
    direction = design @ np.linalg.solve(gram, metric @ error)
    probability = target.ravel()
    uncertainty = 4 * probability * (1 - probability)
    change = (0.012 - 0.004 * uncertainty) * np.tanh(
        direction / max(float(direction.std()), 0.18))
    best, best_loss = target, loss
    for scale in (0.65, 1.05, 1.40):
        candidate = np.clip(probability + scale * change, 0, 1).reshape(target.shape)
        _, candidate_loss = run(candidate)
        if candidate_loss < best_loss:
            best, best_loss = candidate, candidate_loss
    return best


def repair(images, teacher, restored, features, flow):
    """Recover material-aligned, soft boundary supervision for every frame."""
    count, height, width = images.shape
    if min(height, width) < 14:
        return expit((teacher + restored) * 0.5)

    grid = _coordinates((height, width))
    into_frame, into_reference = _transport(flow, grid, count // 2)
    margin = np.array([width - 1, height - 1], dtype=np.float32)[None, :, None, None]
    edges = np.minimum(into_frame, margin - into_frame).min(axis=1)
    valid = np.clip((edges - 0.5) / 2.0, 0, 1)

    observed = 0.5 * (teacher + restored)
    aligned = np.stack([_pull(frame, points, order=3)
                        for frame, points in zip(observed, into_frame)])
    response = np.stack([
        np.stack([_pull(channel, points, order=3) for channel in frame], axis=-1)
        for frame, points in zip(features, into_frame)
    ])
    mean_logit = _average(aligned, valid)
    mean_response = _average(response, valid)
    near = np.exp(-np.abs(mean_logit) / 7)
    # In material coordinates the ideal logit is constant in time. Centering
    # both sides of the regression isolates the changing scanner responses.
    drift = response - mean_response
    temporal_weight = valid * near
    temporal_ridge = max(temporal_weight.sum() * 0.0015, 1.e-4)
    correction = _solve_correction(drift, mean_logit - aligned, temporal_weight,
                                   temporal_ridge)
    stable = mean_logit + mean_response @ correction

    normalized = []
    for image, points in zip(images, into_frame):
        background = ndimage.gaussian_filter(image, 11.)
        local_power = ndimage.gaussian_filter((image - background)**2, 8.)
        floor = max(0.3 * float(np.median(local_power)), 1.e-6)
        normalized.append(_pull((image - background) / np.sqrt(local_power + floor),
                                points, order=3))
    atlas = _average(np.stack(normalized), valid)
    shape, quality, boundary = _capsule(atlas, stable, grid)
    channels = response.shape[-1]
    delta = drift.reshape(-1, channels)
    drift_gram = (delta.T * temporal_weight.ravel()) @ delta
    geometry, harmonics, correction, radius = _fit_material(
        grid, shape, boundary, mean_logit, mean_response, correction, drift_gram,
        valid.sum(axis=0))
    model = _radial_model(grid.reshape(2, -1), geometry, radius, harmonics).reshape(height, width)
    correction = correction.astype(np.float32)
    projected = ndimage.gaussian_filter(mean_logit + mean_response @ correction, 0.85)
    residual_band = (projected - model)[np.abs(model) < 5]
    disagreement = float(np.median(np.abs(residual_band))) if residual_band.size else 2.
    influence = np.clip((disagreement - 0.035) / 0.22, 0.14, 0.85)
    shift = _echo_adjustment(atlas, model, grid, geometry, radius, harmonics, influence)
    shape_weight = np.clip((disagreement - 0.29) / 0.7, 0, 0.78) * quality
    material = model + shift * (1 - shape_weight) + shape_weight * np.clip(shape - model, -3., 3.)

    result = []
    for t, points in enumerate(into_reference):
        pulled = _pull(material, points, order=3)
        # Outside the material overlap the frame's image-head response still
        # determines which side of the capsule the pixel lies on.
        edge = np.minimum(points, margin[0] - points).min(axis=0)
        overlap = np.clip(edge / 2 + 0.5, 0, 1)
        local = observed[t] + np.moveaxis(features[t], 0, -1) @ correction
        result.append(overlap * pulled + (1 - overlap) * local)
    logits = np.ascontiguousarray(result, dtype=np.float32)
    target = expit(logits)
    if count >= 5 and disagreement < 0.60:
        target = _condition_target(
            images, teacher, restored, features, flow, target, logits, correction)
    return target
