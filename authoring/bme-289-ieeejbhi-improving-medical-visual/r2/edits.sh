cat > phantom_fit.py <<'PY'
"""Calibrate Gaussian inserts and separate the two exposures of a packet."""

import numpy as np
from numba import njit
from scipy import ndimage
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.special import expit
from threadpoolctl import threadpool_limits


Y, X = np.mgrid[:64, :64]
ROOT8 = np.sqrt(8.0)
GEOMETRY = np.array([0.8, 0.8, 0.14, 0.14, 0.23])


def nominal(reports):
    params = reports.astype(np.float64).copy()
    params[..., 2:4] = np.log(np.maximum(params[..., 2:4], 0.35))
    return params


@njit(cache=True)
def render(params, derivatives=False):
    count = len(params)
    shapes = np.zeros((count, 64, 64), np.float64)
    jac = np.zeros((count * 6 if derivatives else 0, 64, 64), np.float64)
    for k in range(count):
        x, y, log_w, log_h, angle, peak = params[k]
        w, h = np.exp(log_w), np.exp(log_h)
        c, s = np.cos(angle), np.sin(angle)
        radius_x = 4.6 * np.sqrt((w * c)**2 + (h * s)**2)
        radius_y = 4.6 * np.sqrt((w * s)**2 + (h * c)**2)
        iw, ih = 1.0 / w**2, 1.0 / h**2
        for i in range(max(0, int(np.floor(y - radius_y))), min(64, int(np.ceil(y + radius_y)) + 1)):
            for j in range(max(0, int(np.floor(x - radius_x))), min(64, int(np.ceil(x + radius_x)) + 1)):
                u = (j - x) * c + (i - y) * s
                v = (i - y) * c - (j - x) * s
                unit = np.exp(-0.5 * (iw * u**2 + ih * v**2))
                value = unit * peak
                shapes[k, i, j] = value
                if derivatives:
                    row = k * 6
                    jac[row, i, j] = value * (iw * u * c - ih * v * s)
                    jac[row + 1, i, j] = value * (iw * u * s + ih * v * c)
                    jac[row + 2, i, j] = value * iw * u**2
                    jac[row + 3, i, j] = value * ih * v**2
                    jac[row + 4, i, j] = value * (ih - iw) * u * v
                    jac[row + 5, i, j] = unit
    return shapes, jac


def highpass(array):
    # A separable triangular smoother removes local bias while keeping
    # appreciable response at the scale of the broadest inserts.
    smooth = ndimage.uniform_filter1d(array, 11, axis=-1)
    smooth = ndimage.uniform_filter1d(smooth, 11, axis=-2)
    smooth = ndimage.uniform_filter1d(smooth, 9, axis=-1)
    smooth = ndimage.uniform_filter1d(smooth, 9, axis=-2)
    return array - smooth


def robust_flat(residual, scale):
    if scale is None:
        return np.ones(residual.size)
    return (1 + (residual.ravel() / scale)**2)**-0.5


def fit(image, guess, anchor, deviations, noise, iterations, filtered=False, robust=None):
    """Damped joint fit with Gaussian descriptor penalties."""
    if len(guess) == 0:
        return guess.copy()
    params = guess.copy()
    penalty = (noise / deviations.ravel())**2
    reference = anchor.ravel()
    signed = np.sign(anchor[:, 5])
    diagonal = np.diag_indices(params.size)
    damping = 0.025
    for _ in range(iterations):
        shapes, jac = render(params, True)
        model = shapes.sum(axis=0)
        if filtered:
            model = highpass(model)
            jac = highpass(jac)
        residual = (image - model).ravel()
        weights = robust_flat(residual, robust)
        jac = jac.reshape(params.size, -1)
        weighted = jac * weights
        hessian = weighted @ jac.T
        offset = reference - params.ravel()
        gradient = weighted @ residual + penalty * offset
        hessian[diagonal] += penalty + damping * (hessian[diagonal] + penalty)
        direction = np.linalg.solve(hessian, gradient).reshape(-1, 6)
        direction[:, :2] = np.clip(direction[:, :2], -2.5, 2.5)
        direction[:, 2:5] = np.clip(direction[:, 2:5], -0.31, 0.31)
        current_loss = np.dot(weights, residual**2) + np.dot(penalty, offset**2)
        for rate in (1.0, 0.5, 0.25):
            trial = params + rate * direction
            trial[:, :2] = np.clip(trial[:, :2], -0.15, 63.15)
            trial[:, 2:4] = np.clip(trial[:, 2:4], np.log(0.48), np.log(9.0))
            trial[:, 5] = signed * np.clip(signed * trial[:, 5], 0.0, 0.42)
            prediction = render(trial)[0].sum(axis=0)
            if filtered:
                prediction = highpass(prediction)
            error = (image - prediction).ravel()
            loss = np.dot(weights, error**2) + np.dot(penalty, (reference - trial.ravel())**2)
            if loss <= current_loss:
                params = trial
                break
        else:
            break
        if np.max(np.abs(rate * direction)) < 0.012:
            break
    return params


def shift_maps(images, params, filtered):
    """Cross-correlate each row with its detector image at nearby lags."""
    size = next_fast_len(64 + 24)
    spectra = rfft2(images, s=(size, size), axes=(-2, -1))
    lags = np.arange(-11, 12) % size
    result = np.empty((*params.shape[:2], len(lags), len(lags)))
    for i, study in enumerate(params):
        templates = render(study)[0]
        if filtered:
            templates = highpass(templates)
        normalization = np.sqrt(np.sum(templates**2, axis=(1, 2)))
        correlation = irfft2(spectra[i] * rfft2(templates, s=(size, size)).conj(), s=(size, size))
        result[i] = correlation[:, lags[:, None], lags] / np.maximum(normalization[:, None, None], 1.e-8)
    return result


def site_features(rows):
    x = (rows[:, 0] - np.where(rows[:, 0] < 32, 17, 47)) / 10
    y = (rows[:, 1] - 32) / 20
    depth = (rows[:, 5] - 0.089) / 0.031
    c, s = np.cos(2 * rows[:, 4]), np.sin(2 * rows[:, 4])
    return np.stack((
        np.ones_like(x), x, y, depth, x*y, x*x, y*y, depth*x, depth*y,
        depth**2, np.sin(2*x), np.sin(2*y), np.cos(2*x), np.cos(2*y),
        c, s, c*x, s*x, c*y, s*y, rows[:, 2] - 1.1, rows[:, 3] - 0.65,
    ), axis=1)


class Site:
    def __init__(self, nominal_params, measurements, initial=False):
        rows = nominal_params.reshape(-1, 6)
        observed = measurements.reshape(-1, 6)
        features = site_features(rows)
        errors = observed - rows
        errors[:, 4] = (errors[:, 4] + np.pi / 2) % np.pi - np.pi / 2
        errors[:, 5] = np.log(np.maximum(observed[:, 5], 0.005) / np.maximum(rows[:, 5], 0.005))
        strength = np.array([0.07, 0.8, 0.6, 0.6, 4, 4, 4, 7, 7, 12, 7, 7, 9, 9, 3, 3, 12, 12, 12, 12, 5, 5])
        self.coefficients = np.zeros((2, features.shape[1], 6))
        self.scatter = np.zeros((2, 6))
        for lung in range(2):
            mask = (rows[:, 0] >= 32) == bool(lung)
            if not np.any(mask):
                continue
            matrix, target = features[mask], errors[mask]
            for k in range(6):
                regularizer = strength.copy()
                if k < 2:
                    regularizer[14:] *= 80
                if initial:
                    regularizer[4:] *= 4
                else:
                    regularizer[1:] *= 1.4 if k >= 2 else 0.55
                scale = [0.9, 0.9, 0.19, 0.19, 0.25, 0.19][k]
                weights = np.ones(len(matrix))
                if k == 4:
                    # Angle measurements are weak for nearly circular opacities.
                    anisotropy = np.abs(rows[mask, 2] - rows[mask, 3])
                    weights = np.clip((anisotropy / 0.45)**2, 0.04, 1.0)
                base_weights = weights.copy()
                for _ in range(4):
                    left = matrix.T * weights
                    coeff = np.linalg.solve(left @ matrix + np.diag(regularizer), left @ target[:, k])
                    residual = target[:, k] - matrix @ coeff
                    weights = base_weights / np.maximum(1, np.abs(residual) / scale)
                self.coefficients[lung, :, k] = coeff
                self.scatter[lung, k] = 1.4826 * np.median(np.abs(residual - np.median(residual)))

    def predict(self, params):
        rows = params.reshape(-1, 6)
        features = site_features(rows)
        result = rows.copy()
        for lung, coeff in enumerate(self.coefficients):
            mask = (rows[:, 0] >= 32) == bool(lung)
            correction = features[mask] @ coeff
            result[mask, :5] += correction[:, :5]
            result[mask, 5] *= np.exp(np.clip(correction[:, 5], -1, 1))
        return result.reshape(params.shape)


def calibrate(images, reports):
    params = nominal(reports)
    corr = shift_maps(images, params, False)
    dy, dx = np.mgrid[-11:12, -11:12]
    guess = params.copy()
    for lung in (params[..., 0] < 32, params[..., 0] >= 32):
        if not lung.any():
            continue
        group = corr[lung]
        score = (group / np.maximum(group.max(axis=(1, 2), keepdims=True), 1e-6)).mean(axis=0)
        yy, xx = np.unravel_index(score.argmax(), score.shape)
        prior = np.exp(-((dy - dy[yy, xx])**2 + (dx - dx[yy, xx])**2) / (2 * 4.6**2))
        maxima = (group * prior).reshape(len(group), -1).argmax(axis=1)
        guess[lung, 0] += dx.ravel()[maxima]
        guess[lung, 1] += dy.ravel()[maxima]
    site = Site(params, guess, initial=True)
    # Fit simultaneously when two inserts contribute to the same pixels.
    for stage in range(2):
        prior = site.predict(params)
        if stage == 0:
            prior[..., 2:] = params[..., 2:]
            start = prior
            scale = np.array([2.0, 2.0, 0.34, 0.34, 0.49, 0.045])
        else:
            start = prior.copy()
            old_error = np.linalg.norm(measured[..., :2] - prior[..., :2], axis=-1)
            start[old_error < 1.8] = measured[old_error < 1.8]
            scale = np.array([0.85, 0.85, 0.19, 0.19, 0.28, 0.025])
        measured = np.array([
            fit(image, p, anchor, np.broadcast_to(scale, p.shape), 0.007, 13 if stage == 0 else 7)
            for image, p, anchor in zip(images, start, prior)
        ])
        site = Site(params, measured)
    return site
PY
cat >> alignment.py <<'PY'
PY
python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text()
s=s.replace('    raise NotImplementedError("complete the report branch")','''    import numpy as np
    from phantom_fit import calibrate, nominal, render, threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        site = calibrate(cal_images, cal_reports)
        params = site.predict(nominal(reports))
        result = np.array([render(study)[0].sum(axis=0) for study in params])
    return np.clip(result, 0.0, 0.8).astype(np.float32)''')
p.write_text(s)
PY
cat >> phantom_fit.py <<'PY'


def remove_reference(images, params):
    residuals = []
    for image, study in zip(images, params):
        basis = highpass(render(study)[0]).reshape(4, -1)
        gram = basis @ basis.T
        rhs = basis @ image.ravel()
        scale = 0.08 * np.median(gram.diagonal()) + 1.e-8
        coefficients = np.linalg.solve(gram + scale * np.eye(4), rhs)
        residuals.append(image - (coefficients @ basis).reshape(64, 64))
    return np.array(residuals)


def initial_translation(images, params):
    residuals = remove_reference(images, params)
    scores = shift_maps(residuals, params, True)
    # Pool positive evidence across the simultaneous acquisition.
    positive = np.clip(scores, 0.0, 0.38)
    objective = (positive**1.5).mean(axis=(0, 1))
    y, x = np.mgrid[-11:12, -11:12]
    radius = np.hypot(x, y)
    objective *= np.exp(-0.10 * np.maximum(3.5 - radius, 0)**2 - 0.11 * np.maximum(radius - 8.8, 0)**2)
    j, i = np.unravel_index(objective.argmax(), objective.shape)
    shift = np.array([x[j, i], y[j, i]], dtype=float)
    for axis, at in enumerate((i, j)):
        if 0 < at < len(objective) - 1:
            curve = objective[j, :] if axis == 0 else objective[:, i]
            left, middle, right = curve[at - 1:at + 2]
            if 2 * middle > left + right:
                shift[axis] += 0.5 * (right - left) / (2 * middle - left - right)
    return shift


def anchors_for_packet(prior, shift, gain, reference):
    current = prior.copy()
    current[..., :2] = np.clip(current[..., :2] + shift, 0, 63)
    current[..., 5] *= gain
    old = prior.copy()
    old[..., 5] *= reference
    return np.concatenate((current, old), axis=1)


def initial_levels(images, prior, shift):
    anchor = anchors_for_packet(prior, shift, 1.0, 1.0)
    factors = []
    for image, study in zip(images, anchor):
        basis = highpass(render(study)[0]).reshape(8, -1)
        gram = basis @ basis.T
        ridge = np.maximum(0.06 * gram.diagonal(), 0.00001)
        factors.append(np.linalg.solve(gram + np.diag(ridge), basis @ image.ravel()))
    factors = np.array(factors)
    ref = factors[:, 4:].ravel()
    # Use the asymmetry of the larger aligned coefficients to infer the
    # reference sign. Absent prior inserts contribute mostly near zero.
    asymmetry = np.mean(np.clip(ref, -1.0, 1.0) * np.minimum(np.abs(ref), 0.8))
    sign = 1.0 if asymmetry >= 0 else -1.0
    aligned = sign * ref
    b = np.clip(np.quantile(aligned, 0.79) * 1.08, 0.36, 0.90) * sign
    g = np.clip(np.quantile(factors[:, :4], 0.68) * 1.05, 0.72, 1.28)
    return g, b


def packet_noise(images, anchor):
    residuals = remove_reference(images, anchor[:, 4:])
    smoothed = ndimage.gaussian_filter(residuals, (0, 1.35, 1.35))
    samples = []
    for image, study in zip(smoothed, anchor):
        distance = ((X - study[:, 0, None, None])**2 + (Y - study[:, 1, None, None])**2).min(axis=0)
        keep = (distance > 72) & (X > 4) & (X < 59) & (Y > 4) & (Y < 59)
        samples.append(image[keep])
    pooled = np.concatenate(samples)
    if not len(pooled):
        return 0.02
    rms = 1.4826 * np.median(np.abs(pooled - np.median(pooled)))
    return np.clip(4.2 * rms, 0.013, 0.095)


@njit(cache=True)
def support_scores(gram, rhs, precision, shape_cost, reference_odds):
    scores = np.full(256, -1.e9)
    best_mask = 0
    best_score = -1.e9
    best_factors = np.zeros(8)
    rows = np.empty(8, np.int64)
    lower = np.empty((8, 8))
    intermediate = np.empty(8)
    factors = np.empty(8)
    for mask in range(256):
        n, current = 0, 0
        for k in range(8):
            if mask & (1 << k):
                rows[n] = k
                n += 1
                if k < 4:
                    current += 1
        if current < 2:
            continue
        score = 0.68 * current + reference_odds * (n - current)
        for i in range(n):
            k = rows[i]
            for j in range(i + 1):
                l = rows[j]
                value = gram[k, l]
                for u in range(j):
                    value -= lower[i, u] * lower[j, u]
                if i == j:
                    lower[i, j] = np.sqrt(max(value + precision[k], 1.e-9))
                else:
                    lower[i, j] = value / lower[j, j]
            value = rhs[k] + precision[k]
            for u in range(i):
                value -= lower[i, u] * intermediate[u]
            intermediate[i] = value / lower[i, i]
            score += 0.5 * (intermediate[i]**2 - precision[k] - shape_cost[k])
            score -= np.log(lower[i, i] / np.sqrt(precision[k]))
        for i in range(n - 1, -1, -1):
            value = intermediate[i]
            for j in range(i + 1, n):
                value -= lower[j, i] * factors[j]
            factors[i] = value / lower[i, i]
            if factors[i] < 0:
                score -= 35.0 * factors[i]**2 + 3.5
        scores[mask] = score
        if score > best_score:
            best_score, best_mask = score, mask
            best_factors[:] = 0
            for i in range(n):
                best_factors[rows[i]] = max(factors[i], 0.0)
    posterior = np.zeros(8)
    normalizer = 0.0
    for mask in range(256):
        weight = np.exp((scores[mask] - best_score) / 0.95)
        normalizer += weight
        for k in range(8):
            if mask & (1 << k):
                posterior[k] += weight
    return best_mask, best_factors, posterior / normalizer


def choose_support(image, candidates, anchor, deviations, noise, reference_odds, weights):
    unit = candidates.copy()
    unit[:, 5] = anchor[:, 5]
    basis = highpass(render(unit)[0]).reshape(8, -1)
    weighted = basis * (weights / noise**2)
    shape_cost = np.sum(((unit[:, :5] - anchor[:, :5]) / deviations[:, :5])**2, axis=1)
    precision = (anchor[:, 5] / deviations[:, 5])**2
    mask, factors, probabilities = support_scores(weighted @ basis.T, weighted @ image.ravel(),
                                                  precision, shape_cost, reference_odds)
    return factors, probabilities, (mask & (1 << np.arange(8))) != 0


def packet_study(image, anchor, noise, reference_odds=0.0, preliminary=False, start=None):
    deviations = np.empty_like(anchor)
    deviations[:4, :5] = [1.30, 1.30, 0.20, 0.20, 0.29]
    deviations[4:, :5] = [0.75, 0.75, 0.13, 0.13, 0.21]
    deviations[:, 5] = np.abs(anchor[:, 5]) * ([0.38] * 4 + [0.34] * 4 if preliminary else [0.25] * 4 + [0.24] * 4)
    if start is None:
        candidates = anchor.copy()
    else:
        candidates = start.copy()
        candidates[:, :2] = np.clip(candidates[:, :2], anchor[:, :2] - 3.7, anchor[:, :2] + 3.7)
    robust = max(0.013, noise * 0.54)
    weights = np.ones(image.size)
    factors, probabilities, active = choose_support(image, candidates, anchor, deviations, noise, reference_odds, weights)
    for iteration in range(1 if preliminary else 2):
        candidates[:, 5] = anchor[:, 5] * factors
        candidates[active] = fit(image, candidates[active], anchor[active], deviations[active], noise,
                                 7 if preliminary else 8, True, robust)
        model = highpass(render(candidates)[0].sum(axis=0))
        residual = image - model
        weights = robust_flat(residual, robust)
        # An omitted insert can have a better match a pixel or two from
        # its anchor. Test that possibility against the joint residual.
        for k in np.flatnonzero(~active):
            unit = candidates[k:k + 1].copy()
            unit[:, 5] = anchor[k, 5]
            template = highpass(render(unit)[0][0])
            response = np.sum(template * residual) / max(np.sum(template**2), 1.e-9)
            if response > (0.14 if not preliminary else 0.28) or probabilities[k] > 0.12:
                unit[:, 5] *= np.clip(response, 0.32, 1.1)
                candidates[k:k + 1] = fit(residual, unit, anchor[k:k + 1], deviations[k:k + 1],
                                           noise, 5, True, robust)
        factors, probabilities, active = choose_support(image, candidates, anchor, deviations, noise,
                                                         reference_odds, weights)
    candidates[:, 5] = anchor[:, 5] * factors
    # Keep a calibrated conditional field even for uncertain support.
    if not preliminary:
        candidates[active] = fit(image, candidates[active], anchor[active], deviations[active], noise, 5, True, robust)
        candidates[~active, 5] = anchor[~active, 5]
    return candidates, probabilities, active


def reconstruct(images, params):
    filtered = highpass(images.astype(np.float64))
    shift = initial_translation(filtered, params)
    gain, reference = initial_levels(filtered, params, shift)
    anchor = anchors_for_packet(params, shift, gain, reference)
    noise = packet_noise(filtered, anchor)

    first = [packet_study(image, row, noise, preliminary=True) for image, row in zip(filtered, anchor)]
    measurements, support, active = map(np.array, zip(*first))
    supported = (support[:, :4] > 0.80) & active[:, :4]
    interior = np.all((anchor[:, :4, :2] > 1) & (anchor[:, :4, :2] < 62), axis=2)
    use = supported & interior
    if use.sum() >= 5:
        delta = measurements[:, :4, :2] - anchor[:, :4, :2]
        shift += np.clip(np.median(delta[use], axis=0), -1.4, 1.4)
        ratio = measurements[:, :4, 5] / np.maximum(params[:, :, 5], 1.e-6)
        gain = np.clip(np.median(ratio[use]), 0.7, 1.3)
    use = (support[:, 4:] > 0.83) & active[:, 4:]
    if use.sum() >= 5:
        ratio = np.abs(measurements[:, 4:, 5]) / np.maximum(params[:, :, 5], 1.e-6)
        reference = np.sign(reference) * np.clip(np.median(ratio[use]), 0.35, 0.9)
    prevalence = np.clip(support[:, 4:].mean(), 0.16, 0.85)
    odds = np.log(prevalence / (1.0 - prevalence))
    anchor = anchors_for_packet(params, shift, gain, reference)
    warm = np.where(active[..., None], measurements, anchor)
    final = [packet_study(image, row, noise, odds, start=start)
             for image, row, start in zip(filtered, anchor, warm)]
    measurements, support, _ = map(np.array, zip(*final))
    result = measurements[:, :4].copy()
    result[..., 5] /= gain
    return result, support[:, :4]


def projections(params, support):
    n = len(params)
    keys = np.zeros((n, 4096, 8), dtype=np.float32)
    mass = np.empty((n, 4), dtype=np.float32)
    for i, study in enumerate(params):
        x, y, w, h, angle, peak = study.T
        dx, dy = X - x[:, None, None], Y - y[:, None, None]
        c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
        logits = -0.5 * (((dx * c + dy * s) / np.exp(w)[:, None, None])**2
                         + ((dy * c - dx * s) / np.exp(h)[:, None, None])**2)
        keys[i, :, :4] = (ROOT8 * logits.reshape(4, -1).T).astype(np.float32)
        unit_mass = np.exp(logits).sum(axis=(1, 2))
        mass[i] = np.minimum(30, unit_mass * np.clip(peak, 0, 0.349))
    queries = np.broadcast_to(np.eye(8, dtype=np.float32)[:4], (n, 4, 8)).copy()
    words = queries.copy()
    visual = np.zeros((n, 5, 8), dtype=np.float32)
    visual[:, :4, :4] = -3.0
    index = np.arange(4)
    confidence = np.clip(support, 1.e-9, 1 - 1.e-9)
    visual[:, index, index] = (0.1 * (np.log(confidence) - np.log1p(-confidence))).astype(np.float32)
    return queries, keys, mass, words, visual
PY
python3 - <<'PY'
from pathlib import Path
p=Path('encoder.py')
s=p.read_text().replace('    raise NotImplementedError("complete the local image and observation encoder")','''    from phantom_fit import calibrate, nominal, projections, reconstruct, threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        site = calibrate(cal_images, cal_reports)
        params = site.predict(nominal(reports))
        current, support = reconstruct(images, params)
        return projections(current, support)''')
p.write_text(s)
PY
cat >> phantom_fit.py <<'PY'


def centered_patches(images):
    patches = images.reshape(-1, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)
    return patches - patches.mean(axis=-1, keepdims=True)


def covariance_proxies(site, reported):
    """Encode expected patch covariances under fitted descriptor scatter."""
    params = site.predict(reported)
    # An orthonormal basis of the vectors with zero patch mean.
    basis = np.zeros((63, 64))
    for k in range(63):
        basis[k, :k + 1] = 1 / np.sqrt((k + 1) * (k + 2))
        basis[k, k + 1] = -(k + 1) * basis[k, 0]
    offsets = np.concatenate((np.eye(6), -np.eye(6))) * np.sqrt(6)
    output = []
    for study, rows in zip(params, reported):
        mean = np.zeros((64, 64))
        scatter = np.zeros((64, 64))
        for component, row in zip(study, rows):
            scale = site.scatter[int(row[0] >= 32)]
            scale = np.minimum(scale, [1., 1., .26, .26, .32, .26])
            perturbation = offsets * scale
            samples = component + perturbation
            samples[:, 5] = component[5] * np.exp(perturbation[:, 5])
            patches = centered_patches(render(samples)[0])
            average = patches.mean(axis=0)
            differences = patches - average
            scatter += (differences @ differences.transpose(0, 2, 1)).mean(axis=0)
            mean += average
        eigenvalues, eigenvectors = np.linalg.eigh(mean @ mean.T + scatter)
        # The centred patch space has dimension 63. Keep its best
        # rank-63 Gram approximation and orient it toward the mean image.
        eigenvectors = eigenvectors[:, 1:]
        root = eigenvectors * np.sqrt(np.maximum(eigenvalues[1:], 0))
        u, _, v = np.linalg.svd(root.T @ mean @ basis.T, full_matrices=False)
        patches = root @ (u @ v @ basis)
        patches -= patches.min(axis=1, keepdims=True)
        output.append(patches.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64))
    return np.clip(output, 0.0, 0.8).astype(np.float32)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text()
s=s[:s.index('    import numpy as np',s.index('# === extension ==='))]+'''    from phantom_fit import calibrate, covariance_proxies, nominal, threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        site = calibrate(cal_images, cal_reports)
        return covariance_proxies(site, nominal(reports))
'''
p.write_text(s)
PY
cp phantom_fit.py /tmp/phantom_before.py
python3 - <<'PY'
from pathlib import Path
p=Path("phantom_fit.py")
s=p.read_text().replace('import numpy as np','from collections import OrderedDict\nfrom hashlib import sha256\n\nimport numpy as np',1)
s=s.replace('from scipy.special import expit\n','').replace('GEOMETRY = np.array([0.8, 0.8, 0.14, 0.14, 0.23])','_SITE_CACHE = OrderedDict()')
s=s.replace('def calibrate(images, reports):\n', '''def calibrate(images, reports):
    key = (
        images.shape, reports.shape,
        sha256(np.ascontiguousarray(images)).digest(),
        sha256(np.ascontiguousarray(reports)).digest(),
    )
    if key not in _SITE_CACHE:
        _SITE_CACHE[key] = fit_site(images, reports)
        if len(_SITE_CACHE) > 24:
            _SITE_CACHE.popitem(last=False)
    _SITE_CACHE.move_to_end(key)
    return _SITE_CACHE[key]


def fit_site(images, reports):
''')
s=s.replace('            if factors[i] < 0:\n                score -= 35.0 * factors[i]**2 + 3.5','''            # Signal well below the calibrated range is more readily
            # explained by unrelated background than a reported insert.
            floor = 0.57 if rows[i] < 4 else 0.53
            deficit = max(floor - factors[i], 0.0)
            score -= 110.0 * deficit**2''')
s=s.replace(' / 0.95)', ' / 1.30)')
start=s.index('def packet_study(')
s=s[:start]+'''def recenter(residual, initial, anchor, deviations, noise, robust, current):
    """Search a small lattice so narrow inserts can escape a poor local seed."""
    step = 1.65 if current else 1.0
    grid = np.array([-2, -1, 0, 1, 2]) * step
    dx, dy = np.meshgrid(grid, grid)
    trials = np.repeat(anchor[None], dx.size + 1, axis=0)
    trials[:-1, :2] += np.stack((dx.ravel(), dy.ravel()), axis=1)
    trials[-1, :5] = initial[:5]
    trials[:, :2] = np.clip(trials[:, :2], 0, 63)
    templates = highpass(render(trials)[0]).reshape(len(trials), -1)
    # Evaluate clipped signal amplitudes with the fitted descriptor prior.
    dot = templates @ residual.ravel()
    energy = np.einsum("ij,ij->i", templates, templates)
    precision = (noise * anchor[5] / deviations[5])**2
    factors = np.clip((dot + precision) / (energy + precision), 0.0, 1.7)
    cost = np.sum(((trials[:, :5] - anchor[:5]) / deviations[:5])**2, axis=1)
    score = 2 * dot * factors - energy * factors**2 - precision * (factors - 1)**2 - noise**2 * cost
    k = int(np.argmax(score))
    if dot[k] < 0.24 * energy[k]:
        return initial
    trial = trials[k:k + 1].copy()
    trial[:, 5] *= max(factors[k], 0.25)
    return fit(residual, trial, anchor[None], deviations[None], noise, 5, True, robust)[0]


'''+s[start:]
start=s.index('        # An omitted insert')
end=s.index('        factors, probabilities, active = choose_support',start)
s=s[:start]+'''        # Reconsider omitted rows against the joint residual. An active
        # neighbour with a matching sign may already explain their pixels.
        components = highpass(render(candidates)[0])
        for k in np.flatnonzero(~active):
            distances = np.linalg.norm(candidates[:, :2] - anchor[k, :2], axis=1)
            same_sign = np.sign(anchor[:, 5]) == np.sign(anchor[k, 5])
            near = np.flatnonzero(active & same_sign & (distances < 4.1))
            alternative = residual.copy()
            if len(near):
                closest = near[distances[near].argmin()]
                weight = 0.7 * np.exp(-0.5 * (distances[closest] / 4.0)**2)
                alternative += weight * components[closest]
            candidates[k] = recenter(alternative, candidates[k], anchor[k], deviations[k],
                                     noise, robust, k < 4)
'''+s[end:]
# Preserve amplitudes until the model includes the recentered candidate.
p.write_text(s)
PY
cp phantom_fit.py /tmp/phantom_seeded.py
python3 - <<'PY'
from pathlib import Path
p=Path('phantom_fit.py')
s=p.read_text()
s=s.replace('    precision = (anchor[:, 5] / deviations[:, 5])**2\n    mask, factors, probabilities = support_scores(weighted @ basis.T, weighted @ image.ravel(),\n', '''    precision = (anchor[:, 5] / deviations[:, 5])**2
    gram = weighted @ basis.T
    width, height = np.exp(unit[:, 2:4]).T
    c, s = np.cos(unit[:, 4]), np.sin(unit[:, 4])
    # Approximate marginalization over the five fitted shape parameters.
    # Flexibility carries a cost even when the fitted offsets are small.
    curvature = np.stack((
        0.5 * ((c / width)**2 + (s / height)**2),
        0.5 * ((s / width)**2 + (c / height)**2),
        np.full(8, 0.75),
        np.full(8, 0.75),
        0.25 * (width / height - height / width)**2,
    ), axis=1)
    information = gram.diagonal()[:, None] * curvature * deviations[:, :5]**2
    shape_cost += 0.65 * np.log1p(information).sum(axis=1)
    mask, factors, probabilities = support_scores(gram, weighted @ image.ravel(),
''')
p.write_text(s)
PY
cp phantom_fit.py /tmp/phantom_marginal.py
python3 - <<'PY'
from pathlib import Path
p=Path('phantom_fit.py')
s=p.read_text()
s=s.replace('    return best_mask, best_factors, posterior / normalizer','    return best_mask, best_factors, posterior / normalizer, scores')
s=s.replace('    precision = (anchor[:, 5] / deviations[:, 5])**2\n    gram = weighted @ basis.T\n    width, height = np.exp(unit[:, 2:4]).T', '''    precision = (anchor[:, 5] / deviations[:, 5])**2
    gram = weighted @ basis.T
    shape_cost += shape_complexity(unit, gram.diagonal(), deviations)
    mask, factors, probabilities, scores = support_scores(
        gram, weighted @ image.ravel(), precision, shape_cost, reference_odds
    )
    return factors, probabilities, (mask & (1 << np.arange(8))) != 0, scores


def shape_complexity(unit, energy, deviations):
    width, height = np.exp(unit[:, 2:4]).T''')
s=s.replace('np.full(8, 0.75)', 'np.full(len(unit), 0.75)')
start=s.index('    information = gram.diagonal()')
end=s.index('def recenter(', start)
s=s[:start]+'''    information = energy[:, None] * curvature * deviations[:, :5]**2
    return 0.65 * np.log1p(information).sum(axis=1)


def refit_hypotheses(image, candidates, anchor, deviations, noise, robust, reference_odds, scores):
    """Compare close support hypotheses after fitting their own geometries."""
    masks = np.argsort(-scores)
    best = masks[0]
    model_masks = [best]
    patterns = {best & 15}
    for mask in masks[1:]:
        if scores[mask] < scores[best] - 21:
            break
        if (mask & 15) in patterns and (len(model_masks) > 1 or scores[mask] < scores[best] - 4):
            continue
        model_masks.append(mask)
        patterns.add(mask & 15)
        if len(model_masks) >= 5:
            break

    models, selections, evidence = [], [], []
    flags = 1 << np.arange(8)
    for mask in model_masks:
        active = (mask & flags) != 0
        estimate = candidates[active].copy()
        levels = anchor[active, 5]
        estimate[:, 5] = levels * np.clip(estimate[:, 5] / levels, 0.50, 1.6)
        center = anchor[active]
        scales = deviations[active]
        estimate = fit(image, estimate, center, scales, noise, 7, True, robust)
        components = highpass(render(estimate)[0])
        error = (image - components.sum(axis=0)) / robust
        energy = np.sum(components**2, axis=(1, 2)) / noise**2
        complexity = shape_complexity(estimate, energy, scales)
        ratio = estimate[:, 5] / levels
        deficit = np.maximum(np.where(active.nonzero()[0] < 4, .57, .53) - ratio, 0.0)
        penalty = np.sum(((estimate - center) / scales)**2) / 2
        penalty += 110 * np.dot(deficit, deficit) + complexity.sum() / 2
        penalty += 0.5 * np.log1p(energy * (scales[:, 5] / levels)**2).sum()
        mismatch = (np.hypot(1, error) - 1).sum() * (robust / noise)**2
        evidence.append(-mismatch - penalty + 0.68 * active[:4].sum() + reference_odds * active[4:].sum())
        result = anchor.copy()
        result[active] = estimate
        models.append(result)
        selections.append(active)
    evidence = np.array(evidence)
    chosen = evidence.argmax()
    weights = np.exp((evidence - evidence[chosen]) / 1.55)
    selected = np.array(selections)
    probabilities = weights @ selected / weights.sum()
    # Conditional on being present, take the geometry of the strongest
    # hypothesis containing each row.
    params = models[chosen].copy()
    for k in range(8):
        present = np.flatnonzero(selected[:, k])
        if len(present):
            params[k] = models[present[evidence[present].argmax()]][k]
    return params, probabilities, selections[chosen]


'''+s[end:]
s=s.replace('factors, probabilities, active = choose_support','factors, probabilities, active, scores = choose_support')
s=s.replace('''        candidates[active] = fit(image, candidates[active], anchor[active], deviations[active], noise, 5, True, robust)
        candidates[~active, 5] = anchor[~active, 5]''','''        candidates, revised, active = refit_hypotheses(
            image, candidates, anchor, deviations, noise, robust, reference_odds, scores
        )
        probabilities = 0.92 * revised + 0.08 * probabilities''')
p.write_text(s)
PY
cp phantom_fit.py /tmp/phantom_hypotheses.py
python3 - <<'PY'
from pathlib import Path
p=Path('phantom_fit.py')
s=p.read_text().replace('    return array - smooth\n','''    residual = array - smooth
    # Rib residuals persist over longer horizontal distances than inserts.
    return residual - 0.67 * ndimage.uniform_filter1d(residual, 19, axis=-1)
''',1)
p.write_text(s)
PY
cp phantom_fit.py /tmp/phantom_horizontal.py
python3 - <<'PY'
from pathlib import Path
p=Path('phantom_fit.py')
s=p.read_text().replace('from scipy.fft import rfft2, irfft2, next_fast_len','from scipy.fft import rfft2, irfft2, next_fast_len\nfrom scipy.special import expit')
s=s.replace('''        probabilities = 0.92 * revised + 0.08 * probabilities
    return candidates, probabilities, active''','''        probabilities = 0.92 * revised + 0.08 * probabilities
        # A report-independent opacity can still win against a model
        # containing only noise. Compare its descriptor likelihood against
        # a broad contamination model before attributing it to the sentence.
        mismatch = (candidates[:4] - anchor[:4]) / deviations[:4]
        cost = np.sum(mismatch**2, axis=1)
        probabilities[:4] *= expit((16.5 - cost) / 2.7)
    return candidates, probabilities, active''')
p.write_text(s)
PY
sed -i 's/expit((16.5 - cost) \/ 2.7)/expit((18.0 - cost) \/ 2.7)/' phantom_fit.py
sed -i 's/expit((18.0 - cost) \/ 2.7)/expit((19.5 - cost) \/ 2.7)/' phantom_fit.py
