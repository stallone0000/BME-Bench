set -eu
# item 9
sed -i '/        raise NotImplementedError/,$d' nets/decoder.py
cat >> nets/decoder.py <<'PY'
        from scipy.ndimage import gaussian_filter1d, uniform_filter1d
        from scipy.signal import fftconvolve, firwin
        import numpy as np

        high = firwin(41, 0.70, pass_zero=False)
        quiet_high = fftconvolve(quiet, high[None, :], mode="same")[:, 20:-20]
        receiver = np.sqrt(np.mean(quiet_high**2, axis=1) / (high @ high))
        receiver = np.maximum(receiver, 1e-6)
        noise = quiet / receiver[:, None]
        data = radar / receiver[:, None]
        atoms = kernel / receiver[None, None, :, None]

        # Estimate the motion subspace in the packet band, above breathing.
        band = firwin(81, [0.055, 0.34], pass_zero=False)
        motion = fftconvolve(noise, band[None, :], mode="same")[:, 40:-40]
        covariance = motion @ motion.T / (motion.shape[1] * (band @ band))
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        modes = eigenvectors[:, -4:]
        power = np.maximum(eigenvalues[-4:] - 1.25, 0.)
        transform = np.eye(len(receiver)) + (
            modes * (1. / np.sqrt(1. + 2.4 * power) - 1.)
        ) @ modes.T

        # Bursts also raise the power above the usable packet frequencies.
        high_data = fftconvolve(data, high[None, :], mode="same")
        local_power = uniform_filter1d(high_data**2, 31, axis=-1) / (high @ high)
        burst = gaussian_filter1d(np.maximum(local_power - 2.6, 0.0), 4., axis=-1)
        weights = 1. / np.sqrt(1. + burst)

        data = transform @ (data - gaussian_filter1d(data, 11., axis=-1, mode="nearest"))
        atoms = np.pad(atoms, ((0, 0), (0, 0), (0, 0), (19, 19)))
        atoms -= gaussian_filter1d(atoms, 11., axis=-1, mode="constant")
        atoms = (transform @ atoms).transpose(0, 1, 3, 2).copy()
        return data.T.copy(), atoms, weights.T.copy(), count
PY
sed -i '/        raise NotImplementedError/,$d' nets/ODE_solver.py
cat >> nets/ODE_solver.py <<'PY'
        return _recover_beats(*x)


import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import least_squares, lsq_linear
from scipy.signal import fftconvolve


def _correlate(data, atoms):
    return fftconvolve(
        data[None, None, :, :], atoms[:, :, ::-1, :], mode="same", axes=2
    ).sum(axis=-1)


def _initial_path(correlation, atoms, count):
    n = correlation.shape[-1]
    score = np.full(n, -np.inf)
    gap = np.full(n, 56)
    for orientation in np.linspace(-1., 1., 9):
        templates = atoms[:, 0] + orientation * atoms[:, 1]
        norms = np.sum(templates**2, axis=(1, 2))
        dots = correlation[:, 0] + orientation * correlation[:, 1]
        gains = np.clip(dots / np.maximum(norms[:, None], 1e-12),
                        [[0.48], [0.336]], [[1.70], [1.19]])
        power = (2 * dots - gains * norms[:, None]) * gains
        for delay in range(38, 75):
            joint = power[0, :-delay] + power[1, delay:]
            better = joint > score[:-delay]
            score[:-delay][better] = joint[better]
            gap[:-delay][better] = delay

    # State is the integer center of the first packet. Backtrack the best
    # complete path with the two endpoint margins and exactly count beats.
    path = np.full((count, n), -np.inf)
    path[0, 97:159] = score[97:159]
    for beat in range(1, count):
        best = maximum_filter1d(path[beat - 1], 159, mode="constant", cval=-np.inf)
        path[beat, 170:] = score[170:] + best[:-170]
    end = max(0, n - 153)
    last = path[-1, end:n - 102]
    if not last.size or not np.isfinite(last).any():
        return np.linspace(120., n - 125., count).astype(int), np.full(count, 56)
    centers = np.empty(count, dtype=int)
    centers[-1] = end + last.argmax()
    for beat in range(count - 1, 0, -1):
        stop = centers[beat] - 91 + 1
        start = max(0, centers[beat] - 249)
        centers[beat - 1] = start + path[beat - 1, start:stop].argmax()
    return centers, gap[centers]


def _atom_bank(atoms, start, stop, centers, vibrations):
    half = atoms.shape[-2] // 2
    bank = np.zeros((stop - start, atoms.shape[-1], 2 * len(centers)))
    for index, (center, vibration) in enumerate(zip(centers, vibrations)):
        left = max(start, center - half)
        right = min(stop, center + half + 1)
        if right > left:
            bank[left - start:right - start, :, 2 * index:2 * index + 2] = (
                atoms[vibration, :, left - center + half:right - center + half]
                .transpose(1, 2, 0)
            )
    return bank


def _packet_moments(data, atoms, centers):
    half = atoms.shape[-2] // 2
    indices = centers[:, None] + np.arange(-half, half + 1)
    frames = data[np.clip(indices, 0, len(data) - 1)].copy()
    frames[(indices < 0) | (indices >= len(data))] = 0.
    return np.einsum("ktc,bt c->kb", frames, atoms, optimize=True)


def _primary(correlation, atoms, center):
    gram = atoms[0].reshape(2, -1) @ atoms[0].reshape(2, -1).T
    amplitude, angular = np.linalg.solve(
        gram + np.eye(2) * 1e-9, correlation[0, :, center]
    )
    amplitude = np.clip(amplitude, 0.46, 1.73)
    return amplitude, np.clip(angular / amplitude, -1., 1.)


def _echo_search(residual, atoms, center, amplitude, orientation, gap):
    # Jointly score the second vibration and a possible return over all
    # relative centers. Fractional centers use the same linear deposition
    # convention as the fit below.
    origin = int(np.floor(center))
    second = origin + np.arange(38., 75., 0.5)
    echo = origin + np.arange(42., 70., 0.5)
    half = atoms.shape[-2] // 2
    left = max(0, origin + 38 - half)
    right = min(len(residual), origin + 76 + half)
    if right <= left:
        return center + gap, None
    template = atoms[1, 0] + orientation * atoms[1, 1]
    second_integer = np.arange(origin + 38, origin + 76)
    echo_integer = np.arange(origin + 42, origin + 71)
    y = residual[left:right].ravel()
    second_bank = _atom_bank(atoms, left, right, second_integer,
                             np.ones(len(second_integer), dtype=int))
    pulse = (second_bank[:, :, ::2] + orientation * second_bank[:, :, 1::2])
    pulse = pulse.reshape(len(y), -1)
    echo_bank = _atom_bank(atoms, left, right, echo_integer,
                           np.zeros(len(echo_integer), dtype=int)).reshape(len(y), -1)
    # Integer Gram products are enough for every half-sample trial.
    design = np.column_stack((pulse, echo_bank))
    gram = design.T @ design
    dots = design.T @ y
    a = np.arange(len(second)) // 2
    a = np.stack((a, a + 1), axis=-1)
    e = np.arange(len(echo)) // 2
    e = len(second_integer) + 2 * np.stack((e, e + 1), axis=-1)
    wa = np.column_stack((1. - second % 1, second % 1))
    we = np.column_stack((1. - echo % 1, echo % 1))
    aa = np.einsum("ki,kij,kj->k", wa, gram[a[:, :, None], a[:, None, :]], wa)
    ae = np.einsum("ki,kilj,lj->kl", wa, gram[a[:, :, None, None], e[None, None, :, :]], we)
    ap = np.einsum("ki,kilj,lj->kl", wa, gram[a[:, :, None, None], e[None, None, :, :] + 1], we)
    ee = np.einsum("ki,kij,kj->k", we, gram[e[:, :, None], e[:, None, :]], we)
    ep = np.einsum("ki,kij,kj->k", we, gram[e[:, :, None], e[:, None, :] + 1], we)
    pp = np.einsum("ki,kij,kj->k", we, gram[e[:, :, None] + 1, e[:, None, :] + 1], we)
    da = np.sum(dots[a] * wa, axis=1)
    de = np.sum(dots[e] * we, axis=1)
    dp = np.sum(dots[e + 1] * we, axis=1)

    min_gain = max(0.28, 0.7 * (1.45 - amplitude))
    max_gain = min(1.25, 0.7 * (2.56 - amplitude))
    duration_low = np.clip((56. - 12. - (second - center)) / 5., -1., 1.)
    duration_high = np.clip((56. + 12. - (second - center)) / 5., -1., 1.)
    lower = np.maximum(min_gain, 0.7 * amplitude * (1. - 0.36 * duration_high)
                       / (1. + 0.36 * duration_high) - 0.095)
    upper = np.minimum(max_gain, 0.7 * amplitude * (1. - 0.36 * duration_low)
                       / (1. + 0.36 * duration_low) + 0.095)
    lower = np.minimum(lower, upper)
    direct = np.clip(da / np.maximum(aa, 1e-9), lower, upper)
    direct_score = (2 * da - aa * direct) * direct
    best = int(np.argmax(direct_score))
    best_score = direct_score[best] + 27.
    answer = (second[best], direct[best], None)

    # Profile echo coefficients in the interior and on the four edges of
    # its physical gain/orientation region.
    det = np.maximum(ee * pp - ep**2, 1e-9)
    coef_a = (pp * ae - ep * ap) / det
    coef_p = (ee * ap - ep * ae) / det
    data_a = (pp * de - ep * dp) / det
    data_p = (ee * dp - ep * de) / det
    secondary = np.clip((da[:, None] - ae * data_a - ap * data_p) /
                        np.maximum(aa[:, None] - ae * coef_a - ap * coef_p, 1e-9),
                        lower[:, None], upper[:, None])
    echo_gain = data_a - secondary * coef_a
    echo_angle = data_p - secondary * coef_p
    candidates = [(secondary, echo_gain, echo_angle,
                   (echo_gain >= .25) & (echo_gain <= .89)
                   & (np.abs(echo_angle) <= 1.08 * echo_gain))]
    for sign in (-1.08, 1.08):
        cross = ae + sign * ap
        norm = ee + 2 * sign * ep + sign**2 * pp
        dot = de + sign * dp
        secondary = np.clip((da[:, None] - cross * dot / np.maximum(norm, 1e-9)) /
                            np.maximum(aa[:, None] - cross**2 / np.maximum(norm, 1e-9), 1e-9),
                            lower[:, None], upper[:, None])
        echo_gain = np.clip((dot - cross * secondary) / np.maximum(norm, 1e-9), .25, .89)
        secondary = np.clip((da[:, None] - cross * echo_gain) /
                            np.maximum(aa[:, None], 1e-9), lower[:, None], upper[:, None])
        candidates.append((secondary, echo_gain, sign * echo_gain, True))
    for gain in (.25, .89):
        adjusted = da[:, None] - gain * ae
        angle_dot = dp - gain * ep
        secondary = np.clip((adjusted - ap * angle_dot / np.maximum(pp, 1e-9)) /
                            np.maximum(aa[:, None] - ap**2 / np.maximum(pp, 1e-9), 1e-9),
                            lower[:, None], upper[:, None])
        angle = np.clip((angle_dot - ap * secondary) / np.maximum(pp, 1e-9),
                        -1.08 * gain, 1.08 * gain)
        secondary = np.clip((adjusted - ap * angle) / np.maximum(aa[:, None], 1e-9),
                            lower[:, None], upper[:, None])
        candidates.append((secondary, gain, angle, True))

    for a1, e0, e1, valid in candidates:
        score = (2 * (da[:, None] * a1 + de * e0 + dp * e1)
                 - aa[:, None] * a1**2 - ee * e0**2 - pp * e1**2
                 - 2 * (ae * a1 * e0 + ap * a1 * e1 + ep * e0 * e1))
        score = np.where(valid, score, -np.inf)
        i, j = np.unravel_index(score.argmax(), score.shape)
        if score[i, j] > best_score:
            best_score = score[i, j]
            gain = np.broadcast_to(e0, score.shape)[i, j]
            answer = (second[i], a1[i, j], (echo[j], gain, e1[i, j] / gain))
    return answer


def _apply_packet(data, atoms, vibration, center, gain, orientation):
    integer = int(np.floor(center))
    fraction = center - integer
    half = atoms.shape[-2] // 2
    packet = gain * (atoms[vibration, 0] + orientation * atoms[vibration, 1])
    for shift, weight in ((integer, 1. - fraction), (integer + 1, fraction)):
        start = max(0, shift - half)
        stop = min(len(data), shift + half + 1)
        if stop > start:
            data[start:stop] += weight * packet[start - shift + half:stop - shift + half]


def _apply_fit(data, atoms, params, sign):
    c0, c1, a0, a1, p = params[:5]
    _apply_packet(data, atoms, 0, c0, sign * a0, p)
    _apply_packet(data, atoms, 1, c1, sign * a1, p)
    if len(params) == 8:
        center, gain, orientation = params[5:]
        _apply_packet(data, atoms, 0, center, sign * gain, orientation)


def _refine(data, atoms, weights, params):
    # Compress the weighted least-squares problem to the span of the
    # neighboring integer shifts, without approximating the fractional model.
    center_indices = [0, 1] + ([5] if len(params) == 8 else [])
    gain_indices = [2, 3] + ([6] if len(params) == 8 else [])
    angle_indices = [4, 4] + ([7] if len(params) == 8 else [])
    vibrations = [0, 1] + ([0] if len(params) == 8 else [])
    lower = np.array([0., 0., .40, .27, -1.08, 0., .21, -1.12])[:len(params)]
    upper = np.array([0., 0., 1.80, 1.26, 1.08, 0., .94, 1.12])[:len(params)]
    lower[center_indices] = params[center_indices] - 2.1
    upper[center_indices] = params[center_indices] + 2.1
    bases = np.floor(lower[center_indices]).astype(int)
    stops = np.floor(upper[center_indices]).astype(int) + 2
    half = atoms.shape[-2] // 2
    start = max(0, bases.min() - half)
    stop = min(len(data), stops.max() + half)
    centers = np.concatenate([np.arange(lo, hi) for lo, hi in zip(bases, stops)])
    kinds = np.repeat(vibrations, stops - bases)
    bank = _atom_bank(atoms, start, stop, centers, kinds)
    weighted = (bank * weights[start:stop, :, None]).reshape(-1, bank.shape[-1])
    target = (data[start:stop] * weights[start:stop]).ravel()
    gram = weighted.T @ weighted
    root = np.linalg.cholesky(gram + np.eye(len(gram)) * 1e-8)
    projected = np.linalg.solve(root, weighted.T @ target)
    root = root.T.copy()
    offsets = 2 * np.r_[0, np.cumsum(stops - bases)[:-1]]

    def evaluate(values, jacobian=False):
        result = np.zeros((len(root), len(values))) if jacobian else -projected.copy()
        for c, a, p, base, offset in zip(
            center_indices, gain_indices, angle_indices, bases, offsets
        ):
            center = int(np.floor(values[c]))
            fraction = values[c] - center
            i = offset + 2 * (center - base)
            first, angle, next_first, next_angle = root[:, i:i + 4].T
            angular = angle + fraction * (next_angle - angle)
            wave = first + fraction * (next_first - first) + values[p] * angular
            if jacobian:
                result[:, c] = values[a] * (
                    next_first - first + values[p] * (next_angle - angle)
                )
                result[:, a] = wave
                result[:, p] += values[a] * angular
            else:
                result += values[a] * wave
        return result

    result = least_squares(evaluate, np.clip(params, lower, upper), bounds=(lower, upper),
                           jac=lambda values: evaluate(values, True), max_nfev=22,
                           ftol=2e-8, xtol=1e-9, gtol=2e-6)
    precision = result.jac.T @ result.jac
    covariance = np.linalg.inv(precision + np.eye(len(params)) * 1e-7)
    return result.x, covariance[:5, :5]


def _recover_beats(data, atoms, weights, count):
    correlation = _correlate(data, atoms)
    centers, gaps = _initial_path(correlation, atoms, count)
    primary = [_primary(correlation, atoms, center) for center in centers]
    residual = data.copy()
    for center, (gain, angle) in zip(centers, primary):
        _apply_packet(residual, atoms, 0, center, -gain, angle)
    fits = []
    for center, gap, (gain, angle) in zip(centers, gaps, primary):
        second, second_gain, echo = _echo_search(residual, atoms, center, gain, angle, gap)
        params = np.array([center, second, gain, second_gain, angle] +
                          (list(echo) if echo is not None else []))
        fits.append(params)
        _apply_packet(residual, atoms, 1, second, -second_gain, angle)
        if echo is not None:
            _apply_packet(residual, atoms, 0, echo[0], -echo[1], echo[2])
    covariances = []
    for i, params in enumerate(fits):
        _apply_fit(residual, atoms, params, 1.)
        fits[i], covariance = _refine(residual, atoms, weights, params)
        _apply_fit(residual, atoms, fits[i], -1.)
        covariances.append(covariance)
    return _coordinates(fits, covariances, len(data))


def _coordinates(fits, covariances, n):
    c0, c1, a0, a1, p = np.array([params[:5] for params in fits]).T
    s = np.clip((a0 - a1 / .7) / (.36 * (a0 + a1 / .7)), -1., 1.)
    d = np.clip((c1 - c0 - 56. + 5. * s) / 12., -1., 1.)
    r = np.clip(c0 - 15. + 5. * s - 2. * d, 0., n - 1.)
    return np.column_stack((r, s, d))
PY
# item 11
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read().replace('data[None, None, :, :], atoms[:, :, ::-1, :], mode="same", axes=2\n    ).sum(axis=-1)','data[None, None, :, :], atoms[:, :, ::-1, :], axes=2\n    )[:, :, atoms.shape[2] // 2:atoms.shape[2] // 2 + len(data)].sum(axis=-1)')
a=s.index('def _packet_moments'); b=s.index('def _primary',a)
s=s[:a]+s[b:]
s=s.replace('return center + gap, None','return center + gap, .7 * amplitude, None').replace('    template = atoms[1, 0] + orientation * atoms[1, 1]\n','')
open(p,'w').write(s)
PY
# item 19
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read().replace('from scipy.optimize import least_squares, lsq_linear','from scipy.linalg import block_diag, cho_factor, cho_solve\nfrom scipy.optimize import least_squares\nfrom scipy.special import ndtr')
s=s[:s.index('def _coordinates')]
open(p,'w').write(s)
PY
cat >> nets/ODE_solver.py <<'PY'
def _temporal_prior(values, variances, midpoint, angular=False):
    size = len(values)
    grid = np.arange(size, dtype=float)
    lag = np.abs(grid[:, None] - grid)
    independent = np.eye(size)
    common = np.ones((size, size))
    scale = max(np.var(values) - np.mean(variances), .002)
    prior_mean = np.full(size, midpoint)
    # Mix smooth, oscillatory, and independent variation. The independent
    # component lets successive controls depart from their common trend.
    models = [independent]
    for length in (1.8, 3.5, 6., 10., 18., 30.):
        distance = lag / length
        models.append((1. + distance) * np.exp(-distance))
    for frequency in np.arange(.045, .756, .025):
        models.append(np.cos(frequency * lag))
    if angular:
        walk = np.minimum(grid[:, None], grid)
        models.extend([walk / max(grid.mean(), 1.), np.exp(-lag / 7.),
                       np.exp(-lag / 20.)])
    mean_variance = .4 if angular or midpoint == 0 else .025
    offsets = np.array([0.001, .01, .045, .15, .36, .65, 1.])
    if angular:
        offsets = offsets[:5]
    covariance = np.asarray(models)
    covariance = ((1. - offsets[None, :, None, None]) * covariance[:, None]
                  + offsets[None, :, None, None] * independent)
    covariance = covariance.reshape(-1, size, size)
    covariance = np.concatenate((covariance[:1], covariance[len(offsets):]), axis=0)
    covariance = (scale * np.array([.6, 1., 1.85])[:, None, None, None]
                  * covariance[None]).reshape(-1, size, size)
    covariance += mean_variance * common
    total = covariance + np.diag(np.maximum(variances, 1e-8))
    roots = np.linalg.cholesky(total)
    standardized = np.linalg.solve(roots, np.broadcast_to(values - midpoint,
                                   (len(roots), size))[..., None])[..., 0]
    log_weight = (-np.log(np.diagonal(roots, axis1=1, axis2=2)).sum(axis=1)
                  - .5 * np.sum(standardized**2, axis=1))
    # Give the independent model meaningful prior weight alongside the
    # collection of correlated models.
    log_weight[::len(log_weight) // 3] += np.log(14. if not angular else 1.)
    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    return prior_mean, np.einsum("k,kij->ij", weight, covariance)


def _bound_posterior(values, covariance, lows, highs):
    # A marginal truncation updates correlated quantities too, e.g. gain
    # limits can inform the contraction control through their shared fit.
    for i in range(len(values)):
        std = np.sqrt(max(covariance[i, i], 1e-12))
        a = (lows[i] - values[i]) / std
        b = (highs[i] - values[i]) / std
        if a < -3.5 and b > 3.5:
            continue
        mass = ndtr(b) - ndtr(a)
        if mass < 1e-10:
            shift = (np.clip(values[i], lows[i], highs[i]) - values[i]) / std
        else:
            shift = (np.exp(-.5 * a*a) - np.exp(-.5 * b*b)) / (np.sqrt(2. * np.pi) * mass)
        values = values + (shift / std) * covariance[:, i]
    return np.clip(values, lows, highs)


def _coordinates(fits, covariances, n):
    c0, c1, a0, a1, p = np.array([params[:5] for params in fits]).T
    scale = a0 + a1 / .7
    s = (a0 - a1 / .7) / (.36 * scale)
    d = (c1 - c0 - 56. + 5. * s) / 12.
    g = scale / 2.
    count = len(c0)
    # Propagate each local fit's full covariance into actuator coordinates.
    jac = np.zeros((count, 5, 5))
    jac[:, 0, 0] = 1.
    jac[:, 1, 2] = 2. * a1 / (.7 * .36 * scale**2)
    jac[:, 1, 3] = -2. * a0 / (.7 * .36 * scale**2)
    jac[:, 2] = (5. / 12.) * jac[:, 1]
    jac[:, 2, :2] = [-1. / 12., 1. / 12.]
    jac[:, 3, 2:4] = [.5, .5 / .7]
    jac[:, 4, 4] = 1.
    covariance = jac @ np.asarray(covariances) @ jac.transpose(0, 2, 1)
    local = covariance[:, 1:, 1:] + 1e-9 * np.eye(4)
    observed = np.column_stack((s, d, g, p))
    prior_mean = np.zeros_like(observed)
    prior = np.zeros((4 * count, 4 * count))
    for column in range(4):
        midpoint = 1. if column == 2 else 0.
        mean, block = _temporal_prior(observed[:, column], local[:, column, column],
                                      midpoint, angular=column == 3)
        prior_mean[:, column] = mean
        prior[column::4, column::4] = block
    total = cho_factor(prior + block_diag(*local))
    estimates = prior_mean.ravel() + prior @ cho_solve(
        total, (observed - prior_mean).ravel()
    )
    posterior = prior - prior @ cho_solve(total, prior)
    estimates = _bound_posterior(
        estimates, posterior, np.tile([-1., -1., .75, -1.], count),
        np.tile([1., 1., 1.25, 1.], count)
    ).reshape(count, 4)
    update = np.linalg.solve(local, (estimates - observed)[..., None])[..., 0]
    c0 += np.sum(covariance[:, 0, 1:] * update, axis=1)
    s, d = estimates[:, :2].T
    r = np.clip(c0 - 15. + 5. * s - 2. * d, 0., n - 1.)
    return np.column_stack((r, s, d))
PY
# item 28
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read().replace('from scipy.signal import fftconvolve','from scipy.signal import fftconvolve, find_peaks')
a=s.index('def _initial_path(')
b=s.index('    # State is',a)
s=s[:a]+'''def _initial_path(score, count):
    n = len(score)
'''+s[b:]
s=s.replace('return np.linspace(120., n - 125., count).astype(int), np.full(count, 56)',
            'return np.linspace(120., n - 125., count).astype(int)')
s=s.replace('return centers, gap[centers]','return centers')
a=s.index('def _echo_search('); b=s.index('    aa = ',a)
s=s[:a]+'''def _packet_gram(atoms):
    flat = atoms.reshape(4, *atoms.shape[2:])
    return fftconvolve(flat[:, None], flat[None, :, ::-1],
                       axes=2).sum(axis=-1)


def _echo_search(correlation, gram, center, amplitude, orientation, remove_primary):
    # Score the second vibration and possible return over their full relative
    # center ranges. Half-sample trials reuse integer correlation products.
    origin = int(np.floor(center))
    second = origin + np.arange(38., 75., 0.5)
    echo = origin + np.arange(42., 70., 0.5)
    second_integer = np.arange(origin + 38, origin + 76)
    echo_integer = np.repeat(np.arange(origin + 42, origin + 71), 2)
    centers = np.r_[second_integer, echo_integer]
    kind = np.r_[np.full(len(second_integer), 2), np.tile([0, 1], len(echo_integer) // 2)]
    extra = np.zeros(len(kind))
    extra[:len(second_integer)] = orientation
    half = gram.shape[-1] // 2
    lag = np.clip(centers[None, :] - centers[:, None], -half, half)
    gram_table = gram
    gram = (gram_table[kind[:, None], kind, lag + half]
            + extra[:, None] * gram_table[(kind + 1)[:, None] % 4, kind, lag + half]
            + extra * gram_table[kind[:, None], (kind + 1) % 4, lag + half]
            + extra[:, None] * extra
            * gram_table[(kind + 1)[:, None] % 4, (kind + 1) % 4, lag + half])
    corr = correlation.reshape(4, -1)
    slots = np.clip(centers, 0, corr.shape[-1] - 1)
    dots = corr[kind, slots] + extra * corr[(kind + 1) % 4, slots]
    dots[(centers < 0) | (centers >= corr.shape[-1])] = 0.
    if remove_primary:
        for shift, weight in ((origin, 1. - center % 1), (origin + 1, center % 1)):
            delay = np.clip(centers - shift, -half, half) + half
            dots -= amplitude * weight * (
                gram_table[0, kind, delay] + orientation * gram_table[1, kind, delay]
                + extra * (gram_table[0, (kind + 1) % 4, delay]
                           + orientation * gram_table[1, (kind + 1) % 4, delay])
            )
    a = np.arange(len(second)) // 2
    a = np.stack((a, a + 1), axis=-1)
    e = np.arange(len(echo)) // 2
    e = len(second_integer) + 2 * np.stack((e, e + 1), axis=-1)
    wa = np.column_stack((1. - second % 1, second % 1))
    we = np.column_stack((1. - echo % 1, echo % 1))
'''+s[b:]
s=s.replace('    best_score = direct_score[best] + 27.','    best_score = direct_score[best]').replace('score = np.where(valid, score, -np.inf)','score = np.where(valid, score - 27., -np.inf)')
s=s.replace('    return answer\n','    return best_score, answer\n')
a=s.index('def _recover_beats('); b=s.index('    covariances = []',a)
s=s[:a]+'''def _recover_beats(data, atoms, weights, count):
    correlation = _correlate(data, atoms)
    gram = _packet_gram(atoms)
    primary_score = np.full(len(data), -np.inf)
    for p in np.linspace(-1., 1., 9):
        vector = np.array([1., p])
        norm = vector @ gram[:2, :2, gram.shape[-1] // 2] @ vector
        dots = correlation[0, 0] + p * correlation[0, 1]
        gain = np.clip(dots / max(norm, 1e-9), .45, 1.74)
        primary_score = np.maximum(primary_score, gain * (2. * dots - gain * norm))
    threshold = max(12., .045 * np.median(np.partition(primary_score, -count)[-count:]))
    candidates = find_peaks(primary_score, distance=4, height=threshold)[0]
    scores = np.full(len(data), -np.inf)
    fits_by_center = {}
    for center in candidates:
        gain, angle = _primary(correlation, atoms, center)
        score, (second, second_gain, echo) = _echo_search(
            correlation, gram, center, gain, angle, remove_primary=True
        )
        scores[center] = primary_score[center] + score
        fits_by_center[center] = np.array([center, second, gain, second_gain, angle] +
                                          (list(echo) if echo is not None else []))
    centers = _initial_path(scores, count)
    residual = data.copy()
    fits = []
    for center in centers:
        if center in fits_by_center:
            params = fits_by_center[center]
        else:
            gain, angle = _primary(correlation, atoms, center)
            params = np.array([center, center + 56., gain, .7 * gain, angle])
        fits.append(params)
        _apply_fit(residual, atoms, params, -1.)
'''+s[b:]
open(p,'w').write(s)
PY
# item 32
python3 - <<'PY'
p='nets/decoder.py'
s=open(p).read().replace('        data = transform @ (data - gaussian_filter1d(data, 11., axis=-1, mode="nearest"))',
'''        data -= gaussian_filter1d(data, 11., axis=-1, mode="nearest")''')
s=s.replace('        atoms = (transform @ atoms).transpose(0, 1, 3, 2).copy()\n        return data.T.copy(), atoms, weights.T.copy(), count',
'''        atoms = atoms.transpose(0, 1, 3, 2).copy()
        return (data.T.copy(), atoms, weights.T.copy(), count,
                transform, modes, power)''')
open(p,'w').write(s)
p='nets/ODE_solver.py'
s=open(p).read().replace('from scipy.ndimage import maximum_filter1d','from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d')
s=s.replace('def _refine(data, atoms, weights, params):','def _refine(data, atoms, weights, params, motion=None):')
a=s.index('    weighted = (bank'); b=s.index('    root = np.linalg.cholesky(gram',a)
s=s[:a]+'''    weighted = bank * weights[start:stop, :, None]
    target = data[start:stop] * weights[start:stop]
    flat = weighted.reshape(-1, bank.shape[-1])
    gram = flat.T @ flat
    dot = flat.T @ target.ravel()
    if motion is not None:
        # Marginalize the low-rank motion independently at each time.
        # Channel weights enter both the observation and the motion fit.
        components, inverse = motion
        columns = components[start:stop].transpose(0, 2, 1)
        basis = np.linalg.solve(inverse[start:stop], columns @ weighted)
        background = np.linalg.solve(inverse[start:stop],
                                     columns @ target[:, :, None])
        basis = basis.reshape(-1, bank.shape[-1])
        gram -= basis.T @ basis
        dot -= basis.T @ background.ravel()
'''+s[b:]
s=s.replace('np.linalg.solve(root, weighted.T @ target)','np.linalg.solve(root, dot)')
s=s.replace('def _recover_beats(data, atoms, weights, count):\n    correlation',
'''def _recover_beats(raw, raw_atoms, weights, count, transform, modes, power):
    data = raw @ transform
    atoms = raw_atoms @ transform
    correlation''')
s=s.replace('    return _coordinates(fits, covariances, len(data))',
'''    residual = raw.copy()
    for params in fits:
        _apply_fit(residual, raw_atoms, params, -1.)
    cleaned = residual @ transform
    local_power = uniform_filter1d(cleaned**2, 29, axis=0)
    variance = gaussian_filter1d(np.maximum(local_power - 1.60, 0.), 2., axis=0)
    baseline = np.clip(np.median(cleaned**2, axis=0) / .45494, .80, 1.24)
    weights = 1. / np.sqrt(baseline + np.maximum(variance, weights**-2 - 1.))
    components = weights[:, :, None] * modes
    inverse = np.linalg.cholesky(
        components.transpose(0, 2, 1) @ components
        + np.diag(1. / np.maximum(1.9 * power, 1e-9))
    )
    for i, params in enumerate(fits):
        _apply_fit(residual, raw_atoms, params, 1.)
        fits[i], covariances[i] = _refine(residual, raw_atoms, weights, params,
                                         (components, inverse))
        _apply_fit(residual, raw_atoms, fits[i], -1.)
    return _coordinates(fits, covariances, len(data))''')
open(p,'w').write(s)
PY
# item 34
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read()
s=s.replace('    models = [independent]\n','    models = [independent]\n    oscillatory = []\n')
s=s.replace('        models.append((1. + distance) * np.exp(-distance))','''        models.append((1. + distance) * np.exp(-distance))
        if angular or length >= 3.5:
            models.append(np.exp(-.5 * distance**2))''')
s=s.replace('        models.append(np.cos(frequency * lag))','''        oscillatory.append(np.cos(frequency * lag))
    models.extend(oscillatory)
    if not angular and midpoint == 0. and size >= 12:
        # Look for repeating beat-to-beat modulation after removing the
        # slow trend, and test it alongside independent variation.
        remainder = values - gaussian_filter1d(values, 2., mode="nearest")
        omega = np.linspace(.78, np.pi, 100)
        phase = omega[:, None] * grid
        residual_power = (np.cos(phase) @ remainder)**2 + (np.sin(phase) @ remainder)**2
        best = find_peaks(residual_power, distance=8)[0]
        best = np.r_[best, len(omega) - 1]
        selected = best[np.argsort(residual_power[best])[-2:]]
        slow = models[1:5] + oscillatory[::3]
        for index in selected:
            if residual_power[index] < 2.8 * np.sum(remainder**2):
                continue
            fast = np.cos(omega[index] * lag)
            for fraction in (.08, .25, .50):
                models.extend((1. - fraction) * smooth + fraction * fast for smooth in slow)
''')
s=s.replace('        offsets = offsets[:5]','        offsets = offsets[:5]')
a=s.index('def _bound_posterior'); b=s.index('def _coordinates',a)
s=s[:a]+'''def _truncate(values, covariance, axis, lo, hi, other=None):
    if other is None:
        direction = covariance[:, axis]
        mean = values[axis]
        variance = direction[axis]
    else:
        direction = covariance[:, axis] - covariance[:, other]
        mean = values[axis] - values[other]
        variance = direction[axis] - direction[other]
    std = np.sqrt(max(variance, 1e-12))
    a, b = (lo - mean) / std, (hi - mean) / std
    if a < -3.5 and b > 3.5:
        return
    mass = ndtr(b) - ndtr(a)
    if mass < 1e-10:
        shift = (np.clip(mean, lo, hi) - mean) / std
        reduction = .99
    else:
        density = np.exp(-.5 * np.array([a, b])**2) / (np.sqrt(2. * np.pi) * mass)
        shift = density[0] - density[1]
        reduction = np.clip(shift**2 - a * density[0] + b * density[1], 0., .99)
    direction = direction / std
    values += shift * direction
    covariance -= reduction * np.outer(direction, direction)


def _bound_posterior(values, covariance, lows, highs):
    # Conditioning incorporates the calibration limits and propagates their
    # effect to the gain ratio and other correlated fit parameters.
    for i in range(len(values)):
        _truncate(values, covariance, i, lows[i], highs[i])
    for i in range(7, len(values), 4):
        _truncate(values, covariance, i, -.27, .27, other=i - 4)
    return np.clip(values, lows, highs)


'''+s[b:]
open(p,'w').write(s)
PY
# item 38
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read().replace('gaussian_filter1d, maximum_filter1d, uniform_filter1d','gaussian_filter1d, uniform_filter1d')
a=s.index('def _initial_path');b=s.index('def _atom_bank',a)
s=s[:a]+'''def _initial_path(candidates, scores, fits, count, n):
    if len(candidates) < count:
        return np.linspace(120., n - 125., count).astype(int)
    params = np.array([fit[:5] for fit in fits])
    c0, c1, a0, a1, p = params.T
    s = np.clip((a0 - a1 / .7) / (.36 * (a0 + a1 / .7)), -1., 1.)
    d = np.clip((c1 - c0 - 56. + 5. * s) / 12., -1., 1.)
    r = c0 - 15. + 5. * s - 2. * d
    spacing = candidates[None, :] - candidates[:, None]
    interval = r[None, :] - r[:, None]
    rotation = np.abs(p[None, :] - p[:, None])
    interval_error = interval - np.clip(interval, 105., 235.)
    cost = (.55 * interval_error**2
            + 225. * np.maximum(rotation - .29, 0.)**2)
    cost[(spacing < 91) | (spacing > 249)] = np.inf
    first = (candidates >= 97) & (candidates <= 158)
    last = (candidates >= n - 153) & (candidates <= n - 103)
    path = np.where(first, scores - .6 * (r - np.clip(r, 90., 135.))**2, -np.inf)
    previous = np.empty((count, len(candidates)), dtype=int)
    columns = np.arange(len(candidates))
    for beat in range(1, count):
        choices = path[:, None] - cost
        previous[beat] = choices.argmax(axis=0)
        path = choices[previous[beat], columns] + scores
    path = np.where(last,
                    path - .6 * (r - np.clip(r, n - 160., n - 125.))**2, -np.inf)
    if not np.isfinite(path).any():
        return np.linspace(120., n - 125., count).astype(int)
    centers = np.empty(count, dtype=int)
    index = path.argmax()
    for beat in range(count - 1, -1, -1):
        centers[beat] = candidates[index]
        if beat:
            index = previous[beat, index]
    return centers


'''+s[b:]
a=s.index('def _primary(');b=s.index('def _packet_gram',a)
s=s[:a]+'''def _primary(correlation, gram, center):
    midpoint = gram.shape[-1] // 2
    zero = gram[:2, :2, midpoint]
    adjacent = gram[:2, :2, midpoint + 1]
    half = (.5 * zero + .25 * (adjacent + adjacent.T))
    best = (-np.inf, float(center), .75, 0.)
    for offset in (-.5, 0., .5):
        time = center + offset
        left = int(np.floor(time))
        if not 0 <= left < correlation.shape[-1] - 1:
            continue
        fraction = time - left
        dot = (1. - fraction) * correlation[0, :, left] + fraction * correlation[0, :, left + 1]
        norm = zero if offset == 0. else half
        amplitude, angular = np.linalg.solve(norm + np.eye(2) * 1e-9, dot)
        angle = np.clip(angular / max(amplitude, .1), -1., 1.)
        coefficient = np.array([1., angle])
        power = coefficient @ norm @ coefficient
        projection = dot @ coefficient
        amplitude = np.clip(projection / max(power, 1e-9), .46, 1.73)
        score = amplitude * (2. * projection - amplitude * power)
        if score > best[0]:
            best = (score, time, amplitude, angle)
    return best


'''+s[b:]
s=s.replace('    scores = np.full(len(data), -np.inf)\n    fits_by_center = {}','    scores = []\n    fits_by_center = {}')
s=s.replace('        gain, angle = _primary(correlation, atoms, center)\n        score, (second, second_gain, echo) = _echo_search(\n            correlation, gram, center, gain, angle, remove_primary=True\n        )\n        scores[center] = primary_score[center] + score\n        fits_by_center[center] = np.array([center, second, gain, second_gain, angle] +',
'''        primary_evidence, time, gain, angle = _primary(correlation, gram, center)
        score, (second, second_gain, echo) = _echo_search(
            correlation, gram, time, gain, angle, remove_primary=True
        )
        scores.append(primary_evidence + score)
        fits_by_center[center] = np.array([time, second, gain, second_gain, angle] +''')
s=s.replace('    centers = _initial_path(scores, count)',
'''    centers = _initial_path(candidates, np.asarray(scores), list(fits_by_center.values()),
                            count, len(data))''')
s=s.replace('            gain, angle = _primary(correlation, atoms, center)\n            params = np.array([center, center + 56., gain, .7 * gain, angle])',
'''            _, time, gain, angle = _primary(correlation, gram, center)
            params = np.array([time, time + 56., gain, .7 * gain, angle])''')
open(p,'w').write(s)
PY
# item 51
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read().replace('    lower[center_indices] = params[center_indices] - 2.1\n    upper[center_indices] = params[center_indices] + 2.1','''    radius = 1.4 if motion is not None else 2.1
    lower[center_indices] = params[center_indices] - radius
    upper[center_indices] = params[center_indices] + radius''')
s=s.replace('    return result.x, covariance[:5, :5]', '''    values = result.x
    if motion is not None and len(params) == 8:
        _truncate(values, covariance, 5, 43., 68., other=0)
        _truncate(values, covariance, 6, .32, .82)
        _truncate(values, covariance, 7, -1., 1.)
    return values, covariance[:5, :5]''')
s=s.replace('    scale = max(np.var(values) - np.mean(variances), .002)','    scale = max(np.var(values) - np.mean(variances), .00015)')
open(p,'w').write(s)
PY
# item 53
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read()
s=s.replace('    covariance = covariance.reshape(-1, size, size)\n    covariance = np.concatenate((covariance[:1], covariance[len(offsets):]), axis=0)\n    covariance = (scale * np.array([.6, 1., 1.85])[:, None, None, None]\n                  * covariance[None]).reshape(-1, size, size)',
'''    covariance = covariance.reshape(-1, size, size)
    covariance = np.concatenate((covariance[:1], covariance[len(offsets):]), axis=0)
    multipliers = scale * np.array([.6, 1., 1.85])
    innovations = np.r_[1., np.tile(offsets, len(models) - 1)]
    innovations = (multipliers[:, None] * innovations).ravel()
    covariance = (multipliers[:, None, None, None] * covariance[None]).reshape(-1, size, size)''')
s=s.replace('    return prior_mean, np.einsum("k,kij->ij", weight, covariance)',
'''    return prior_mean, np.einsum("k,kij->ij", weight, covariance), weight @ innovations''')
a=s.index('def _coordinates')
s=s[:a]+'''def _bounded_innovations(estimates, prior, total, deviation, innovation, observed):
    # Some trajectories have a bounded beatwise modulation around a trend.
    # Compare that model with Gaussian modulation using each beat's
    # predictive distribution conditional on the rest of the record.
    for column in (0, 1):
        variance = innovation[column]
        if not .0007 < variance < .70 * np.var(observed[:, column]):
            continue
        index = np.arange(column, len(estimates), 4)
        basis = np.eye(len(estimates))[:, index]
        inverse = cho_solve(total, basis)
        precision = inverse[index, np.arange(len(index))]
        remainder = variance * deviation[index]
        cavity_mean = remainder / (variance * precision)
        cavity_var = np.maximum(1. / precision - variance, 1e-10)
        std = np.sqrt(cavity_var)
        gaussian = -.5 * (np.log(2. * np.pi / precision) + cavity_mean**2 * precision)
        mixtures = []
        weights = []
        for width in np.sqrt(variance) * np.array([1.70, 1.90, 2.15]):
            lower, upper = (-width - cavity_mean) / std, (width - cavity_mean) / std
            mass = np.where(lower > 0., ndtr(-lower) - ndtr(-upper),
                            ndtr(upper) - ndtr(lower))
            mass = np.maximum(mass, 1e-30)
            uniform = np.log(mass / (2. * width))
            # Retain a Gaussian component for occasional larger steps.
            evidence = np.logaddexp(np.log(.18), np.log(.82) + uniform - gaussian)
            probability = np.exp(np.log(.82) + uniform - gaussian - evidence)
            shift = ((np.exp(-.5 * lower**2) - np.exp(-.5 * upper**2))
                     / (np.sqrt(2. * np.pi) * mass))
            uniform_mean = np.clip(cavity_mean + std * shift, -width, width)
            mixtures.append(probability * (uniform_mean - remainder))
            weights.append(np.sum(evidence) - 2.4)
        weights = np.exp(np.r_[0., weights] - max(0., *weights))
        change = (weights[1:] @ np.asarray(mixtures)) / weights.sum()
        cross = variance * (basis - prior @ inverse)
        estimates += cross @ (change / (variance * (1. - variance * precision)))


'''+s[a:]
s=s.replace('    prior = np.zeros((4 * count, 4 * count))','    prior = np.zeros((4 * count, 4 * count))\n    innovations = np.zeros(4)')
s=s.replace('        mean, block = _temporal_prior','        mean, block, innovations[column] = _temporal_prior')
s=s.replace('    estimates = prior_mean.ravel() + prior @ cho_solve(\n        total, (observed - prior_mean).ravel()\n    )','''    deviation = cho_solve(total, (observed - prior_mean).ravel())
    estimates = prior_mean.ravel() + prior @ deviation
    _bounded_innovations(estimates, prior, total, deviation, innovations, observed)''')
open(p,'w').write(s)
PY
# item 61
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read()
s=s.replace('def _temporal_prior(values, variances, midpoint, angular=False):','''def _temporal_prior(values, variances, midpoint, angular=False, minimum_scale=.00015):''')
s=s.replace('    scale = max(np.var(values) - np.mean(variances), .00015)',
'''    noise_covariance = np.diag(variances) if variances.ndim == 1 else variances
    scale = max(np.var(values) - np.mean(np.diag(noise_covariance)), minimum_scale)''')
s=s.replace('    for frequency in np.arange(.045, .756, .025):','    for frequency in np.arange(.045, .756, .015 if angular else .025):')
s=s.replace('    total = covariance + np.diag(np.maximum(variances, 1e-8))','    total = covariance + noise_covariance + 1e-8 * independent')
a=s.index('def _coordinates')
s=s[:a]+'''def _interval_update(r, estimates, covariance, local, posterior):
    if len(r) < 4:
        return r, estimates
    # The controller can produce a regular cadence or a variable one.
    # Only a cadence supported by this recording informs the packet fit.
    control_to_center = np.linalg.solve(local, covariance[:, 1:, :1])[..., 0]
    conditional_var = covariance[:, 0, 0] - np.sum(
        covariance[:, 0, 1:] * control_to_center, axis=1
    )
    transfer = np.zeros((len(r), 4 * len(r)))
    for i, row in enumerate(control_to_center + [5., -2., 0., 0.]):
        transfer[i, i * 4:(i + 1) * 4] = row
    trait_to_r = posterior @ transfer.T
    r_covariance = np.diag(np.maximum(conditional_var, 1e-9)) + transfer @ trait_to_r
    r_to_interval = np.diff(r_covariance, axis=1)
    interval_covariance = np.diff(r_to_interval, axis=0)
    normalized = (np.diff(r) - 170.) / 50.
    mean, prior, _ = _temporal_prior(normalized, interval_covariance / 2500.,
                                     0., minimum_scale=1e-7)
    update = np.linalg.solve(prior + interval_covariance / 2500.,
                             mean - normalized) / 50.
    r = r + r_to_interval @ update
    estimates = estimates + (np.diff(trait_to_r, axis=1) @ update).reshape(-1, 4)
    return r, estimates


'''+s[a:]
s=s.replace('    s, d = estimates[:, :2].T\n    r = np.clip(c0 - 15. + 5. * s - 2. * d, 0., n - 1.)\n    return np.column_stack((r, s, d))',
'''    s, d = estimates[:, :2].T
    r = c0 - 15. + 5. * s - 2. * d
    r, estimates = _interval_update(r, estimates, covariance, local, posterior)
    return np.column_stack((np.clip(r, 0., n - 1.),
                            np.clip(estimates[:, :2], -1., 1.)))''')
open(p,'w').write(s)
PY
# item 65
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read()
a=s.index('def _bounded_innovations');b=s.index('def _interval_update',a)
s=s[:a]+s[b:]
s=s.replace('    innovations = np.r_[1., np.tile(offsets, len(models) - 1)]\n    innovations = (multipliers[:, None] * innovations).ravel()\n','')
s=s.replace('return prior_mean, np.einsum("k,kij->ij", weight, covariance), weight @ innovations','return prior_mean, np.einsum("k,kij->ij", weight, covariance)')
s=s.replace('    mean, prior, _ = _temporal_prior(normalized, interval_covariance / 2500.,\n                                     0., minimum_scale=1e-7)',
'''    mean, prior = _temporal_prior(normalized, interval_covariance / 2500.,
                                  0., minimum_scale=1e-7)''')
s=s.replace('    innovations = np.zeros(4)\n','')
s=s.replace('        mean, block, innovations[column] = _temporal_prior(observed[:, column], local[:, column, column],\n                                      midpoint, angular=column == 3)',
'''        mean, block = _temporal_prior(observed[:, column], local[:, column, column],
                                      midpoint, angular=column == 3)''')
s=s.replace('    _bounded_innovations(estimates, prior, total, deviation, innovations, observed)\n','')
s=s.replace('def _echo_search(correlation, gram, center, amplitude, orientation, remove_primary):',
            'def _echo_search(correlation, gram, center, amplitude, orientation):')
a=s.index('    if remove_primary:');b=s.index('    a = np.arange(len(second))',a)
s=s[:a]+''.join(line[4:] for line in s[a:b].splitlines(keepends=True)[1:])+s[b:]
s=s.replace('correlation, gram, time, gain, angle, remove_primary=True','correlation, gram, time, gain, angle')
s=s.replace('    duration_low =','    contraction_low =').replace('    duration_high =','    contraction_high =')
s=s.replace('0.36 * duration_low','0.36 * contraction_low').replace('0.36 * duration_high','0.36 * contraction_high')
s=s.replace('        components, inverse = motion','        components, motion_root = motion')
s=s.replace('np.linalg.solve(inverse[start:stop]', 'np.linalg.solve(motion_root[start:stop]')
s=s.replace('    inverse = np.linalg.cholesky(\n        components', '    motion_root = np.linalg.cholesky(\n        components')
s=s.replace('(components, inverse))','(components, motion_root))')
s=s.replace('    covariances = []\n    for i, params in enumerate(fits):','    for i, params in enumerate(fits):',1)
s=s.replace('        fits[i], covariance = _refine(residual, atoms, weights, params)\n        _apply_fit(residual, atoms, fits[i], -1.)\n        covariances.append(covariance)',
'''        fits[i], _ = _refine(residual, atoms, weights, params)
        _apply_fit(residual, atoms, fits[i], -1.)''')
s=s.replace('    for i, params in enumerate(fits):\n        _apply_fit(residual, raw_atoms, params, 1.)\n        fits[i], covariances[i] = _refine(residual, raw_atoms, weights, params,\n                                         (components, motion_root))\n        _apply_fit(residual, raw_atoms, fits[i], -1.)',
'''    covariances = []
    for i, params in enumerate(fits):
        _apply_fit(residual, raw_atoms, params, 1.)
        fits[i], covariance = _refine(residual, raw_atoms, weights, params,
                                      (components, motion_root))
        _apply_fit(residual, raw_atoms, fits[i], -1.)
        covariances.append(covariance)''')
open(p,'w').write(s)
PY
# item 67
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read()
s=s.replace('    return prior_mean, np.einsum("k,kij->ij", weight, covariance)', '''    average = np.einsum("k,kij->ij", weight, covariance)
    if angular:
        # Average the orientation models' posterior shrinkage. Averaging
        # covariances alone can retain modes absent from most plausible fits.
        indices = np.argsort(weight)[-24:]
        inverse = np.linalg.solve(total[indices],
                                  np.broadcast_to(independent, (len(indices), size, size)))
        marginal_precision = np.einsum("k,kij->ij", weight[indices], inverse)
        marginal_precision /= weight[indices].sum()
        equivalent = np.linalg.inv(marginal_precision) - noise_covariance
        average = .7 * equivalent + .3 * average
    return prior_mean, average''')
open(p,'w').write(s)
PY
# item 77
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read()
s=s.replace('    weights = 1. / np.sqrt(baseline + np.maximum(variance, weights**-2 - 1.))\n    components',
'''    weights = 1. / np.sqrt(baseline + np.maximum(variance, weights**-2 - 1.))
    standardized = np.abs(cleaned) * weights
    weights *= np.sqrt(3.8 / np.maximum(standardized, 3.8))
    components''')
open(p,'w').write(s)
PY
# item 85
python3 - <<'PY'
p='nets/ODE_solver.py'
s=open(p).read().replace('    models.extend(oscillatory)\n    if not angular','    models.extend(oscillatory)\n    harmonic_start = len(models)\n    if not angular')
s=s.replace('residual_power[index] < 2.8 * np.sum(remainder**2)','residual_power[index] < 3.7 * np.sum(remainder**2)')
s=s.replace('\n    if angular:\n        walk =','\n    harmonic_stop = len(models)\n    if angular:\n        walk =')
s=s.replace('    log_weight[::len(log_weight) // 3] += np.log(14. if not angular else 1.)\n    weight',
'''    model_weights = log_weight.reshape(len(multipliers), -1)
    if not angular:
        model_weights[:, 0] += np.log(14.)
    # Account for choosing the faster frequencies from the observed data.
    start = 1 + (harmonic_start - 1) * len(offsets)
    stop = 1 + (harmonic_stop - 1) * len(offsets)
    model_weights[:, start:stop] -= np.log(12.)
    weight''')
open(p,'w').write(s)
PY
