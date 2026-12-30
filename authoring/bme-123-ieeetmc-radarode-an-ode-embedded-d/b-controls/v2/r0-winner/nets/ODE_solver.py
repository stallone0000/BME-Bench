import math
import torch
from torch import nn
from .equations import d_x_d_t, d_y_d_t, d_z_d_t
from .ode_params import ODEParams

default_input = torch.Tensor((
        ([5, 0.25, -15.0 * math.pi / 180.0,
          -100.0, 0.1, 25.0 * math.pi / 180.0,
          480.0, 0.1, 40.0 * math.pi / 180.0,
          -120, 0.1, 60.0 * math.pi / 180.0,
          8, 0.4, 135.0 * math.pi / 180.0]))).reshape((1, 15))

def ode1_solver(input_params, ecg_len=200):
    """
    ecg_len: length of ecg signal, determined by estimated period
    input_params: parameters for PQRST, with size (batch_size, 15)
    return
    ecg_signal: with size batch_size * ecg_len
    """
    device = input_params.device
    ode_params = ODEParams(input_params.device, ecg_len)
    batchsize = input_params.shape[0]
    # initial values (do not change)
    x = torch.tensor(
        [-0.417750770388669 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    y = torch.tensor(
        [-0.9085616622823985 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    z = torch.tensor(
        [-0.004551233843726818 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    t = torch.tensor([0.0 for _ in range(input_params.shape[0])]
                     ).reshape((-1, 1)).view(batchsize, 1).to(device)

    x_signal = [x]
    y_signal = [y]
    z_signal = [z]
    for i in range(ecg_len-1):
        x, y, z, t = x.to(device), y.to(device), z.to(device), t.to(device)
        f_x = d_x_d_t(y, x, t, ode_params.omega)
        f_y = d_y_d_t(y, x, t, ode_params.omega)
        f_z = d_z_d_t(x, y, z, t, input_params, ode_params)
        t += 1 / 200

        x_signal.append(x + ode_params.h * f_x)
        y_signal.append(y + ode_params.h * f_y)
        z_signal.append(z + ode_params.h * f_z)

        x = x + ode_params.h * f_x
        y = y + ode_params.h * f_y
        z = z + ode_params.h * f_z

    z_signal = torch.stack(z_signal)
    return z_signal.squeeze(2).permute(1, 0)

def scale_output(input_params):
    # use input_params as the percentage range to scale the default_input
    # default_input = torch.Tensor(default_input)
    input_params = (1+1*input_params) * default_input.to(input_params.device)

    return input_params


class ECGParameterEstimator(nn.Module):
    def __init__(self):
        super(ECGParameterEstimator, self).__init__()

    def forward(self, x):
        # EDIT BELOW
        return _recover_beats(*x)


import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.signal import fftconvolve, find_peaks


def _correlate(data, atoms):
    return fftconvolve(
        data[None, None, :, :], atoms[:, :, ::-1, :], axes=2
    )[:, :, atoms.shape[2] // 2:atoms.shape[2] // 2 + len(data)].sum(axis=-1)


def _initial_path(candidates, scores, fits, count, n):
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


def _primary(correlation, gram, center):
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


def _packet_gram(atoms):
    flat = atoms.reshape(4, *atoms.shape[2:])
    return fftconvolve(flat[:, None], flat[None, :, ::-1],
                       axes=2).sum(axis=-1)


def _echo_search(correlation, gram, center, amplitude, orientation):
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
    contraction_low = np.clip((56. - 12. - (second - center)) / 5., -1., 1.)
    contraction_high = np.clip((56. + 12. - (second - center)) / 5., -1., 1.)
    lower = np.maximum(min_gain, 0.7 * amplitude * (1. - 0.36 * contraction_high)
                       / (1. + 0.36 * contraction_high) - 0.095)
    upper = np.minimum(max_gain, 0.7 * amplitude * (1. - 0.36 * contraction_low)
                       / (1. + 0.36 * contraction_low) + 0.095)
    lower = np.minimum(lower, upper)
    direct = np.clip(da / np.maximum(aa, 1e-9), lower, upper)
    direct_score = (2 * da - aa * direct) * direct
    best = int(np.argmax(direct_score))
    best_score = direct_score[best]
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
        score = np.where(valid, score - 27., -np.inf)
        i, j = np.unravel_index(score.argmax(), score.shape)
        if score[i, j] > best_score:
            best_score = score[i, j]
            gain = np.broadcast_to(e0, score.shape)[i, j]
            answer = (second[i], a1[i, j], (echo[j], gain, e1[i, j] / gain))
    return best_score, answer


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


def _refine(data, atoms, weights, params, motion=None):
    # Compress the weighted least-squares problem to the span of the
    # neighboring integer shifts, without approximating the fractional model.
    center_indices = [0, 1] + ([5] if len(params) == 8 else [])
    gain_indices = [2, 3] + ([6] if len(params) == 8 else [])
    angle_indices = [4, 4] + ([7] if len(params) == 8 else [])
    vibrations = [0, 1] + ([0] if len(params) == 8 else [])
    lower = np.array([0., 0., .40, .27, -1.08, 0., .21, -1.12])[:len(params)]
    upper = np.array([0., 0., 1.80, 1.26, 1.08, 0., .94, 1.12])[:len(params)]
    radius = 1.4 if motion is not None else 2.1
    lower[center_indices] = params[center_indices] - radius
    upper[center_indices] = params[center_indices] + radius
    bases = np.floor(lower[center_indices]).astype(int)
    stops = np.floor(upper[center_indices]).astype(int) + 2
    half = atoms.shape[-2] // 2
    start = max(0, bases.min() - half)
    stop = min(len(data), stops.max() + half)
    centers = np.concatenate([np.arange(lo, hi) for lo, hi in zip(bases, stops)])
    kinds = np.repeat(vibrations, stops - bases)
    bank = _atom_bank(atoms, start, stop, centers, kinds)
    weighted = bank * weights[start:stop, :, None]
    target = data[start:stop] * weights[start:stop]
    flat = weighted.reshape(-1, bank.shape[-1])
    gram = flat.T @ flat
    dot = flat.T @ target.ravel()
    if motion is not None:
        # Marginalize the low-rank motion independently at each time.
        # Channel weights enter both the observation and the motion fit.
        components, motion_root = motion
        columns = components[start:stop].transpose(0, 2, 1)
        basis = np.linalg.solve(motion_root[start:stop], columns @ weighted)
        background = np.linalg.solve(motion_root[start:stop],
                                     columns @ target[:, :, None])
        basis = basis.reshape(-1, bank.shape[-1])
        gram -= basis.T @ basis
        dot -= basis.T @ background.ravel()
    root = np.linalg.cholesky(gram + np.eye(len(gram)) * 1e-8)
    projected = np.linalg.solve(root, dot)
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
    values = result.x
    if motion is not None and len(params) == 8:
        _truncate(values, covariance, 5, 43., 68., other=0)
        _truncate(values, covariance, 6, .32, .82)
        _truncate(values, covariance, 7, -1., 1.)
    return values, covariance[:5, :5]


def _recover_beats(raw, raw_atoms, weights, count, transform, modes, power):
    data = raw @ transform
    atoms = raw_atoms @ transform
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
    scores = []
    fits_by_center = {}
    for center in candidates:
        primary_evidence, time, gain, angle = _primary(correlation, gram, center)
        score, (second, second_gain, echo) = _echo_search(
            correlation, gram, time, gain, angle
        )
        scores.append(primary_evidence + score)
        fits_by_center[center] = np.array([time, second, gain, second_gain, angle] +
                                          (list(echo) if echo is not None else []))
    centers = _initial_path(candidates, np.asarray(scores), list(fits_by_center.values()),
                            count, len(data))
    residual = data.copy()
    fits = []
    for center in centers:
        if center in fits_by_center:
            params = fits_by_center[center]
        else:
            _, time, gain, angle = _primary(correlation, gram, center)
            params = np.array([time, time + 56., gain, .7 * gain, angle])
        fits.append(params)
        _apply_fit(residual, atoms, params, -1.)
    for i, params in enumerate(fits):
        _apply_fit(residual, atoms, params, 1.)
        fits[i], _ = _refine(residual, atoms, weights, params)
        _apply_fit(residual, atoms, fits[i], -1.)
    residual = raw.copy()
    for params in fits:
        _apply_fit(residual, raw_atoms, params, -1.)
    cleaned = residual @ transform
    local_power = uniform_filter1d(cleaned**2, 29, axis=0)
    variance = gaussian_filter1d(np.maximum(local_power - 1.60, 0.), 2., axis=0)
    baseline = np.clip(np.median(cleaned**2, axis=0) / .45494, .80, 1.24)
    weights = 1. / np.sqrt(baseline + np.maximum(variance, weights**-2 - 1.))
    standardized = np.abs(cleaned) * weights
    weights *= np.sqrt(3.8 / np.maximum(standardized, 3.8))
    components = weights[:, :, None] * modes
    motion_root = np.linalg.cholesky(
        components.transpose(0, 2, 1) @ components
        + np.diag(1. / np.maximum(1.9 * power, 1e-9))
    )
    covariances = []
    for i, params in enumerate(fits):
        _apply_fit(residual, raw_atoms, params, 1.)
        fits[i], covariance = _refine(residual, raw_atoms, weights, params,
                                      (components, motion_root))
        _apply_fit(residual, raw_atoms, fits[i], -1.)
        covariances.append(covariance)
    return _coordinates(fits, covariances, len(data))


def _temporal_prior(values, variances, midpoint, angular=False, minimum_scale=.00015):
    size = len(values)
    grid = np.arange(size, dtype=float)
    lag = np.abs(grid[:, None] - grid)
    independent = np.eye(size)
    common = np.ones((size, size))
    noise_covariance = np.diag(variances) if variances.ndim == 1 else variances
    scale = max(np.var(values) - np.mean(np.diag(noise_covariance)), minimum_scale)
    prior_mean = np.full(size, midpoint)
    # Mix smooth, oscillatory, and independent variation. The independent
    # component lets successive controls depart from their common trend.
    models = [independent]
    oscillatory = []
    for length in (1.8, 3.5, 6., 10., 18., 30.):
        distance = lag / length
        models.append((1. + distance) * np.exp(-distance))
        if angular or length >= 3.5:
            models.append(np.exp(-.5 * distance**2))
    for frequency in np.arange(.045, .756, .015 if angular else .025):
        oscillatory.append(np.cos(frequency * lag))
    models.extend(oscillatory)
    harmonic_start = len(models)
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
            if residual_power[index] < 3.7 * np.sum(remainder**2):
                continue
            fast = np.cos(omega[index] * lag)
            for fraction in (.08, .25, .50):
                models.extend((1. - fraction) * smooth + fraction * fast for smooth in slow)

    harmonic_stop = len(models)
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
    multipliers = scale * np.array([.6, 1., 1.85])
    covariance = (multipliers[:, None, None, None] * covariance[None]).reshape(-1, size, size)
    covariance += mean_variance * common
    total = covariance + noise_covariance + 1e-8 * independent
    roots = np.linalg.cholesky(total)
    standardized = np.linalg.solve(roots, np.broadcast_to(values - midpoint,
                                   (len(roots), size))[..., None])[..., 0]
    log_weight = (-np.log(np.diagonal(roots, axis1=1, axis2=2)).sum(axis=1)
                  - .5 * np.sum(standardized**2, axis=1))
    # Give the independent model meaningful prior weight alongside the
    # collection of correlated models.
    model_weights = log_weight.reshape(len(multipliers), -1)
    if not angular:
        model_weights[:, 0] += np.log(14.)
    # Account for choosing the faster frequencies from the observed data.
    start = 1 + (harmonic_start - 1) * len(offsets)
    stop = 1 + (harmonic_stop - 1) * len(offsets)
    model_weights[:, start:stop] -= np.log(12.)
    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    average = np.einsum("k,kij->ij", weight, covariance)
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
    return prior_mean, average


def _truncate(values, covariance, axis, lo, hi, other=None):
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


def _interval_update(r, estimates, covariance, local, posterior):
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
    mean, prior = _temporal_prior(normalized, interval_covariance / 2500.,
                                  0., minimum_scale=1e-7)
    update = np.linalg.solve(prior + interval_covariance / 2500.,
                             mean - normalized) / 50.
    r = r + r_to_interval @ update
    estimates = estimates + (np.diff(trait_to_r, axis=1) @ update).reshape(-1, 4)
    return r, estimates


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
    deviation = cho_solve(total, (observed - prior_mean).ravel())
    estimates = prior_mean.ravel() + prior @ deviation
    posterior = prior - prior @ cho_solve(total, prior)
    estimates = _bound_posterior(
        estimates, posterior, np.tile([-1., -1., .75, -1.], count),
        np.tile([1., 1., 1.25, 1.], count)
    ).reshape(count, 4)
    update = np.linalg.solve(local, (estimates - observed)[..., None])[..., 0]
    c0 += np.sum(covariance[:, 0, 1:] * update, axis=1)
    s, d = estimates[:, :2].T
    r = c0 - 15. + 5. * s - 2. * d
    r, estimates = _interval_update(r, estimates, covariance, local, posterior)
    return np.column_stack((np.clip(r, 0., n - 1.),
                            np.clip(estimates[:, :2], -1., 1.)))
