"""Estimate bank pickup and reconstruct continuous leads on the recorder clock."""

import numpy as np
import torch
from scipy.fft import dct, idct, rfft, irfft
from scipy.interpolate import BSpline
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse import block_diag, csr_matrix, diags, hstack
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits


PATCH = 300
PATCHES = 10
SAMPLES = PATCHES * PATCH
LAGS = np.arange(-3, 9)
SAMPLE_RATE = 100
FREQUENCIES = np.arange(PATCH) * SAMPLE_RATE / (2 * PATCH)
KNOT_SPACING = 12
KNOTS = np.arange(-3 * KNOT_SPACING, SAMPLES + 4 * KNOT_SPACING, KNOT_SPACING)
SPLINE = BSpline.design_matrix(np.arange(SAMPLES), KNOTS, 3).tocsr()
THIRD_DIFFERENCE = np.diff(np.eye(SPLINE.shape[1]), n=3, axis=0)
ROUGHNESS = csr_matrix(THIRD_DIFFERENCE.T @ THIRD_DIFFERENCE)
SPLINE_SQUARED = SPLINE.multiply(SPLINE)


def _prior_spectrum():
    f = FREQUENCIES
    eeg = (19 / (1 + (f / 4) ** 2) + 2 * np.exp(-((f - 12) / 6) ** 2))
    eeg *= 1 / (1 + (f / 28) ** 18)
    eye = 65 / (1 + (f / 2.1) ** 5) + 0.24 * eeg
    chin = 3 / ((1 + (17 / np.maximum(f, 0.01)) ** 22) * (1 + (f / 37) ** 32))
    flow = 140 / (1 + (f / 0.8) ** 6)
    return np.stack((eeg, eeg, eye, chin, flow), axis=0)


PRIOR = _prior_spectrum()


def _lagged(witness):
    index = np.arange(SAMPLES)[:, None] - LAGS
    return np.where((index >= 0) & (index < SAMPLES),
                    witness[index.clip(0, SAMPLES - 1)], 0.0)


def _spectral_weights(residual, active, noise):
    power = dct(residual, norm="ortho") ** 2
    total = (power * active[..., None]).sum(axis=0) / np.maximum(active.sum(axis=0)[:, None], 1)
    global_power = gaussian_filter1d(total, 3, axis=-1)
    local_power = gaussian_filter1d(power, 5, axis=-1)
    spectrum = np.maximum(global_power, noise)
    spectrum = np.maximum(spectrum, 0.035 * PRIOR)
    local_power = np.clip(local_power, noise, 6 * spectrum)
    return active[..., None] / (0.57 * spectrum + 0.43 * local_power)


def _ridge(gram, rhs):
    ridge = max(np.trace(gram) * 1e-9, 1e-10)
    return solve(gram + ridge * np.eye(len(rhs)), rhs, assume_a="pos", check_finite=False)


def _fit_path(lagged, envelope, weighted_target, weights, gains):
    regressors = dct((lagged * envelope[:, None]).reshape(PATCHES, PATCH, -1),
                     axis=1, norm="ortho")
    collapsed_weights = np.einsum("pcf,c->pf", weights, gains ** 2).ravel()
    collapsed_target = np.einsum("pcf,c->pf", weighted_target, gains).ravel()
    regressors = regressors.reshape(SAMPLES, -1)
    return _ridge(regressors.T @ (collapsed_weights[:, None] * regressors),
                  regressors.T @ collapsed_target)


def _fit_gains(pickup, weighted_target, weights):
    spectrum = dct(pickup.reshape(PATCHES, PATCH), norm="ortho")[:, None, :]
    return (spectrum * weighted_target).sum(axis=(0, 2)) / (
        (spectrum ** 2 * weights).sum(axis=(0, 2)) + 1e-10
    )


def _fit_envelope(carrier, weights, target, basis, penalty, coefficients):
    """Solve the regularized envelope system with the same whitening as the FIR fit."""
    def apply_precision(trace):
        spectrum = dct(trace.reshape(PATCHES, PATCH), norm="ortho")
        return idct(spectrum * weights, norm="ortho").ravel()

    transpose = basis.T.tocsr()
    rhs = transpose @ (carrier * idct(target, norm="ortho").ravel())
    information = carrier ** 2 * np.repeat(weights.mean(axis=1), PATCH)
    diagonal = basis.multiply(basis).T @ information + penalty.diagonal()
    diagonal = np.maximum(diagonal, 1e-6)

    def normal(vector):
        return transpose @ (carrier * apply_precision(carrier * (basis @ vector))) + penalty @ vector

    size = basis.shape[1]
    fitted, _ = cg(LinearOperator((size, size), matvec=normal), rhs, x0=coefficients,
                   M=LinearOperator((size, size), matvec=lambda vector: vector / diagonal),
                   maxiter=45, rtol=3e-6)
    return fitted


def _contact_steps(carrier, envelope, weights, target):
    """Locate abrupt sensitivity changes using the whitened residual and carrier."""
    root = np.sqrt(weights)
    carrier_white = idct(root * dct(carrier.reshape(PATCHES, PATCH), norm="ortho"), norm="ortho").ravel()
    fitted = dct((envelope * carrier).reshape(PATCHES, PATCH), norm="ortho")
    observed = np.divide(target, root, out=np.zeros_like(target), where=root > 0)
    residual_white = idct(observed - root * fitted, norm="ortho").ravel()
    info = carrier_white ** 2
    score = carrier_white * residual_white
    info_sum = np.r_[0.0, np.cumsum(info)]
    score_sum = np.r_[0.0, np.cumsum(score)]
    candidates = {}
    for width in (8, 16, 28):
        left = info_sum[width:SAMPLES - width] - info_sum[:SAMPLES - 2 * width]
        right = info_sum[2 * width:SAMPLES] - info_sum[width:SAMPLES - width]
        a = (score_sum[width:SAMPLES - width] - score_sum[:SAMPLES - 2 * width]) / np.maximum(left, 1)
        b = (score_sum[2 * width:SAMPLES] - score_sum[width:SAMPLES - width]) / np.maximum(right, 1)
        evidence = np.abs(b - a) * np.sqrt(left * right / np.maximum(left + right, 1))
        indices = np.flatnonzero((evidence == maximum_filter1d(evidence, 19)) &
                                 (evidence > 4.75) & (np.abs(b - a) > 0.065))
        for i in indices:
            position = i + width
            candidates[position] = max(candidates.get(position, 0), evidence[i])
    selected = []
    for position in sorted(candidates, key=candidates.get, reverse=True):
        if all(abs(position - other) > 25 for other in selected):
            selected.append(position)
        if len(selected) == 10:
            break
    return selected


def _step_samples(samples, positions, widths):
    # Subtract a smooth transition to keep the steps local and identifiable
    # separately from the slowly varying spline.
    distance = samples[:, None] - positions
    transition = np.clip((distance + 36) / 72, 0.0, 1.0)
    widths = np.asarray(widths)
    fast = np.clip((distance + widths + 0.5) / (2 * widths + 1), 0, 1)
    return fast ** 2 * (3 - 2 * fast) - transition ** 2 * (3 - 2 * transition)


def _refine_steps(positions, widths, carrier, envelope, amplitudes, weights, target):
    for i, position in enumerate(positions):
        first = max(0, (position - 48) // PATCH)
        last = min(PATCHES, (position + 48) // PATCH + 1)
        samples = np.arange(first * PATCH, last * PATCH)
        trial_positions = np.arange(max(1, position - 8), min(SAMPLES, position + 9))
        trials = np.tile(trial_positions, 5)
        trial_widths = np.repeat([0, 2, 5, 9, 14], len(trial_positions))
        steps = _step_samples(samples, trials, trial_widths)
        current = (trials == position) & (trial_widths == widths[i])
        remaining = envelope[samples] - amplitudes[i] * steps[:, current].ravel()
        prediction = dct((carrier[samples] * remaining).reshape(-1, PATCH), norm="ortho")
        residual = target[first:last] - weights[first:last] * prediction
        regressors = dct((carrier[samples, None] * steps).reshape(last - first, PATCH, -1),
                         axis=1, norm="ortho")
        score = np.einsum("pft,pf->t", regressors, residual)
        norm = np.einsum("pft,pf->t", regressors ** 2, weights[first:last]) + 1e-6
        best = np.argmax(score ** 2 / norm)
        envelope[samples] = remaining + (score[best] / norm[best]) * steps[:, best]
        positions[i] = trials[best]
        widths[i] = trial_widths[best]
        amplitudes[i] = score[best] / norm[best]


def _cancel_bank(data, active, witness):
    lagged = _lagged(witness)
    observed = dct(data, norm="ortho")
    weights = active[..., None] / (PRIOR + 0.008)
    weighted_target = observed * weights
    coefficients = np.ones(SPLINE.shape[1])
    basis = SPLINE
    envelope = np.ones(SAMPLES)
    # Select the initial path by how much it explains jointly across the leads.
    # This also works when flow is only observed during a weak contact interval.
    lag_spectrum = dct(lagged.reshape(PATCHES, PATCH, -1), axis=1, norm="ortho")
    lag_spectrum = lag_spectrum.reshape(SAMPLES, -1)
    candidates = []
    for channel in np.flatnonzero(active.any(axis=0)):
        precision = weights[:, channel].ravel()
        rhs = weighted_target[:, channel].ravel()
        candidate = _ridge(lag_spectrum.T @ (precision[:, None] * lag_spectrum),
                           lag_spectrum.T @ rhs)
        predicted = (lag_spectrum @ candidate).reshape(PATCHES, 1, PATCH)
        numerator = (predicted * weighted_target).sum(axis=(0, 2))
        denominator = (predicted ** 2 * weights).sum(axis=(0, 2)) + 1e-10
        candidates.append((np.sum(numerator ** 2 / denominator), candidate))
    if not candidates:
        return np.zeros_like(data)
    path = max(candidates, key=lambda item: item[0])[1]
    noise = np.full((5, 1), 0.006)
    positions, widths = [], []
    for iteration in range(17):
        carrier = lagged @ path
        gains = _fit_gains(carrier * envelope, weighted_target, weights)
        path = _fit_path(lagged, envelope, weighted_target, weights, gains)
        carrier = lagged @ path
        combined_weights = np.einsum("pcf,c->pf", weights, gains ** 2)
        combined_target = np.einsum("pcf,c->pf", weighted_target, gains)

        information = carrier ** 2 * np.repeat(combined_weights.mean(axis=1), PATCH)
        strength = max(np.median(SPLINE_SQUARED.T @ information), 1e-3)
        penalty = 0.26 * strength * ROUGHNESS + diags(np.full(SPLINE.shape[1], 0.00015 * strength))
        if positions and iteration in (8, 12, 15):
            _refine_steps(positions, widths, carrier, envelope, coefficients[SPLINE.shape[1]:],
                          combined_weights, combined_target)
        if iteration in (5, 10):
            candidates = _contact_steps(carrier, envelope, combined_weights, combined_target)
            additional = [p for p in candidates if all(abs(p - known) > 24 for known in positions)]
            positions.extend(additional)
            widths.extend([0] * len(additional))
            coefficients = np.r_[coefficients, np.zeros(len(additional))]
        if positions:
            steps = csr_matrix(_step_samples(np.arange(SAMPLES), positions, widths))
            basis = hstack((SPLINE, steps), format="csr")
            step_penalty = diags(np.full(len(positions), 0.005 * strength))
            penalty = block_diag((penalty, step_penalty), format="csr")
        coefficients = _fit_envelope(carrier, combined_weights, combined_target, basis, penalty, coefficients)
        envelope = np.clip(basis @ coefficients, 0.035, 6.0)
        # The envelope and FIR have a shared scale. Keep the envelope mean
        # at unity so the amplitude stays with the pickup model.
        scale = envelope.mean()
        envelope /= scale
        coefficients /= scale
        path *= scale
        if iteration in (1, 4, 8):
            pickup = (lagged @ path * envelope).reshape(PATCHES, 1, PATCH)
            residual = (data - pickup * gains[None, :, None]) * active[..., None]
            tail = dct(residual, norm="ortho")[..., 267:]
            for channel in np.flatnonzero(active.any(axis=0)):
                samples = tail[active[:, channel], channel]
                noise[channel, 0] = np.clip(np.median(samples ** 2) / 0.455, 0.0018, 0.018)
            weights = _spectral_weights(residual, active, 0.85 * noise)
            weighted_target = observed * weights

    pickup = (lagged @ path * envelope).reshape(PATCHES, 1, PATCH)
    return (data - pickup * gains[None, :, None]) * active[..., None]


def _denoise(trace):
    """Apply a local spectral Wiener estimate on each reassembled lead."""
    size, hop = 400, 100
    window = np.sin(np.pi * (np.arange(size) + 0.5) / size)
    padded = np.pad(trace, ((0, 0), (size // 2, size // 2)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, size, axis=-1)[:, ::hop]
    spectrum = rfft(frames * window, axis=-1)
    power = np.abs(spectrum) ** 2 / (window @ window)
    smoothed = gaussian_filter1d(gaussian_filter1d(power, 1.1, axis=-1), 0.9, axis=1)
    noise = np.clip(np.median(power[..., 176:], axis=(1, 2)) / np.log(2), 0.0014, 0.027)
    f = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    noise_floor = noise[:, None, None]
    global_power = gaussian_filter1d(power.mean(axis=1, keepdims=True), 1.25, axis=-1)
    # The spectral shape is more stable than the short-time level, especially
    # for the chin lead. Track the level without letting noisy bins set its band.
    excess = np.maximum(global_power - noise_floor, 0)
    support = (excess > 2 * noise_floor)
    level = (smoothed * support).sum(axis=-1, keepdims=True)
    level /= np.maximum((global_power * support).sum(axis=-1, keepdims=True), 1e-8)
    expected = noise_floor + excess * level
    estimated = 0.54 * smoothed + 0.46 * expected
    gain = np.clip(1 - 1.24 * noise_floor / np.maximum(estimated, 1e-10), 0, 1)
    flow_gain = 1 / (1 + (f / 3.1) ** 14)
    flow_signal = 1 / (1 + (f / 1.25) ** 12)
    gain[4] = flow_gain * np.maximum(gain[4], flow_signal)
    recovered = irfft(spectrum * gain, n=size, axis=-1) * window
    result = np.zeros_like(padded)
    norm = np.zeros(padded.shape[-1])
    for i in range(frames.shape[1]):
        start = i * hop
        result[:, start:start + size] += recovered[:, i]
        norm[start:start + size] += window ** 2
    result = result[:, size // 2:-size // 2] / norm[size // 2:-size // 2]
    result -= np.median(result, axis=-1, keepdims=True)
    # Correct the energy lost to the conditional mean using the Wiener
    # uncertainty averaged over each patch. Smooth the correction in time.
    frame_times = np.arange(frames.shape[1]) * hop
    variance = noise[:, None] * gain.mean(axis=-1)
    energy = (result.reshape(5, PATCHES, PATCH) ** 2).mean(axis=-1)
    patch_times = (np.arange(PATCHES) + 0.5) * PATCH
    for channel in range(4):
        uncertainty = np.interp(patch_times, frame_times, variance[channel])
        correction = np.sqrt(1 + uncertainty / np.maximum(energy[channel], 0.06))
        result[channel] *= np.interp(np.arange(SAMPLES), patch_times, correction)
    scale = result.std(axis=-1, keepdims=True)
    return result / np.maximum(scale, 0.1)


def reconstruct(patches, mask, witness):
    batch = witness.shape[0] // 2
    measured = patches.detach().numpy().reshape(batch, 2, PATCHES, 5, PATCH)
    active = mask.detach().numpy()[:, :, ::PATCH].reshape(batch, 2, 5, PATCHES)
    active = active.transpose(0, 1, 3, 2).astype(bool)
    monitors = witness.detach().numpy().reshape(batch, 2, SAMPLES)
    coefficients = np.empty((batch, 2, PATCHES, 5, 240), dtype=np.float32)
    with threadpool_limits(limits=1, user_api="blas"):
        for epoch in range(batch):
            clean = np.zeros((PATCHES, 5, PATCH))
            for bank in range(2):
                clean += _cancel_bank(measured[epoch, bank], active[epoch, bank],
                                      monitors[epoch, bank])
            trace = clean.transpose(1, 0, 2).reshape(5, SAMPLES)
            trace = _denoise(trace)
            clean = trace.reshape(5, PATCHES, PATCH).transpose(1, 0, 2)
            # The decoder synthesizes the first 240 orthonormal DCT modes.
            coefficients[epoch] = dct(clean, norm="ortho")[..., :240] * active[epoch, ..., None]
    return torch.from_numpy(coefficients.reshape(-1, 5, 240))
