# SPDX-License-Identifier: GPL-3.0-only
from functools import lru_cache

import numpy as np
from scipy import ndimage, signal
from scipy.fft import irfft, rfft
from scipy.linalg import cho_factor, cho_solve
from scipy.signal.windows import dpss, hann


def create_spectrogram(accel_sequence, fs=20):
    signal_mean = np.ascontiguousarray(accel_sequence.mean(axis=-1))
    _, _, power = signal.spectrogram(
        signal_mean, fs=fs, window=("tukey", 0.25), nperseg=64,
        noverlap=32, nfft=64, detrend="constant", scaling="spectrum",
        mode="psd", axis=-1,
    )
    return 10 * np.log10(power + 1e-10)


def compute_window_features(accel_subset, sampling_interval_sec=0.05):
    x, y, z = np.moveaxis(accel_subset, -1, 0)
    magnitude = np.sqrt(x**2 + y**2 + z**2)
    angle = np.rad2deg(np.arcsin(np.clip(x / magnitude, -1, 1)))
    mean = magnitude.mean(axis=-1)
    spectrum = np.abs(rfft(magnitude - mean[..., None], axis=-1))
    spectrum[..., 0] = 0
    dominant = spectrum.argmax(axis=-1) * (1 / (sampling_interval_sec * x.shape[-1]))
    dominant = np.where(np.ptp(magnitude, axis=-1) == 0, 0, dominant)
    return np.stack((mean, magnitude.std(axis=-1, ddof=1), angle.mean(axis=-1),
                     angle.std(axis=-1, ddof=1), dominant), axis=-1)


def _design(reference):
    n = len(reference)
    channels = np.concatenate((
        reference,
        np.pad(reference, ((1, 0), (0, 0)))[:n],
        np.pad(reference, ((2, 0), (0, 0)))[:n],
        reference * np.abs(reference) / 0.1,
    ), axis=1)
    segment, offset = np.divmod(np.arange(n), 1200)
    fraction = offset[:, None] / 1200
    design = np.zeros((n, 12 * (segment[-1] + 2)))
    columns = 12 * segment[:, None] + np.arange(12)
    rows = np.arange(n)[:, None]
    design[rows, columns] = channels * (1 - fraction)
    design[rows, columns + 12] = channels * fraction
    return design


def _solve_positive(matrix, target):
    factor = cho_factor(matrix, check_finite=False)
    return cho_solve(factor, target, check_finite=False)


def _solve_transfer(gram, target, relative_ridge):
    scale = np.sqrt(np.maximum(gram.diagonal(), 1e-18))
    normalized = gram / scale[:, None] / scale
    normalized.flat[::len(scale) + 1] += relative_ridge
    return _solve_positive(normalized, target / scale[:, None]) / scale[:, None]


def _initial_transfer(wrist, design, valid, noise):
    kernel = signal.firwin(9, 5.1, fs=20, pass_zero=False, window="hann")
    interior = ndimage.minimum_filter1d(valid, len(kernel), mode="constant")
    filtered_x = ndimage.convolve1d(design, kernel, axis=0)[interior]
    filtered_y = ndimage.convolve1d(wrist, kernel, axis=0)[interior]
    if len(filtered_y) < design.shape[1] * 2:
        return np.zeros((design.shape[1], 3))

    weights = np.ones(len(filtered_y))
    floor = noise * np.linalg.norm(kernel) * 0.8
    for _ in range(5):
        weighted = filtered_x.T * weights
        gains = _solve_transfer(weighted @ filtered_x, weighted @ filtered_y, 2e-5)
        error = filtered_y - filtered_x @ gains
        scale = np.maximum(1.4826 * np.median(np.abs(error), axis=0), floor)
        distance = np.sqrt(np.sum((error / scale)**2, axis=1))
        weights = np.minimum(1, (4.2 / np.maximum(distance, 1e-10))**2)
    return gains


def _interpolate(values, valid):
    indices = np.arange(len(values))
    known = indices[valid]
    if not len(known):
        return np.zeros_like(values)
    return np.stack([np.interp(indices, known, axis[valid]) for axis in values.T], axis=-1)


def _find_spikes(cleaned, valid, noise):
    # The fourth difference removes most smooth motion. A median estimate of
    # its local scale also allows for intervals of stronger rhythmic motion.
    filled = _interpolate(cleaned, valid)
    difference = ndimage.convolve1d(filled, np.array([1, -4, 6, -4, 1]) / 6, axis=0)
    distance = np.linalg.norm(difference, axis=1)
    background = ndimage.median_filter(distance, size=31)
    impulse = distance > np.maximum.reduce((
        np.full(len(distance), 0.039), np.full(len(distance), 5.1 * noise * np.sqrt(70) / 6),
        3.0 * background,
    ))
    # Require a local baseline deviation too, since adjacent samples can
    # have a large difference response to the same transient.
    baseline = ndimage.median_filter(filled, size=(5, 1))
    deviation = np.linalg.norm(filled - baseline, axis=1)
    impulse &= deviation > np.maximum(0.037, 4.3 * noise)
    return valid & ~impulse


_BLOCK = 256
_HOP = 32


@lru_cache(maxsize=None)
def _tapers(length, bandwidth, count):
    return dpss(length, bandwidth, Kmax=count, sym=False, norm=2)


def _local_power(values, observed, centers, noise, length, bandwidth, count):
    positions = centers[:, None] + np.arange(length) - length // 2
    positions = _reflect(positions, len(values))
    frames = values[positions]
    mask = observed[positions]
    time = np.linspace(-1, 1, length)
    centered = frames - frames.mean(axis=1, keepdims=True)
    slope = np.einsum("t,btc->bc", time, centered) / (time @ time)
    centered -= time[None, :, None] * slope[:, None, :]
    tapers = _tapers(length, bandwidth, count)
    tapered = centered[:, None] * tapers[None, :, :, None]
    nfft = max(length, _BLOCK)
    transformed = rfft(tapered, n=nfft, axis=2)[:, :, ::nfft // _BLOCK]
    power = (np.abs(transformed)**2).mean(axis=1)
    # Interpolation ahead of spectral estimation suppresses white noise at gaps.
    white_fraction = np.minimum(mask @ (tapers**2).mean(axis=0), 1)
    return power + (1 - white_fraction[:, None, None]) * noise**2


def _reflect(indices, length):
    folded = indices % (2 * (length - 1))
    return np.minimum(folded, 2 * (length - 1) - folded)


def _power_estimates(values, observed, centers, noise):
    filled = _interpolate(values, observed)
    short = _local_power(filled, observed, centers, noise, 144, 1.65, 3)
    long = _local_power(filled, observed, centers, noise, 256, 1.7, 3)
    return short, long


def _precision_apply(values, missing, precision):
    # Marginalize the unknown rows of the circulant Gaussian precision.
    # The same solve also supplies their conditional values for smoothing.
    result = irfft(rfft(values, axis=0) * precision[:, None], n=len(values), axis=0)
    if not missing.size:
        return result, np.empty((0, values.shape[1]))
    kernel = irfft(precision, n=len(values))
    gaps = kernel[missing[:, None] - missing]
    conditional = _solve_positive(gaps, result[missing])
    result -= kernel[np.arange(len(values))[:, None] - missing] @ conditional
    return result, -conditional


def _refine_transfer(wrist, design, cleaned, valid, noise):
    # A locally whitened fit can also use the witness in quieter parts of the
    # motion band, where a high-pass fit discards useful bed excitation.
    hop = 64
    centers = np.arange(0, len(wrist), hop)
    short, long = _power_estimates(cleaned, valid, centers, noise)
    power = (0.75 * short + 0.25 * long).mean(axis=-1)
    precision = 1 / np.maximum(power, noise**2)
    precision[:, :4] *= np.array([1e-5, 1e-5, 0.003, 0.12])
    window = hann(_BLOCK, sym=False)
    gram = np.zeros((design.shape[1], design.shape[1]))
    target = np.zeros((design.shape[1], 3))
    for center, weight in zip(centers, precision):
        start = max(0, center - _BLOCK // 2)
        end = min(len(wrist), center + _BLOCK // 2)
        rows = slice(start, end)
        first = start // 1200 * 12
        last = ((end - 1) // 1200 + 2) * 12
        cols = slice(first, last)
        block_start = start - center + _BLOCK // 2
        band = slice(block_start, block_start + end - start)
        size = last - first
        inputs = np.zeros((_BLOCK, size + 3))
        inputs[band, :size] = design[rows, cols]
        inputs[band, size:] = wrist[rows] - cleaned[center]
        present = np.ones(_BLOCK, dtype=bool)
        present[band] = valid[rows]
        missing = np.flatnonzero(~present)
        inputs[missing] = 0
        inputs *= window[:, None]
        whitened, _ = _precision_apply(inputs, missing, weight)
        fitted = inputs[:, :size].T @ whitened
        gram[cols, cols] += fitted[:, :size]
        target[cols] += fitted[:, size:]
    # Weakly constrain poorly identified gain combinations in narrowband beds.
    gram.flat[::len(gram) + 1] += 4.0
    return _solve_transfer(gram, target, 4e-6)


def _wiener_gains(short, long, low, noise):
    frequency = np.arange(short.shape[1]) * 20 / _BLOCK
    # Longer frames resolve breathing and settle the noise floor during rest.
    # Short frames limit smearing of changes in the movement spectrum.
    short_mix = np.clip((frequency - 0.35) / 0.85, 0.0, 0.8)[None, :, None]
    power = (1 - short_mix) * long + short_mix * short
    low_mix = np.exp(-(frequency / 0.51)**4)[None, :, None]
    power = low_mix * low + (1 - low_mix) * power
    shared = power.mean(axis=-1, keepdims=True)
    power = 0.8 * power + 0.2 * shared
    floor = noise**2
    activity = np.maximum(short.mean(axis=-1)[:, 7:74] / floor - 1, 0)
    quiet = 1 / (1 + (activity.max(axis=-1) / 7)**2)
    high = np.clip((frequency - 0.46) / 0.46, 0, 1)
    threshold = floor * (1.40 + 1.2 * quiet[:, None] * high +
                         0.85 * np.clip((frequency - 4.7) / 1.1, 0, 1))
    excess = np.maximum(power - threshold[:, :, None], 0)
    # Soft confidence gating limits the isolated bins admitted by chance.
    prior = excess**2 / (excess + 1.10 * floor)
    gain = prior / (prior + floor)
    low_frequency = np.exp(-(frequency / 0.125)**4)[None, :, None]
    return 1 - (1 - gain) * (1 - low_frequency)


def _smooth(values, valid, noise, rhythm=None):
    centers = np.arange(0, len(values) + _HOP, _HOP)
    short, long = _power_estimates(values, valid, centers, noise)
    filled = _interpolate(values, valid)
    low = _local_power(filled, valid, centers, noise, 512, 2.0, 4)
    if rhythm is not None:
        motion_short, motion_long = _power_estimates(rhythm, valid, centers, noise)
        short += 0.12 * motion_short
        long += 0.12 * motion_long
    gains = _wiener_gains(short, long, low, noise)
    offset = np.arange(_BLOCK) - _BLOCK // 2
    taper = hann(_BLOCK, sym=False)
    blend = np.maximum(1 - np.abs(offset) / _HOP, 0)
    output = np.zeros_like(values)
    for center, gain in zip(centers, gains):
        indices = center + offset
        reflected = _reflect(indices, len(values))
        missing = np.flatnonzero(~valid[reflected])
        frame = filled[reflected].copy()
        level = filled[min(center, len(values) - 1)]
        frame -= level
        frame *= taper[:, None]
        if missing.size:
            frame[missing] = 0
        for axis in range(3):
            precision = np.maximum(1 - gain[:, axis], 1e-6)
            innovation, prediction = _precision_apply(frame[:, axis:axis + 1], missing, precision)
            frame[:, axis] -= innovation[:, 0]
            frame[missing, axis] = prediction[:, 0]
        keep = (indices >= 0) & (indices < len(values)) & (blend > 0)
        output[indices[keep]] += blend[keep, None] * (
            frame[keep] / taper[keep, None] + level
        )
    return output


@lru_cache(maxsize=1)
def _rhythm_grid():
    seconds = np.arange(-48, 49) / 20
    window = np.exp(-0.5 * (seconds / 0.80)**2)
    trend = np.stack((np.ones_like(seconds), seconds, seconds**2), axis=1)
    return seconds, window, trend


def _rhythmic_component(values, valid, noise):
    """Estimate coherent cadence and harmonics before smoothing the residual."""
    hop = 16
    centers = np.arange(0, len(values) + hop, hop)
    seconds, window, trend = _rhythm_grid()
    offsets = np.arange(-48, 49)
    indices = centers[:, None] + offsets
    reflected = _reflect(indices, len(values))
    present = valid[reflected] & (indices >= 0) & (indices < len(values))
    filled = _interpolate(values, valid)[reflected]
    # Seed the fit with a local cadence peak supported by its harmonic.
    short_window = np.exp(-0.5 * (seconds / 0.47)**2)
    baseline = (filled * short_window[None, :, None]).sum(axis=1) / short_window.sum()
    transformed = rfft((filled - baseline[:, None]) * short_window[None, :, None],
                       n=256, axis=1)
    power = (np.abs(transformed)**2).mean(axis=-1)
    band = np.arange(10, 36)
    candidates = power[:, band] + 0.7 * power[:, 2 * band]
    peaks = candidates.argmax(axis=-1)
    seed = band[peaks] * (20 / 256)
    strength = candidates[np.arange(len(centers)), peaks]
    candidate_frames = strength > 6.5 * (short_window @ short_window) * noise**2
    seed_slope = np.clip(np.gradient(ndimage.median_filter(seed, size=3), hop / 20),
                         -0.42, 0.42)

    output = np.zeros_like(values)
    for frame_index in np.flatnonzero(candidate_frames):
        center = centers[frame_index]
        mask = present[frame_index]
        if np.count_nonzero(mask) < 40:
            continue
        t = seconds[mask]
        weights = window[mask]
        root = np.sqrt(weights)
        y = values[reflected[frame_index, mask]]
        start_f = seed[frame_index]
        f = start_f
        slope = seed_slope[frame_index]
        basis = trend[mask]
        y_weighted = y * root[:, None]
        phase_basis = 2 * np.pi * np.stack((t, 0.5 * t**2), axis=-1)

        for _ in range(5):
            phase = phase_basis @ [f, slope]
            c, s = np.cos(phase), np.sin(phase)
            c2, s2 = np.cos(2 * phase), np.sin(2 * phase)
            design = np.column_stack((basis, c, s, c2, s2)) * root[:, None]
            gram = design.T @ design
            factor = cho_factor(gram, check_finite=False)
            coef = cho_solve(factor, design.T @ y_weighted, check_finite=False)
            residual = y_weighted - design @ coef
            derivative = (-s[:, None] * coef[3] + c[:, None] * coef[4]
                          - 2 * s2[:, None] * coef[5] + 2 * c2[:, None] * coef[6])
            jacobian = (derivative[:, :, None] * root[:, None, None]
                        * phase_basis[:, None, :])
            flat = jacobian.reshape(len(y), -1)
            flat -= design @ cho_solve(factor, design.T @ flat, check_finite=False)
            flat = flat.reshape(-1, 2)
            normal = flat.T @ flat
            normal.flat[::3] += 2 * noise**2
            update = _solve_positive(normal, flat.T @ residual.ravel())
            f = np.clip(f + np.clip(update[0], -0.20, 0.20),
                        max(0.72, start_f - 0.42), min(2.84, start_f + 0.42))
            slope = np.clip(slope + np.clip(update[1], -0.24, 0.24), -0.65, 0.65)

        # Let the amplitudes vary through activity onset and offset. The
        # central reconstruction uses only a small fraction of each fit.
        phase = phase_basis @ [f, slope]
        oscillators = np.column_stack((np.cos(phase), np.sin(phase),
                                       np.cos(2 * phase), np.sin(2 * phase)))
        design = np.column_stack((basis, oscillators, t[:, None] * oscillators))
        weighted = design * root[:, None]
        gram = weighted.T @ weighted
        gram.flat[::len(gram) + 1] += 0.04
        coef = _solve_positive(gram, weighted.T @ y_weighted)
        rhythm = design[:, 3:] @ coef[3:]
        err = y - design @ coef
        evidence = np.sum(weights[:, None] * rhythm**2) / (3 * weights.sum())
        lack_of_fit = np.sum(weights[:, None] * err**2) / (3 * weights.sum())
        confidence = np.clip((evidence / max(noise**2, lack_of_fit) - 2.0) / 4, 0, 1)
        fundamental = np.sum(coef[3:5]**2)
        harmonic = np.sum(coef[5:7]**2)
        confidence *= np.clip((fundamental / (harmonic + noise**2) - 0.40) / 0.9, 0, 1)
        confidence *= 0.22 + 0.78 * np.clip((abs(slope) - 0.025) / 0.20, 0, 1)

        keep = (np.abs(offsets) < hop) & (indices[frame_index] >= 0) & (indices[frame_index] < len(values))
        t_out = seconds[keep]
        phase = 2 * np.pi * (f * t_out + 0.5 * slope * t_out**2)
        oscillators = np.column_stack((np.cos(phase), np.sin(phase),
                                       np.cos(2 * phase), np.sin(2 * phase)))
        prediction = oscillators @ coef[3:7] + (t_out[:, None] * oscillators) @ coef[7:]
        blend = (1 - np.abs(offsets[keep]) / hop) * confidence
        output[indices[frame_index, keep]] += blend[:, None] * prediction
    return output


def _restore_motion(values, valid, noise):
    rhythm = _rhythmic_component(values, valid, noise)
    rhythm *= 0.80
    return rhythm + _smooth(values - rhythm, valid, noise, rhythm)


def _stabilize_gravity(values, noise):
    # Gravity supplies a reference for unresolved very slow radial drift.
    # Keep radial acceleration when the measured baseline shows evidence for it.
    direction = ndimage.gaussian_filter1d(values, 14, axis=0)
    direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 0.25)
    radial = np.einsum("ij,ij->i", values, direction) - 1
    width = 165
    baseline = ndimage.gaussian_filter1d(radial, width)
    uncertainty = noise / np.sqrt(2 * np.sqrt(np.pi) * width)
    confidence = 1 / (1 + (baseline / (2.6 * uncertainty))**4)
    correction = ndimage.gaussian_filter1d(baseline * confidence, width / 2)
    return values - correction[:, None] * direction


def restore(wrist, witness, noise):
    recovered = np.empty_like(wrist)
    for burst, (observed, reference) in enumerate(zip(wrist, witness)):
        valid = np.isfinite(observed).all(axis=-1)
        readings = np.where(valid[:, None], observed, 0)
        design = _design(reference)
        has_witness = np.any(design)
        residual = readings
        if has_witness:
            gains = _initial_transfer(readings, design, valid, noise)
            residual = readings - design @ gains
        trusted = _find_spikes(residual, valid, noise)
        if has_witness:
            for _ in range(2):
                filled = _interpolate(residual, trusted)
                gains = _refine_transfer(readings, design, filled, trusted, noise)
                residual = readings - design @ gains
                trusted = _find_spikes(residual, valid, noise)
        clean = _restore_motion(residual, trusted, noise)
        # Check the denoised prediction for adjacent impulses missed by the
        # differencing test. Refit when newly identified faults affected GLS.
        deviation = np.linalg.norm(residual - clean, axis=1)
        accepted = trusted & (deviation <= max(0.044, 5.4 * noise))
        if np.any(accepted != trusted):
            if has_witness:
                gains = _refine_transfer(readings, design, clean, accepted, noise)
                residual = readings - design @ gains
            clean = _restore_motion(residual, accepted, noise)
        clean = _stabilize_gravity(clean, noise)
        magnitude = np.linalg.norm(clean, axis=-1)
        clean[magnitude == 0, 2] = 1.0
        magnitude[magnitude == 0] = 1.0
        recovered[burst] = clean * (np.clip(magnitude, 0.250000000000001, 2.49999999999999) / magnitude)[:, None]
    return recovered
