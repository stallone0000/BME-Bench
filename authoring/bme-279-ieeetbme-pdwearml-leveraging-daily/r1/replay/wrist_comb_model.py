"""Fuse independent activity recordings through shared tremor parameters."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, freqz, sosfiltfilt

from kernels import butter_bandpass


def _directions(count):
    """An approximately uniform grid of unoriented unit axes."""
    z = (np.arange(count) + 0.5) / count
    azimuth = np.arange(count) * (np.pi * (3 - np.sqrt(5)))
    radius = np.sqrt(1 - z * z)
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))


def _project(record):
    axis = record["vibration"]
    rejection = record["confidence"]
    transform = np.eye(3) - rejection * np.outer(axis, axis)
    return record["spectrum"] @ transform, transform


def _axis_evidence(record, frequencies):
    spectrum, transform = _project(record)
    freqs = record["freqs"]
    band = (freqs >= 3.25) & (freqs <= 7.0)
    spectrum = spectrum[:, band]
    power = np.sum(abs(spectrum) ** 2, axis=-1)
    background = np.quantile(power, 0.35, axis=0)
    excess = np.maximum(power - 1.4 * background, 0)
    peak_weight = (excess / (0.004 + power.max(axis=1, keepdims=True))) ** 1.3
    weight = peak_weight / (0.11 + np.sqrt(power)) ** 1.6
    kernel = np.exp(-0.5 * ((freqs[band] - frequencies[:, None]) / 0.53) ** 2)
    covariance = np.einsum("tf,tfi,tfj->fij", weight, spectrum.real, spectrum.real)
    covariance += np.einsum("tf,tfi,tfj->fij", weight, spectrum.imag, spectrum.imag)
    covariance = np.einsum("cf,fij->cij", kernel, covariance) / len(power)
    return covariance, transform


def _shared_parameters(records):
    frequencies = np.arange(4, 6.251, 0.125)
    evidence = [_axis_evidence(record, frequencies) for record in records]

    def scores(axes):
        score = np.zeros((len(axes), len(frequencies)))
        for covariance, transform in evidence:
            projected = axes @ transform
            length2 = np.sum(projected**2, axis=1)
            trace = np.trace(covariance, axis1=1, axis2=2)
            explained = np.einsum("ai,cij,aj->ac", projected, covariance, projected)
            explained /= np.maximum(length2[:, None], 0.0225)
            agreement = explained / (0.013 + trace)
            score += np.log(0.22 + agreement)
            score -= 0.035 * (1 - length2[:, None]) ** 3
        return score

    axes = _directions(600)
    axis_index, freq_index = np.unravel_index(np.argmax(scores(axes)),
                                             (len(axes), len(frequencies)))
    axis = axes[axis_index]
    for scale in (0.10, 0.03):
        nearby = np.vstack((axis, axis + scale * axes, axis - scale * axes))
        nearby /= np.linalg.norm(nearby, axis=1, keepdims=True)
        score = scores(nearby)
        axis_index, freq_index = np.unravel_index(np.argmax(score), score.shape)
        axis = nearby[axis_index]
    return axis, frequencies[freq_index]


def _ridge(power, freqs, nominal):
    """Track a continuous carrier, falling back to the shared rate in silence."""
    bins = np.flatnonzero((freqs >= max(3.25, nominal - 1.08)) &
                          (freqs <= min(7.0, nominal + 1.08)))
    amplitude = np.sqrt(power[:, bins])
    emission = 1.65 * np.log1p(amplitude / 0.065)
    emission -= 0.18 * ((freqs[bins] - nominal) / 0.65) ** 2
    return _continuous_path(emission, freqs[bins], 0.26)


def _continuous_path(emission, frequencies, stiffness):
    change = (frequencies[:, None] - frequencies) / 0.125
    transition = stiffness * change**2
    back = np.empty(emission.shape, dtype=int)
    cost = emission[0]
    indexes = np.arange(len(frequencies))
    for frame in range(1, len(emission)):
        options = cost[:, None] - transition
        back[frame] = options.argmax(axis=0)
        cost = options[back[frame], indexes] + emission[frame]
    path = np.empty(len(emission), dtype=int)
    path[-1] = cost.argmax()
    for frame in range(len(path) - 1, 0, -1):
        path[frame - 1] = back[frame, path[frame]]
    return gaussian_filter1d(frequencies[path], 2, mode="nearest")


def _smooth(values, seconds, fs):
    return gaussian_filter1d(values, seconds * fs, axis=0, mode="nearest")


def _vibration_overlap(record, ridge):
    """Measure evidence that a vibration ridge occupies the carrier band."""
    freqs = record["freqs"]
    bins = np.flatnonzero((freqs >= 2.9) & (freqs <= 8.0))
    along = abs(record["spectrum"] @ record["vibration"])
    upper = along[:, 2 * bins]
    fundamental = along[:, bins]
    paired = fundamental * upper
    peak = paired.max(axis=1)
    carrier_band = np.exp(-0.5 * ((freqs[bins] - ridge[:, None]) / 0.65)**2)
    coincidence = (paired * carrier_band).max(axis=1)
    return coincidence / (peak + 0.004)


def _demodulate(signal, carrier, fs, width):
    lowpass = butter(4, width, fs=fs, output="sos")
    return sosfiltfilt(lowpass, 2 * signal * carrier.conj(), axis=0,
                       padtype="constant", padlen=min(len(signal) - 1, fs))


def _vibration_model(record, initial_target, overlap):
    """Predict vibration along its axis from the measured overtone phase."""
    fs = record["fs"]
    along = record["signal"] @ record["vibration"]
    if record["confidence"] < 0.65:
        return np.zeros_like(along), 0.0

    freqs = record["freqs"]
    bins = np.flatnonzero((freqs >= 2.8) & (freqs <= 8.1))
    harmonic = abs(record["spectrum"] @ record["vibration"])
    evidence = np.log1p(harmonic[:, bins] / 0.13)
    evidence += 2.3 * np.log1p(harmonic[:, 2 * bins] / 0.055)
    ridge = _continuous_path(evidence, freqs[bins], 0.20)
    rate = np.interp(np.arange(len(along)), record["centers"], ridge)
    phase = 2 * np.pi / fs * np.cumsum(rate)
    overtone = _demodulate(along, np.exp(2j * phase), fs, 1.5)
    amplitude = abs(overtone)
    if np.median(amplitude) < 0.025:
        return np.zeros_like(along), 0.0

    b, a = butter_bandpass(0.3, 17, fs)
    _, fundamental_response = freqz(b, a, worN=rate, fs=fs)
    _, overtone_response = freqz(b, a, worN=2 * rate, fs=fs)
    phase += 0.5 * np.unwrap(np.angle(overtone / overtone_response))
    oscillator = np.exp(1j * phase) * fundamental_response
    template_amplitude = amplitude / np.maximum(abs(overtone_response), 0.45)
    fundamental = _demodulate(along - initial_target, np.exp(1j * phase), fs, 1.2)
    fundamental /= fundamental_response
    weight = 1 / (0.1 + overlap) * np.clip(amplitude / 0.12, 0, 1)
    weight[:fs // 2] = 0
    weight[-fs // 2:] = 0
    for _ in range(3):
        coefficient = np.sum(weight * template_amplitude * fundamental)
        coefficient /= np.sum(weight * template_amplitude**2) + 1e-12
        residual = abs(fundamental - coefficient * template_amplitude)
        weight *= 1 / (1 + (residual / 0.27)**2)

    energy = np.sum(weight * abs(fundamental)**2) + 1e-12
    fit = 1 - np.sum(weight * residual**2) / energy
    strength = np.clip((fit - 0.66) / 0.25, 0, 1) * record["confidence"]
    model = np.real(coefficient * template_amplitude * oscillator)
    return model, strength


def _recover(record, axis, nominal):
    fs = record["fs"]
    signal = record["signal"]
    freqs = record["freqs"]
    centers = record["centers"]
    vibration = record["vibration"]
    confidence = record["confidence"]
    spectrum, transform = _project(record)
    projected_axis = transform @ axis
    length = max(np.linalg.norm(projected_axis), 1e-8)
    beam = projected_axis / length
    matched = abs(spectrum @ beam) ** 2
    ridge = _ridge(matched, freqs, nominal)

    # Demodulate in the original time base, keeping the signed complex envelope.
    sample = np.arange(len(signal))
    rate = np.interp(sample, centers, ridge)
    phase = 2 * np.pi / fs * np.cumsum(rate)
    carrier = np.exp(1j * phase)
    envelope = _demodulate(signal, carrier[:, None], fs, 1.40)
    projected = envelope @ transform
    main = projected @ beam

    # Estimate the local residual from sidebands and shrink weak envelopes.
    distance = abs(freqs[None, :] - ridge[:, None])
    sideband = (distance >= 1.35) & (distance <= 2.30) & (freqs >= 3.1)
    noise = np.ma.median(np.ma.array(np.sqrt(matched), mask=~sideband), axis=1)
    noise = median_filter(noise.filled(0), size=5, mode="nearest")
    noise = np.interp(sample, centers, noise)
    strength = np.sqrt(_smooth(abs(main)**2, 0.105, fs))
    floor = np.quantile(strength, 0.28)
    threshold = 0.028 * length + 0.47 * np.minimum(noise, 0.23) + 0.75 * floor
    threshold = np.minimum(threshold, 0.32 * np.quantile(strength, 0.92) + 0.015)
    gain = np.clip(1 - (threshold / (strength + 1e-8)) ** 4, 0, 1)

    # The perpendicular channels can reveal direction changes. Along the
    # rejected axis, infer the missing component from nearby separated periods.
    baseline = main[:, None] * (axis / max(length, 0.26))
    agreement = np.clip((strength / (2.4 * threshold + 1e-8)) - 0.25, 0, 1)
    off_axis = projected - main[:, None] * beam
    directional = _smooth(np.real(off_axis * main.conj()[:, None]), 0.16, fs)
    directional /= (_smooth(abs(main)**2, 0.16, fs) + 0.0015)[:, None]
    delta = directional * (main * agreement)[:, None]
    if confidence > 0.05:
        delta -= (delta @ vibration)[:, None] * vibration
    delta_limit = 0.40 * abs(main) / max(length, 0.50)
    delta *= np.minimum(1, delta_limit / (np.linalg.norm(delta, axis=1) + 1e-8))[:, None]

    overlap = confidence * np.interp(sample, centers, _vibration_overlap(record, ridge))
    baseline_along = baseline @ vibration
    model, fit = _vibration_model(
        record, np.real(baseline_along * carrier) * gain, overlap
    )
    model_envelope = _demodulate(model, carrier, fs, 1.40)
    missing = envelope @ vibration - baseline_along - fit * model_envelope
    overlap *= 1 - 0.65 * fit
    relative = np.real(missing * main.conj())
    weight = (1 - overlap)**4 * agreement
    prediction = _smooth(weight * relative, 0.54, fs)
    support = _smooth(weight * abs(main)**2, 0.54, fs)
    ratio = prediction / (support + 0.003)
    limit = 0.42 / max(length, 0.36)
    ratio = np.clip(ratio, -limit, limit)
    correction = ratio * main
    clean = (1 - overlap)**3
    clean *= np.clip(1.5 - abs(missing) / (limit * strength + 0.025), 0, 1)
    correction += clean * (missing - correction)
    estimate = baseline + delta + correction[:, None] * vibration
    estimate = gain[:, None] * np.real(estimate * carrier[:, None])
    return estimate


class ActivityCombLoader:
    def __init__(self, records):
        self.records = tuple(records)

    def merge_horizontal(self):
        axis, frequency = _shared_parameters(self.records)
        return self.records, axis, frequency

    def reconstruct(self, merged):
        records, axis, frequency = merged
        result = np.stack([_recover(record, axis, frequency) for record in records])
        norm = np.linalg.norm(result, axis=-1, keepdims=True)
        return result * np.minimum(1, 2 / np.maximum(norm, 1e-12))
