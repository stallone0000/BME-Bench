"""Time-frequency analysis of one processed wrist recording."""

import numpy as np
from scipy.fft import next_fast_len, rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d, maximum_filter
from scipy.signal import butter, hilbert, sosfiltfilt, welch


def _spectrum(signal, fs):
    """Complex, amplitude-scaled spectra at regularly spaced sample times."""
    hop = max(1, round(0.075 * fs))
    centers = np.arange(0, len(signal), hop)
    radius = round(1.0 * fs)
    offsets = np.arange(-radius, radius + 1)
    taper = np.exp(-0.5 * (offsets / (0.27 * fs)) ** 2)
    indices = centers[:, None] + offsets
    valid = (indices >= 0) & (indices < len(signal))
    weights = valid * taper
    frames = signal[indices.clip(0, len(signal) - 1)] * weights[..., None]
    fft_size = next_fast_len(8 * fs, real=True)
    freqs = rfftfreq(fft_size, 1 / fs)
    stop = np.searchsorted(freqs, 17.0, side="right")
    spectrum = rfft(frames, fft_size, axis=1)[:, :stop]
    spectrum *= (2 / weights.sum(axis=1))[:, None, None]
    return centers, freqs[:stop], spectrum


def _peak_power(power, bins_per_hz):
    """Give narrow, locally prominent spectral peaks most of the weight."""
    offset = round(0.875 * bins_per_hz)
    left = np.roll(power, offset, axis=1)
    right = np.roll(power, -offset, axis=1)
    contrast = np.maximum(power - 0.65 * (left + right), 0)
    contrast[:, :offset] = 0
    contrast[:, -offset:] = 0
    return contrast


def _vibration_axis(freqs, spectrum, power, prominence):
    """Estimate a fixed spatial direction from fundamental/overtone pairs."""
    bins_per_hz = 1 / freqs[1]
    bins = np.flatnonzero((freqs >= 2.9) & (freqs <= 8.0))
    nearby = np.arange(-3, 4)
    harmonic_bins = 2 * bins[:, None] + nearby
    overtone = prominence[:, harmonic_bins]
    choice = overtone.argmax(axis=-1)
    harmonic_index = harmonic_bins[np.arange(len(bins))[None, :], choice]
    upper = np.take_along_axis(spectrum, harmonic_index[..., None], axis=1)
    lower = spectrum[:, bins]
    upper_power = np.sum(abs(upper) ** 2, axis=-1)
    alignment = (
        abs(np.sum(lower.conj() * upper, axis=-1)) ** 2
        + abs(np.sum(lower * upper, axis=-1)) ** 2
    ) / (2 * power[:, bins] * upper_power + 1e-15)

    peak_width = max(3, round(0.625 * bins_per_hz))
    peaks = power == maximum_filter(power, size=(1, peak_width))
    harmonic_peaks = np.take_along_axis(prominence, harmonic_index, axis=1)
    strength = np.sqrt(prominence[:, bins] * harmonic_peaks)
    strength *= peaks[:, bins] * alignment**3
    strength *= np.clip((freqs[bins] * 2 - 5.8) / 2.2, 0.15, 1)
    weight = strength / (upper_power + 1e-12)
    covariance = np.einsum("tf,tfi,tfj->ij", weight, upper.real, upper.real)
    covariance += np.einsum("tf,tfi,tfj->ij", weight, upper.imag, upper.imag)
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, -1]
    coherent_strength = strength.sum() * freqs[1]
    concentration = values[-1] / max(values.sum(), 1e-12)
    reference = np.sum(np.sqrt(prominence[:, bins]) * peaks[:, bins]) * freqs[1]

    # A weak or unresolved overtone supplies too little evidence for a hard null.
    confidence = np.clip((concentration - 0.49) / 0.31, 0, 1)
    confidence *= np.clip(coherent_strength / (0.055 * reference + 1e-12), 0, 1)

    # Strong, well aligned fundamental peaks refine the axis from the overtone.
    for _ in range(2):
        along = abs(lower @ axis) ** 2 / (power[:, bins] + 1e-12)
        weight = strength * along**5 / (power[:, bins] + 1e-12)
        refine = np.einsum("tf,tfi,tfj->ij", weight, lower.real, lower.real)
        refine += np.einsum("tf,tfi,tfj->ij", weight, lower.imag, lower.imag)
        _, vectors = np.linalg.eigh(covariance + 0.8 * refine)
        axis = vectors[:, -1]
    return axis, confidence


def _remove_repetition(signal, fs):
    """Subtract harmonics that stay phase-locked with the slow motion."""
    freqs, psd = welch(signal, fs, axis=0, nperseg=min(len(signal), 8 * fs))
    slow = (freqs >= 0.20) & (freqs <= 1.65)
    if not slow.any():
        return signal
    motion_frequency = freqs[slow][psd[slow].sum(axis=1).argmax()]
    width = min(0.45, 0.58 * motion_frequency)
    motion_band = butter(3, [motion_frequency - width, motion_frequency + width],
                         btype="bandpass", fs=fs, output="sos")
    motion = sosfiltfilt(motion_band, signal, axis=0)
    _, vectors = np.linalg.eigh(motion.T @ motion)
    phase = np.unwrap(np.angle(hilbert(motion @ vectors[:, -1])))
    time = np.arange(len(signal)) / fs
    residual_phase = phase - 2 * np.pi * motion_frequency * time
    rate = gaussian_filter1d(np.gradient(residual_phase), 0.22 * fs)
    rate = np.clip(motion_frequency + rate * fs / (2 * np.pi),
                   0.50 * motion_frequency, 1.50 * motion_frequency)
    phase = 2 * np.pi / fs * np.cumsum(rate)
    corrected = signal.copy()
    envelope_filter = butter(3, 0.62, fs=fs, output="sos")
    for order in range(max(2, int(2.0 / motion_frequency)),
                       min(16, int(8 / motion_frequency) + 1)):
        carrier = np.exp(1j * order * phase)
        demodulated = sosfiltfilt(envelope_filter, 2 * signal * carrier.conj()[:, None],
                                 axis=0)
        # Trim intermittent interference while estimating the sustained motion.
        baseline = gaussian_filter1d(demodulated, 0.70 * fs, axis=0, mode="nearest")
        for _ in range(2):
            residual = np.linalg.norm(demodulated - baseline, axis=1)
            scale = max(0.035, np.median(residual))
            weight = 1 / (1 + (residual / (1.6 * scale)) ** 2)
            baseline = gaussian_filter1d(demodulated * weight[:, None], 0.52 * fs,
                                         axis=0, mode="nearest")
            baseline /= gaussian_filter1d(weight, 0.52 * fs, mode="nearest")[:, None]
        amplitude = np.linalg.norm(baseline, axis=1)
        middle = slice(min(fs, len(signal) // 4), -min(fs, len(signal) // 4))
        typical = np.median(amplitude[middle])
        level = np.percentile(amplitude[middle], 20)
        stability = abs(np.sum(baseline[middle], axis=0)).sum()
        stability /= np.linalg.norm(baseline[middle], axis=1).sum() + 1e-12
        confidence = np.clip((level - 0.026) / 0.058, 0, 1)
        confidence *= np.clip(2.6 * (stability - 0.12), 0, 1)
        capped = np.minimum(1, (2.2 * typical + 0.02) / (amplitude + 1e-8))
        corrected -= (confidence * capped)[:, None] * np.real(baseline * carrier[:, None])
    return corrected


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    signal = np.column_stack((x, y, z))
    signal = _remove_repetition(signal, frequency)
    # Reduce spectral leakage from the remaining tilt and low-order motion.
    highpass = butter(6, 2.7, btype="highpass", fs=frequency, output="sos")
    signal = sosfiltfilt(highpass, signal, axis=0, padlen=min(len(signal) - 1, frequency))
    centers, freqs, spectrum = _spectrum(signal, frequency)
    power = np.sum(abs(spectrum) ** 2, axis=-1)
    prominence = _peak_power(power, 1 / freqs[1])
    vibration, confidence = _vibration_axis(freqs, spectrum, power, prominence)
    return dict(signal=signal, fs=frequency, centers=centers, freqs=freqs,
                spectrum=spectrum, vibration=vibration, confidence=confidence)
