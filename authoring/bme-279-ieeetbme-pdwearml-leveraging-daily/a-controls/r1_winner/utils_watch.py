"""Per-record, phase-preserving analysis of the wrist channels."""

from functools import lru_cache

import numpy as np
from scipy.fft import fft, fftfreq, ifft, next_fast_len
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, lfilter

from kernels import butter_bandpass


ANALYSIS_RATE = 50


def smooth(values, seconds):
    return gaussian_filter1d(values, seconds * ANALYSIS_RATE, axis=0,
                             mode="nearest")


@lru_cache(maxsize=2)
def _input_filter(fs):
    return butter_bandpass(0.3, 17, fs)


def _edge_weight(frequency, low, high, transition):
    rise = np.clip((frequency - low) / transition, 0, 1)
    fall = np.clip((high - frequency) / transition, 0, 1)
    return np.sin(np.pi / 2 * rise)**2 * np.sin(np.pi / 2 * fall)**2


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    fs = frequency
    samples = np.column_stack((x, y, z, ACCW2))
    b, a = _input_filter(fs)

    # The bandpass numerator is b[0] * (1-z^-1)^3 * (1+z^-1)^3.
    # Invert the causal part with zero history. The remaining binomial
    # filter is removed only in the frequency bands used for analysis.
    undone = lfilter(a / b[0], [1.0], samples, axis=0)
    for _ in range(3):
        undone = undone.cumsum(axis=0)
    undone /= 8
    # A centered binomial filter needs one and a half samples of lookahead.
    # Extend the record for the Fourier analysis, away from its real edges.
    padding = fs
    extended = np.pad(undone, ((padding, padding), (0, 0)), mode="reflect")
    size = next_fast_len(len(extended))
    f = fftfreq(size, 1 / fs)
    spectrum = fft(extended, size, axis=0)
    stride = fs // ANALYSIS_RATE
    sample_indices = padding + np.arange(0, len(samples), stride)
    inverse = np.zeros(size, dtype=complex)
    valid = (f > 0) & (f < 24)
    inverse[valid] = (2 * np.exp(3j * np.pi * f[valid] / fs)
                      / np.cos(np.pi * f[valid] / fs)**3)

    def band(low, high, transition):
        weights = inverse * _edge_weight(f, low, high, transition)
        return ifft(spectrum * weights[:, None], axis=0)[sample_indices]

    # Magnitude contributes to cadence detection only. All source mixing
    # and reconstruction use the measured XYZ axes.
    fundamental = band(3.69, 8.1, 0.60)[:, :3]
    _remove_cycle_locked(fundamental, band(0.28, 2.15, 0.20))
    high_band = band(14.5, 23, 1.6)[:, :3]
    return {
        "fs": fs,
        "size": len(samples),
        "fundamental": fundamental,
        "harmonic": band(7.5, 15.9, 0.9)[:, :3],
        "impact": np.sqrt(smooth(np.sum(abs(high_band)**2, axis=1), 0.08)),
    }


def _remove_cycle_locked(fundamental, movement):
    """Remove harmonics with a reproducible phase relative to a slow cycle."""
    n = len(movement)
    if n < 8 * ANALYSIS_RATE:
        return
    time = np.arange(n) / ANALYSIS_RATE
    size = next_fast_len(4 * n)
    taper = np.hanning(n)
    spectrum = np.abs(fft(movement * taper[:, None], size, axis=0))**2
    spectrum = spectrum[:int(1.8 * size / ANALYSIS_RATE)]
    power = spectrum / np.maximum(spectrum.max(axis=0), 0.01)
    candidates = []
    for channel in range(movement.shape[1]):
        peaks, _ = find_peaks(power[:, channel], height=0.12,
                              distance=max(1, int(0.14 * size / ANALYSIS_RATE)))
        candidates.extend((power[k, channel], k, channel) for k in peaks
                          if 0.52 <= k * ANALYSIS_RATE / size <= 1.73)
    used = []
    for _, index, channel in sorted(candidates, reverse=True):
        freq = index * ANALYSIS_RATE / size
        if any(abs(freq - prior) < 0.10 for prior in used):
            continue
        used.append(freq)
        oscillator = np.exp(2j * np.pi * freq * time)
        envelope = smooth(movement[:, channel] * oscillator.conj(), 0.75)
        phase = oscillator * np.exp(1j * np.angle(envelope))
        valid = abs(envelope) > 0.27 * np.median(abs(envelope))
        for order in range(max(2, int(2.9 / freq)), min(9, int(8 / freq) + 1)):
            carrier = phase**order
            demod = fundamental * carrier.conj()[:, None]
            segments = np.array([np.mean(demod[i:i+75], axis=0)
                                 for i in range(0, n-74, 75)])
            template = (np.median(segments.real, axis=0)
                        + 1j * np.median(segments.imag, axis=0))
            reference = np.linalg.norm(template)
            consistency = np.real(segments @ template.conj())
            repeatable = np.mean(consistency > 0.35 * reference**2)
            if reference > 0.055 and repeatable >= 0.79:
                local = smooth(demod, 1.5)
                amplitude = np.clip(np.real(local @ template.conj())
                                    / reference**2, 0.25, 1.65)
                fundamental -= (0.75 * carrier * amplitude * valid)[:, None] * template
        if len(used) == 5:
            break
