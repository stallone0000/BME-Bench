"""Per-record, phase-preserving analysis of the wrist channels."""

from functools import lru_cache

import numpy as np
from scipy.fft import fft, fftfreq, ifft, next_fast_len
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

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
    with np.errstate(invalid="ignore"):
        record = _window_features(x, y, z, ACCW2, windowsize, overlapping, fs)
    samples = record['signal'][:, :3]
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

    # Fit the contact plane to the two overtones. Limit the leverage of
    # impulsive ringing using energy above the second harmonic.
    h = band(7.7, 15.2, .75)
    shocks = band(14.5, 23, 1.2)
    impact = np.sqrt(smooth(np.sum(abs(shocks)**2, axis=1), .07))
    reliability = 1 / (1 + (impact / max(.095, 1.65*np.median(impact)))**5)
    cov = smooth((h[:,:,None]*h[:,None,:].conj()).real * reliability[:,None,None], .24)
    eig, vec = np.linalg.eigh(cov)
    normal = vec[:,:,0]
    contrast = np.maximum(0, eig[:,1] - 2*eig[:,0])
    confidence = contrast/(contrast+.005)
    record.update(fund=band(3.59, 8.05, .55), high=h, normal=normal,
                  confidence=confidence, reliability=reliability)
    return record
