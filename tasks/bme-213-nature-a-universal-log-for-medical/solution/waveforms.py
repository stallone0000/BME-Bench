"""Offline plethysmography, one invocation window per call."""
import numpy as np
from scipy.signal import butter, filtfilt, sosfiltfilt
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

# These small dense solves cost more to dispatch than to run serially.
_local_blas = threadpool_limits(limits=1, user_api="blas")
FS = 100
WINDOW_ROWS = 30


def bandpass(sig: np.ndarray, lo: float = 0.5, hi: float = 8.0, fs: int = FS, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter (0.5-8 Hz)."""
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


class PPGRecording:
    def __init__(self, samples):
        self.samples = samples

    def recover(self):
        """Return the recovered band-limited trace on the original clock."""
        return estimate(self.samples)


def link(log):
    import pandas as pd
    from audit import strata
    last = log.sort_values("revision").drop_duplicates(["event", "field"], keep="last")
    header = last[last.field == "open"].set_index("event")
    review = last[last.field == "review"].set_index("event")
    header["alert_dt"] = pd.to_datetime(header.second, unit="s", utc=True)
    header["current_ablett"] = review.grade
    header["possible_reason"] = review.reason
    return strata(header)


_lowpass = {f: butter(3, f, fs=FS, output="sos") for f in (.48, .69)}
_t = np.arange(FS * WINDOW_ROWS)
_gain = np.polynomial.legendre.legvander(2 * _t / len(_t) - 1, 5).T
_history = np.maximum(0, _t[None, :] - np.arange(11)[:, None])
# At 68 bpm the seventh harmonic still lies inside the passband.
_orders = np.arange(1, 8)[:, None]
_bins = np.arange(34, 84)
_taper = np.hanning(len(_t))
# Suppress demodulator edge transients when feeding detail back into the fit.
_feedback = np.clip(np.minimum(_t, _t[::-1]) / FS, 0, 1)


def low(x, hz):
    return sosfiltfilt(_lowpass[hz], x)


def phase_lock(sig):
    # A pronounced reflection can make the second harmonic stronger
    # than the fundamental. Count support at both frequencies.
    spectrum = gaussian_filter1d(abs(np.fft.rfft(sig * _taper)), 2)
    score = spectrum[_bins] + .6 * spectrum[2 * _bins]
    center = _bins[np.argmax(score)] / WINDOW_ROWS
    z = np.exp(2j * np.pi * center * _t / FS)
    base = low(sig * z.conj(), .69)
    magnitude = np.abs(base)
    floor = max(float(magnitude.max()) * 1e-6, 1e-12)
    return z * base / np.maximum(magnitude, floor)


def fit(design, target):
    gram = design @ design.T
    gram.flat[::len(gram) + 1] += 1e-6
    return np.linalg.solve(gram, design @ target)


def curvature(trace):
    # Differentiate twice after binomial smoothing to suppress both
    # slow physiological drift and the highest-frequency readout noise.
    return trace[..., :-4] + trace[..., 4:] - 2 * trace[..., 2:-2]


def refine_delays(candidates, target, delays):
    """Rescore difficult lags allowing the other gains to move jointly."""
    channels, lags, modes, n = candidates.shape
    bank = candidates.reshape(-1, n)
    gram = bank @ bank.T
    gram.flat[::len(gram) + 1] += 1e-6
    rhs = bank @ target
    indices = np.arange(len(bank)).reshape(channels, lags, modes)
    for _ in range(3):
        previous = delays.copy()
        for j in range(channels):
            # Each trial includes all five responses at their current lags.
            trial = np.tile(indices[np.arange(channels), delays], (lags, 1, 1))
            trial[:, j] = indices[j]
            rows = trial.reshape(lags, -1)
            systems = gram[rows[:, :, None], rows[:, None, :]]
            b = rhs[rows]
            coeff = np.linalg.solve(systems, b[..., None])[..., 0]
            delays[j] = np.argmax(np.sum(b * coeff, axis=1))
        if np.array_equal(delays, previous):
            break


def motion_design(raw, x, y, observed):
    channels = np.array([x, y, x * x, y * y, x * y])
    channels -= channels.mean(axis=1, keepdims=True)
    bank = channels[:, _history]
    valid = np.lib.stride_tricks.sliding_window_view(observed, 5).all(axis=1)
    target = curvature(raw) * valid
    # At the delay search scale gains are nearly constant over the
    # differentiation stencil. Score all lags with time-varying gains.
    slopes = curvature(bank)[:, :, ::2] * valid[::2]
    candidates = slopes[:, :, None, :] * _gain[:, 2:-2:2]
    grams = candidates @ candidates.swapaxes(-1, -2)
    grams += 1e-6 * np.eye(len(_gain))
    parts = np.zeros((len(bank), len(target[::2])))
    residual = target[::2]
    delays = np.full(len(bank), -1)
    for _ in range(6):
        previous = delays.copy()
        for j in range(len(bank)):
            current = residual + parts[j]
            rhs = candidates[j] @ current
            coeff = np.linalg.solve(grams[j], rhs[..., None])[..., 0]
            # Reduction in penalized residual energy at each optimum.
            d = np.argmax(np.sum(rhs * coeff, axis=1))
            delays[j] = d
            parts[j] = coeff[d] @ candidates[j, d]
            residual = current - parts[j]
        if np.array_equal(delays, previous):
            break
        chosen = candidates[np.arange(len(bank)), delays]
        beta = fit(chosen.reshape(-1, chosen.shape[-1]), target[::2])
        parts = np.einsum('ij,ijk->ik', beta.reshape(len(bank), -1), chosen)
        residual = target[::2] - parts.sum(axis=0)

    # A large residual can mean correlated axes captured one another's lag.
    if np.linalg.norm(residual) > .2 * np.linalg.norm(target[::2]):
        refine_delays(candidates, target[::2], delays)

    # Differentiate the complete products for the full-resolution joint fit.
    picked = bank[np.arange(len(bank)), delays]
    motion = (picked[:, None, :] * _gain).reshape(-1, len(raw))
    return motion, curvature(motion) * valid, target


def estimate(samples):
    raw, x, y = samples.T
    observed = np.isfinite(raw)
    raw = np.where(observed, raw, 0.)
    raw /= np.max(np.abs(raw))
    motion, design, target = motion_design(raw, x, y, observed)
    corrected = raw - fit(design, target) @ motion
    filled = np.interp(_t, _t[observed], corrected[observed])
    cleaned = bandpass(filled)
    for _ in range(2):
        h = phase_lock(cleaned) ** _orders
        # Estimate local pulse detail at gaps on the native clock.
        periodic = 2 * (low(h.conj() * cleaned, .48) * h).real.sum(axis=0)
        # Refit after removing the coherent pulse so that contact modes
        # overlapping its harmonics do not absorb the pulse itself.
        corrected = raw - fit(design, target - curvature(_feedback * periodic)) @ motion
        diff = corrected - periodic
        filled = periodic + np.interp(_t, _t[observed], diff[observed])
        cleaned = bandpass(filled)
    recovered = .65 * cleaned + .35 * periodic
    return recovered / recovered.std()
