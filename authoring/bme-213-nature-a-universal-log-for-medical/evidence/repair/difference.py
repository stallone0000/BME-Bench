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
    last = log.sort_values('revision').drop_duplicates(['event','field'],keep='last')
    header = last[last.field=='open'].set_index('event')
    review = last[last.field=='review'].set_index('event')
    header['alert_dt'] = pd.to_datetime(header.second,unit='s',utc=True)
    header['current_ablett'] = review.grade
    header['possible_reason'] = review.reason
    return strata(header)


_lowpass = {f: butter(3,f,fs=100,output="sos") for f in (.48,.69)}
_t = np.arange(FS*WINDOW_ROWS)
_u = (_t-1500)/1500
_gain = np.polynomial.legendre.legvander(_u,5).T
_drift = np.cos(np.pi*np.arange(30)[:,None]*(_u+1)/2)
_orders = np.arange(1, 8)[:, None]
_history = np.maximum(0,_t[None,:]-np.arange(11)[:,None])


def low(x,hz):
    return sosfiltfilt(_lowpass[hz],x)


def phase_lock(sig):
    power = np.abs(np.fft.rfft(sig*np.hanning(len(sig))))
    center = (np.argmax(gaussian_filter1d(power,2)[34:85])+34)/30
    t = np.arange(sig.size)/100
    z = np.exp(2j*np.pi*center*t)
    base = low(sig*z.conj(),.69)
    magnitude = np.abs(base)
    floor = max(float(magnitude.max()) * 1e-6, 1e-12)
    return z * base / np.maximum(magnitude, floor)


def fit(design, target):
    gram = design @ design.T
    gram.flat[::len(gram)+1] += 1e-6
    return np.linalg.solve(gram, design @ target)


def curvature(trace):
    # Differentiate twice after binomial smoothing to suppress both
    # slow physiological drift and the highest-frequency readout noise.
    return trace[..., :-4] + trace[..., 4:] - 2 * trace[..., 2:-2]


def contact(raw, x, y, observed):
    channels = np.array([x, y, x*x, y*y, x*y])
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

    # Differentiate the complete products for the full-resolution joint fit.
    picked = bank[np.arange(len(bank)), delays]
    motion = (picked[:, None, :] * _gain).reshape(-1, len(raw))
    beta = fit(curvature(motion) * valid, target)
    return raw - beta @ motion


def estimate(samples):
    raw, x, y = samples.T
    observed = np.isfinite(raw)
    raw = np.where(observed, raw, 0.)
    raw /= np.max(np.abs(raw))
    corrected = contact(raw, x, y, observed)
    filled = np.interp(_t, _t[observed], corrected[observed])
    cleaned = bandpass(filled)
    for _ in range(2):
        h = phase_lock(cleaned) ** _orders
        # Estimate local pulse detail at gaps on the native clock.
        periodic = 2 * (low(h.conj() * cleaned, .48) * h).real.sum(axis=0)
        diff = corrected - periodic
        filled = periodic + np.interp(_t, _t[observed], diff[observed])
        cleaned = bandpass(filled)
    recovered = .65 * cleaned + .35 * periodic
    return recovered / recovered.std()
