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


def solve(y, design, ridge, weight):
    X = design[:,::3]
    Y = X*weight[::3]
    gram = X@Y.T
    gram.flat[::len(gram)+1] += ridge
    return np.linalg.solve(gram,Y@y[::3])


def estimate(samples):
    raw,x,y = samples.T
    t,u = _t,_u
    observed = np.isfinite(raw)
    # Work in relative units even for very small or large optical gains.
    raw = np.where(observed, raw, 0.)
    raw /= np.max(np.abs(raw))
    z = np.array([x,y,x*x,y*y,x*y])
    z -= z.mean(axis=1,keepdims=True)
    bank = z[:,_history]
    coarse = bank[:,::3].reshape(-1,len(t))
    base = _gain
    # Marginalize slowly wandering optical background.
    drift = _drift
    design = np.vstack([coarse,coarse*u,drift])
    beta = solve(raw,design,1.,observed)
    residual = raw-beta@design
    lock = phase_lock(bandpass(np.interp(t,t[observed],residual[observed])))
    # Infer one local delay per cross-sensitivity, cycling conditional residuals.
    parts = (beta[:40,None]*design[:40]).reshape(2,5,4,-1).sum(axis=(0,2))
    # Each delay has its own signed gain curve. Cache the masked Gram
    # matrices across sweeps, but fit to the updated partial residual.
    candidates = bank[:, :, None, ::3] * base[:, ::3]
    candidates *= observed[::3]
    grams = candidates @ candidates.swapaxes(-1, -2)
    grams += 1e-6 * np.eye(len(base))
    delays = np.zeros(len(bank), dtype=int)
    for cycle in range(3):
        for j in range(len(bank)):
            current = residual + parts[j]
            rhs = candidates[j] @ current[::3]
            coeff = np.linalg.solve(grams[j], rhs[..., None])[..., 0]
            # Reduction in penalized residual energy at each optimum.
            d = np.argmax(np.sum(rhs * coeff, axis=1))
            delays[j] = d
            parts[j] = bank[j, d] * (coeff[d] @ base)
            residual = current - parts[j]
        picked = bank[np.arange(len(bank)), delays]
        motion = (picked[:,None,:]*base[None,:,:]).reshape(30,-1)
        harmonics = lock ** _orders
        h = np.vstack([harmonics.real,harmonics.imag])
        heart = np.vstack([h,h*u,h*np.cos(np.pi*u),h*np.sin(np.pi*u)])
        design = np.vstack([motion,drift,heart])
        beta = solve(raw,design,.16,observed)
        parts = (beta[:30,None]*motion).reshape(5,6,-1).sum(axis=1)
        residual = raw-beta@design
        corrected = raw-beta[:60]@design[:60]
        filled = np.where(observed,corrected,beta[60:]@heart)
        cleaned = bandpass(filled)
        lock = phase_lock(cleaned)
    h = lock ** _orders
    periodic = 2*(low(h.conj()*cleaned,.48)*h).real.sum(axis=0)
    recovered = .42 * cleaned + .58 * periodic
    return recovered / recovered.std()
