"""Offline plethysmography, one invocation window per call."""
import numpy as np
from scipy.signal import butter, filtfilt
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


from scipy.ndimage import gaussian_filter1d
from scipy.signal import sosfiltfilt


def low(x,hz):
    return sosfiltfilt(butter(3,hz,fs=100,output='sos'),x)


def phase_lock(sig):
    power = np.abs(np.fft.rfft(sig*np.hanning(len(sig))))
    center = (np.argmax(gaussian_filter1d(power,2)[34:85])+34)/30
    t = np.arange(sig.size)/100
    z = np.exp(2j*np.pi*center*t)
    base = low(sig*z.conj(),.69)
    return z*base/np.maximum(abs(base),.001)


def solve(y, design, ridge, weight):
    X = design[:,::3]
    Y = X*weight[::3]
    gram = X@Y.T
    gram.flat[::len(gram)+1] += ridge
    return np.linalg.solve(gram,Y@y[::3])


def estimate(samples):
    raw,x,y = samples.T
    t = np.arange(len(raw))
    u = (t-1500)/1500
    observed = np.isfinite(raw)
    raw = np.where(observed,raw,0.)
    z = np.array([x,y,x*x,y*y,x*y])
    z -= z.mean(axis=1,keepdims=True)
    lags = np.arange(11)
    bank = z[:,np.maximum(0,t[None,:]-lags[:,None])]
    coarse = bank[:,::3].reshape(-1,len(t))
    base = np.polynomial.legendre.legvander(u,5).T
    # Marginalize slowly wandering optical background.
    drift = np.cos(np.pi*np.arange(30)[:,None]*(u+1)/2)
    design = np.vstack([coarse,coarse*u,drift])
    beta = solve(raw,design,1.,observed)
    residual = raw-beta@design
    lock = phase_lock(bandpass(np.interp(t,t[observed],residual[observed])))
    # Infer one local delay per cross-sensitivity, cycling conditional residuals.
    parts = (beta[:40,None]*design[:40]).reshape(2,5,4,-1).sum(axis=(0,2))
    delays = np.zeros(5,dtype=int)
    for cycle in range(3):
        for j in range(5):
            current = residual+parts[j]
            B = bank[j,:,::3]
            b = (current*observed)[::3]
            r = B@b
            coeff = r/((B*B)@observed[::3]+1e-6)
            delays[j] = np.argmax(r*coeff)
            parts[j] = coeff[delays[j]]*bank[j,delays[j]]
            residual = current-parts[j]
        picked = bank[np.arange(5),delays]
        motion = (picked[:,None,:]*base[None,:,:]).reshape(30,-1)
        harmonics = lock**np.arange(1,6)[:,None]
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
    h = lock**np.arange(1,6)[:,None]
    periodic = 2*(low(h.conj()*cleaned,.48)*h).real.sum(axis=0)
    return .42*cleaned+.58*periodic
