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
from scipy.signal import sosfiltfilt, hilbert


def low(x,hz):
    return sosfiltfilt(butter(3,hz,fs=100,output='sos'),x)


def motion_bank(x,y):
    z = np.array([x,y,x*x,y*y,x*y])
    z -= z.mean(axis=1, keepdims=True)
    lags = np.concatenate([z[:,np.maximum(0,np.arange(x.size)-j)] for j in (0,3,6,9)])
    time = np.linspace(-1,1,x.size)
    bank = np.vstack([lags,lags*time,lags*(time**2-1/3)])
    return bandpass(bank)


def model(y,bank,prior):
    X = bank[:,100:-100:4]
    b = y[100:-100:4]
    a = X@X.T
    a.flat[::len(a)+1] += prior
    return np.linalg.solve(a,X@b)@bank


def phase_lock(sig):
    power = np.abs(np.fft.rfft(sig*np.hanning(len(sig))))
    center = (np.argmax(gaussian_filter1d(power,2)[34:85])+34)/30
    t = np.arange(sig.size)/100
    z = np.exp(2j*np.pi*center*t)
    base = low(sig*z.conj(),.69)
    return z*base/np.maximum(abs(base), max(float(np.max(abs(base)))*1e-6, 1e-12))


def estimate(samples):
    raw,x,y = samples.T
    valid = np.flatnonzero(np.isfinite(raw))
    obs = bandpass(np.interp(np.arange(len(raw)),valid,raw[valid]))
    bank = motion_bank(x,y)
    prior = np.repeat([.7,1.5,5.],20)
    initial = obs-model(obs,bank,prior)
    lock = phase_lock(initial)
    time = np.linspace(-1,1,len(raw))
    def harmonics(lock):
        h = lock**np.arange(1,8)[:,None]
        h = np.vstack([h.real,h.imag])
        return np.vstack([h,h*time,h*np.sin(2*np.pi*time),h*np.cos(2*np.pi*time)])
    for _ in range(2):
        heart = harmonics(lock)
        combined = np.vstack([bank,heart])
        # Solve jointly, retain only the optical residual.
        X = combined[:,100:-100:4]
        gram = X@X.T
        gram.flat[::len(gram)+1] += np.r_[prior,np.full(len(heart),3)]
        beta = np.linalg.solve(gram,X@obs[100:-100:4])
        cleaned = obs-beta[:len(bank)]@bank
        lock = phase_lock(cleaned)
    # Recover periodic detail while retaining beat-to-beat modulation.
    h = lock**np.arange(1,8)[:,None]
    amp = low(h.conj()*cleaned,.47)
    periodic = 2*(amp*h).real.sum(axis=0)
    recovered = .48*cleaned+.52*periodic
    return recovered / recovered.std()
