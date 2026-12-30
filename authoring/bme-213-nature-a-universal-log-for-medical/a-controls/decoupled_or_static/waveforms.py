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


def estimate(samples):
    s,x,y = samples.T
    t = np.arange(len(s))
    v = np.isfinite(s)
    obs = bandpass(np.interp(t,t[v],s[v]))
    bank = np.vstack([x,y,x*x,y*y,x*y])
    design = bandpass(np.vstack([np.roll(bank,k,axis=1) for k in [0,3,6,9]]))
    return obs-np.linalg.solve(design@design.T+np.eye(len(design)),design@obs)@design
