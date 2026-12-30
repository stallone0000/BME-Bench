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
        raise NotImplementedError


def link(log):
    """Return four lists of record IDs, in archive order."""
    raise NotImplementedError
