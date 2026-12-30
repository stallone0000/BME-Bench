"""Systolic fiducials for the overlay."""
import numpy as np
from scipy.signal import find_peaks
from waveforms import FS


def detect(sig):
    """Return integer sample indices of systolic peaks in the scoring interval."""
    z = (sig-sig.mean())/sig.std()
    p = find_peaks(z,distance=33,prominence=.4)[0]
    return p[(p>=150)&(p<2850)]
