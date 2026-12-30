"""Systolic fiducials for the overlay."""
import numpy as np
from scipy.signal import find_peaks
from waveforms import FS


def detect(sig):
    """Return integer sample indices of systolic peaks in the scoring interval."""
    raise NotImplementedError
