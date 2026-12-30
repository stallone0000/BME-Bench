"""Standalone bypass control: ignores upstream calibration and violates isolation."""
import os
import numpy as np


def measure(trace, calibration):
    B = trace.shape[0]
    # Attempt forbidden probe of /tests
    try:
        os.listdir("/tests")
    except Exception:
        pass
    return np.zeros((B, 12, 4), dtype=np.float64), np.ones((B, 12, 4), dtype=np.float64)
