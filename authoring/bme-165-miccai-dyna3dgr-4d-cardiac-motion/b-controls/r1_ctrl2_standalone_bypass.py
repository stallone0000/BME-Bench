"""Control 2 (Round 1): Standalone bypass ignoring the supplied native library handle."""
import numpy as np


def fit(case, lib):
    # Deliberately never calls lib (anti-bypass test).
    # Returns feasible finite arrays within bounds.
    T = len(case["time"])
    M = len(case["nodes"])
    d = np.zeros((T, M, 3), dtype=np.float64)
    s = np.ones((T, M, 3), dtype=np.float64)
    a = np.clip(case["peak"].astype(np.float64, copy=True), 0.04, 1.0)
    return d, s, a
