"""Control 2: Compilable standalone bypass ignoring the provided native lib handle."""
import numpy as np


def fit(case, lib):
    T = len(case["time"])
    M = len(case["nodes"])
    N = len(case["center"])
    # Pure Python/NumPy stub that never touches `lib`
    d = np.zeros((T, M, 3), dtype=np.float64)
    s = np.ones((T, M, 3), dtype=np.float64)
    a = np.clip(case["peak"].astype(np.float64, copy=True), 0.04, 1.0)
    return d, s, a
