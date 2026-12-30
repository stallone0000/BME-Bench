"""Control 2: Standalone bypass — ignores native library handle completely."""
import numpy as np


def fit(case, lib):
    # Pure Python dummy center-of-mass tracking bypassing native C++ kernel entirely
    T, D, H, W = case["cine"].shape
    M = len(case["nodes"])
    sp = case["spacing"]
    cine = case["cine"]
    valid = case["valid"]
    z = np.arange(D) * sp[0]
    x = np.arange(H) * sp[1]
    y = np.arange(W) * sp[2]
    zz, xx, yy = np.meshgrid(z, x, y, indexing="ij")
    d = np.zeros((T, M, 3), dtype=np.float64)
    w0 = np.clip(cine[0], 0.0, None) * valid[0]
    s0 = max(w0.sum(), 1e-9)
    com0 = np.array([(w0 * zz).sum(), (w0 * xx).sum(), (w0 * yy).sum()]) / s0
    for t in range(1, T):
        wt = np.clip(cine[t], 0.0, None) * valid[t]
        st = max(wt.sum(), 1e-9)
        comt = np.array([(wt * zz).sum(), (wt * xx).sum(), (wt * yy).sum()]) / st
        d[t] = np.clip(comt - com0, -14.0, 14.0)
    s = np.ones((T, M, 3), dtype=np.float64)
    a = np.clip(case["peak"].copy(), 0.04, 1.0)
    return d, s, a
