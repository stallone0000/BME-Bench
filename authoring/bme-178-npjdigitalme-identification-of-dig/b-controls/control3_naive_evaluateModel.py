"""Control 3: decoupled/naive robust NLS ignoring clock offsets, modes, motion, and paired shifts."""
import numpy as np
from scipy.optimize import least_squares
from engine import MODS, optParams, simulate

def _interp(y_b1, coords):
    idx = np.clip(coords - 1.0, 0.0, 95.0)
    lo = np.floor(idx).astype(np.int64)
    hi = np.ceil(idx).astype(np.int64)
    w = idx - lo
    out = np.empty((12, 24), dtype=np.float64)
    for c in range(12):
        out[c] = (1.0 - w[c]) * y_b1[lo[c], c] + w[c] * y_b1[hi[c], c]
    return out

def fit(case):
    base = case["base"]
    init = case["init"]
    times = case["time"]
    val = case["value"]
    sig = case["sigma"]
    mask = np.isfinite(val)

    def resid(z):
        try:
            p = optParams(base, z)
            _, y = simulate(p, init)
        except Exception:
            return np.full(int(mask.sum()), 1e3)
        pred = _interp(y, times)
        return ((pred - val) / sig[:, None])[mask]

    res = least_squares(
        resid,
        np.zeros(len(MODS)),
        bounds=(-0.30, 0.30),
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=18,
        diff_step=1e-3,
    )
    return np.clip(res.x, -0.30, 0.30)
