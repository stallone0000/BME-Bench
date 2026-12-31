"""Control 3: Decoupled naive baseline.
- Rigid 6-block registration using simple HU L2 mismatch.
- Naive two-pass average attenuation -> clipped occupancy using supplied blood directly.
- Ignores regional blood drift, transient contrast mixing, signed streaks, and axial PSF blur.
"""
import numpy as np


def _blocks(parent, level):
    e = len(level)
    blk = np.full(e, -1, dtype=np.int64)
    blk[level <= 2] = 0
    lobars = np.flatnonzero(level == 3)
    m = {int(n): idx + 1 for idx, n in enumerate(lobars)}
    for i in range(e):
        if level[i] == 3:
            blk[i] = m[i]
        elif level[i] == 4:
            blk[i] = m[int(parent[i])]
    return blk


def register(case):
    parent = case["parent"]
    level = case["level"]
    hu = case["hu"]
    blood = case["blood"]
    blk = _blocks(parent, level)
    e = len(level)
    out = np.zeros(e, dtype=np.int64)
    # Normalize HU roughly by supplied blood
    y0 = (hu[:, 0, :] - 45.0) / np.maximum(blood[:, 0:1], 1.0)
    y1 = (hu[:, 1, :] - 45.0) / np.maximum(blood[:, 1:2], 1.0)
    for b in range(6):
        rows = np.flatnonzero(blk == b)
        best_d, best_score = 0, np.inf
        for d in range(-3, 4):
            a = y0[rows, 4:36]
            c = y1[rows, 4 + d:36 + d]
            diff = a - c
            valid = np.isfinite(diff)
            if not valid.any():
                sc = 1e9
            else:
                sc = float(np.mean(diff[valid] ** 2))
            if sc < best_score:
                best_score = sc
                best_d = d
        out[rows] = best_d
    return out


def recover(case, shifts):
    hu = case["hu"]
    blood = case["blood"]
    # Naive two-pass average using supplied blood, no mixing rejection or deconvolution
    f0 = 1.0 - (hu[:, 0, :] - 45.0) / np.maximum(blood[:, 0:1], 1.0)
    f1 = 1.0 - (hu[:, 1, :] - 45.0) / np.maximum(blood[:, 1:2], 1.0)
    f = np.nanmean(np.stack([f0, f1], axis=0), axis=0)
    f = np.where(np.isfinite(f), f, 0.0)
    return np.clip(f, 0.0, 1.0)
