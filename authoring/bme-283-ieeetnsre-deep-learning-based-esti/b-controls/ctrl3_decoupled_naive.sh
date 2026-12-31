#!/usr/bin/env bash
# Control 3: Decoupled / naive (linear beacon interpolation + affine prior calibration, ignoring biomechanical coupling)
python3 - <<'PY'
import pathlib

f = pathlib.Path("/workspace/frames.py")
f_raw = f.read_text()
prefix_f = f_raw[:f_raw.rfind("def synchronize(")]
new_f = prefix_f + '''def synchronize(x, stamps, lab, forces):
    """Naive linear interpolation of beacons with clipping."""
    n = len(x)
    idx = np.arange(n, dtype=float)
    out = np.zeros((n, 2), dtype=float)
    for j in range(2):
        ok = np.isfinite(stamps[:, j])
        if ok.sum() < 2:
            out[:, j] = idx
            continue
        off = np.interp(idx, idx[ok], stamps[ok, j] - idx[ok])
        off = np.clip(off, -24.5, 24.5)
        t = idx + off
        dt = np.clip(np.diff(t), 0.76, 1.24)
        t = np.concatenate([[t[0]], t[0] + np.cumsum(dt)])
        out[:, j] = np.clip(t, idx - 24.9, idx + 24.9)
    return out
'''
f.write_text(new_f)

g = pathlib.Path("/workspace/gait.py")
g_raw = g.read_text()
prefix_g = g_raw[:g_raw.rfind("def reconstruct(")]
new_g = prefix_g + '''def reconstruct(aligned, prior, lab, forces, lab_prior):
    """Naive affine recalibration of prior without IMU biomechanics."""
    X_l = np.column_stack([np.ones(len(lab_prior)), lab_prior])
    X_f = np.column_stack([np.ones(len(prior)), prior])
    W = np.linalg.lstsq(X_l, forces, rcond=None)[0]
    P = np.maximum(X_f @ W, 0.0)
    s = P.sum(axis=1)
    lo = s < 0.46
    if np.any(lo):
        P[lo] += ((0.46 - s[lo]) / 2.0)[:, None]
    hi = s > 1.64
    if np.any(hi):
        P[hi] *= (1.64 / s[hi])[:, None]
    return P - prior
'''
g.write_text(new_g)
PY
