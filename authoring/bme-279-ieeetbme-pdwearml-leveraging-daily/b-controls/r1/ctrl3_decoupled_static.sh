#!/usr/bin/env bash
set -euo pipefail
# Control 3: decoupled per-activity bandpass + static PCA + RMS gating (no cross-activity fusion, no overtone vibration removal)
cat > /workspace/utils_watch.py <<'PY'
import numpy as np
from scipy.signal import butter, sosfiltfilt

def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    fs = int(frequency)
    xyz = np.column_stack((x, y, z)).astype(np.float64, copy=True)
    sos = butter(4, [4.3 / (0.5 * fs), 6.3 / (0.5 * fs)], btype="band", output="sos")
    bp = sosfiltfilt(sos, xyz, axis=0)
    # Static single-activity principal axis
    cov = (bp.T @ bp) / max(len(bp), 1)
    vals, vecs = np.linalg.eigh(cov)
    u = vecs[:, -1]
    proj = (bp @ u)[:, None] * u[None, :]
    # Simple RMS envelope gating
    win = max(1, int(0.4 * fs))
    ker = np.ones(win, dtype=np.float64) / win
    env = np.sqrt(np.convolve(np.sum(proj * proj, axis=1), ker, mode="same"))
    gate = 1.0 / (1.0 + np.exp(-18.0 * (env - 0.14)))
    est = proj * gate[:, None]
    return {"est": est, "fs": fs}
PY

cat > /workspace/activity_combination_loader.py <<'PY'
import numpy as np

class ActivityCombLoader:
    def __init__(self, records):
        self.records = records

    def merge_horizontal(self):
        return np.stack([r["est"] for r in self.records], axis=0)

    def reconstruct(self, merged):
        out = np.asarray(merged, dtype=np.float64)
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        return np.where(norms > 2.0, out * (2.0 / np.maximum(norms, 1e-12)), out)
PY
exec /tests/test.sh
