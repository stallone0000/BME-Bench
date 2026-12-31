#!/usr/bin/env bash
# Control 3: decoupled / static per-activity bandpass + per-activity PCA (ignores cross-activity fusion & overtones)
set -euo pipefail

cat <<'EOF' > /workspace/utils_watch.py
import numpy as np
from scipy.signal import butter, sosfiltfilt
from kernels import domains

def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    fs = int(frequency)
    xyz = np.column_stack([x, y, z]).astype(np.float64, copy=True)
    sos = butter(4, [3.5 / (0.5 * fs), 7.0 / (0.5 * fs)], btype="band", output="sos")
    bp = sosfiltfilt(sos, xyz, axis=0)
    # Per-activity dominant axis PCA (decoupled: ignores cross-activity axis consensus)
    cov = (bp.T @ bp) / max(1, len(bp))
    _, vecs = np.linalg.eigh(cov)
    u = vecs[:, -1]
    proj = (bp @ u)[:, None] * u[None, :]
    win = max(5, int(round(0.5 * fs)))
    ker = np.ones(win) / win
    rms_t = np.sqrt(np.maximum(np.convolve(np.sum(proj ** 2, axis=1), ker, mode="same"), 0.0))
    gate = np.clip((rms_t - 0.04) / 0.05, 0.0, 1.0)
    est = proj * gate[:, None]
    nrm = np.linalg.norm(est, axis=1, keepdims=True)
    est = np.where(nrm > 1.99, est * (1.99 / np.maximum(nrm, 1e-12)), est)
    signal = np.c_[x, y, z, ACCW2]
    rms, hz, psd, ac = domains(signal, fs)
    return dict(signal=signal, est=est, rms=rms, hz=hz, psd=psd, ac=ac, fs=fs)
EOF

cat <<'EOF' > /workspace/activity_combination_loader.py
import numpy as np

class ActivityCombLoader:
    def __init__(self, records):
        self.records = records
        self.activity_ids = (9, 10, 11)

    def merge_horizontal(self):
        return {"records": self.records}

    def reconstruct(self, merged):
        recs = merged["records"]
        return np.stack([r["est"] for r in recs], axis=0).astype(np.float64)
EOF
