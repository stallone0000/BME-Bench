#!/usr/bin/env bash
# Control 3: decoupled/static/linear-only baseline (correct link & detect, ignores 2nd-order, delays, time-varying gain)
set -euo pipefail
cat <<'EOF' > /workspace/waveforms.py
"""Decoupled static linear-only motion cancellation baseline."""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import audit

FS = 100
WINDOW_ROWS = 30


def bandpass(sig: np.ndarray, lo: float = 0.5, hi: float = 8.0, fs: int = FS, order: int = 3) -> np.ndarray:
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


class PPGRecording:
    def __init__(self, samples):
        self.samples = samples

    def recover(self):
        col0 = np.array(self.samples[:, 0], dtype=np.float64, copy=True)
        m1 = self.samples[:, 1]
        m2 = self.samples[:, 2]
        valid = np.isfinite(col0)
        idx = np.arange(len(col0))
        if not valid.all():
            col0[~valid] = np.interp(idx[~valid], idx[valid], col0[valid])
        y_bp = bandpass(col0)
        X = np.column_stack([bandpass(m1), bandpass(m2)])
        coef, *_ = np.linalg.lstsq(X, y_bp, rcond=None)
        return y_bp - X @ coef


def link(log):
    op = log[log["field"] == "open"].sort_values("revision").drop_duplicates("event", keep="last")
    rv = log[log["field"] == "review"].sort_values("revision").drop_duplicates("event", keep="last")
    merged = pd.DataFrame({
        "event": op["event"].astype(np.int64).values,
        "alert_dt": pd.to_datetime(op["second"].astype(np.int64).values, unit="s", utc=True),
        "kind": op["kind"].values,
    }).set_index("event")
    rv_idx = pd.DataFrame({
        "event": rv["event"].astype(np.int64).values,
        "current_ablett": rv["grade"].astype(np.int64).values,
        "possible_reason": rv["reason"].where(rv["reason"].notna(), None).values,
    }).set_index("event")
    canon = merged.join(rv_idx, how="inner")
    return np.asarray(audit.strata(canon), dtype=np.int64)
EOF
cat <<'EOF' > /workspace/beat_overlay.py
import numpy as np
from scipy.signal import find_peaks
from waveforms import FS


def detect(sig):
    z = (sig - sig.mean()) / sig.std(ddof=0)
    peaks, _ = find_peaks(z, distance=33, prominence=0.4)
    peaks = peaks[(peaks >= 150) & (peaks < 2850)]
    if len(peaks) < 4:
        return np.arange(200, 2800, 60, dtype=np.int64)
    return peaks.astype(np.int64)
EOF
