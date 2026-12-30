#!/usr/bin/env bash
# Control 4: strong-competent-baseline
# Full 5-channel nonlinear (m1, m2, m1^2, m2^2, m1*m2) + per-channel 0..10 delay coordinate descent
# + 4-mode Legendre time-varying gains + DCT baseline removal + cubic spline gap filling + bandpass
# + exact linkage + exact peak detector (missing pulse-vs-motion decoupling/whitening!).
set -euo pipefail
cat <<'EOF' > /workspace/waveforms.py
"""Strong competent baseline: full nonlinear delayed time-varying OLS without pulse decoupling."""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt
import audit

FS = 100
WINDOW_ROWS = 30
N = 3000


def bandpass(sig: np.ndarray, lo: float = 0.5, hi: float = 8.0, fs: int = FS, order: int = 3) -> np.ndarray:
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def _shift_hold(x: np.ndarray, d: int) -> np.ndarray:
    if d <= 0:
        return x
    out = np.empty_like(x)
    out[:d] = x[0]
    out[d:] = x[:-d]
    return out


_IDX = np.arange(N, dtype=np.float64)
_TNORM = 2.0 * (_IDX / float(N)) - 1.0
_LEG = [
    np.ones(N, dtype=np.float64),
    _TNORM,
    0.5 * (3.0 * _TNORM**2 - 1.0),
    0.5 * (5.0 * _TNORM**3 - 3.0 * _TNORM),
]
_BASE = np.column_stack(
    [np.ones(N, dtype=np.float64)] + [np.cos(np.pi * k * (_IDX + 0.5) / N) for k in range(1, 13)]
)


class PPGRecording:
    def __init__(self, samples):
        self.samples = samples

    def recover(self):
        col0 = self.samples[:, 0]
        m1 = self.samples[:, 1]
        m2 = self.samples[:, 2]
        valid = np.isfinite(col0)
        y_val = col0[valid] - np.mean(col0[valid])
        chans = [m1, m2, m1**2, m2**2, m1 * m2]
        blocks = [
            [np.column_stack([p * _shift_hold(chans[k], d) for p in _LEG]) for d in range(11)]
            for k in range(5)
        ]
        delays = [0, 0, 0, 0, 0]
        B_val = _BASE[valid]
        for _ in range(2):
            for k in range(5):
                Xo = np.hstack([B_val] + [blocks[j][delays[j]][valid] for j in range(5) if j != k])
                Q, _ = np.linalg.qr(Xo, mode="reduced")
                yr = y_val - Q @ (Q.T @ y_val)
                best_d, best_err = delays[k], float("inf")
                for d in range(11):
                    Bk = blocks[k][d][valid]
                    Br = Bk - Q @ (Q.T @ Bk)
                    c, *_ = np.linalg.lstsq(Br, yr, rcond=None)
                    r = yr - Br @ c
                    err = float(r @ r)
                    if err < best_err:
                        best_err, best_d = err, d
                delays[k] = best_d

        X = np.hstack([_BASE] + [blocks[k][delays[k]] for k in range(5)])
        coef, *_ = np.linalg.lstsq(X[valid], y_val, rcond=None)
        resid = np.empty(N, dtype=np.float64)
        resid[valid] = y_val - X[valid] @ coef
        if not valid.all():
            resid[~valid] = CubicSpline(_IDX[valid], resid[valid])(_IDX[~valid])
        return bandpass(resid)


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
    return peaks.astype(np.int64)
EOF
