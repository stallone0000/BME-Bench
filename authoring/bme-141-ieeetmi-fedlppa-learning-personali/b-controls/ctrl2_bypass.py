"""Control 2: standalone bypass ignoring calibration objective, spectral mixing, and coupled physics."""
import numpy as np


def _eval_v(case, w):
    c = case["local"] + (case["remote"] - case["local"]) * w
    return case["base"][None, ...] + np.einsum("hjk,nak->hnaj", c, case["x"])


def calibrate(case):
    # Bypass: constant prior 0.6 ignoring F(G)
    return np.full_like(case["local"], 0.60, dtype=np.float64)


def refine(case, gates):
    v = _eval_v(case, gates)
    v0 = 0.78 * v[0] + 0.22 * v[1]
    n_eyes, a_sec, r_len, _ = case["image"].shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    # Bypass: ignore mixing, use raw detector channel 0 & 1 midpoint threshold
    img = case["image"]
    p = np.empty_like(v0)
    for n in range(n_eyes):
        for j in range(2):
            ch = img[n, :, :, j]
            lo_q = np.percentile(ch, 15, axis=1, keepdims=True)
            hi_q = np.percentile(ch, 85, axis=1, keepdims=True)
            mid = 0.5 * (lo_q + hi_q)
            est = np.sum(ch > mid, axis=1).astype(np.float64)
            p[n, :, j] = np.clip(est, 1.0, r_len - 1.0)
        p[n, :, 0] = np.maximum(p[n, :, 0], p[n, :, 1] + 2.0)
    return (p - v0).astype(np.float64)
