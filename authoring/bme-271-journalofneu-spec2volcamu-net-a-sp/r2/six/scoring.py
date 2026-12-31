"""Exact float64 scoring metrics and contract thresholds."""
from __future__ import annotations

import numpy as np

POOLED_LIMITS = {
    "source": 0.264,
    "volume": 0.306,
    "structure": 0.175,
    "active": 0.132,
    "quiet": 0.0465,
}

REGIME_LIMITS = {
    "source": 0.306,
    "volume": 0.347,
    "structure": 0.198,
    "active": 0.149,
    "quiet": 0.0523,
}

METRIC_ORDER = ("source", "volume", "structure", "active", "quiet")


def _rms(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


def _box_mean_3x3x3(vol: np.ndarray) -> np.ndarray:
    """Centered 3x3x3 zero-padded box mean per epoch; divides by 27."""
    # vol shape: (E, Z, Y, X), float64
    padded = np.pad(vol, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    # Separable 1D sum along Z, then Y, then X
    sz = padded[:, 0:-2, :, :] + padded[:, 1:-1, :, :] + padded[:, 2:, :, :]
    sy = sz[:, :, 0:-2, :] + sz[:, :, 1:-1, :] + sz[:, :, 2:, :]
    sx = sy[:, :, :, 0:-2] + sy[:, :, :, 1:-1] + sy[:, :, :, 2:]
    return sx / 27.0


def score_subject(
    a_hat_q: np.ndarray,
    a_true_q: np.ndarray,
    b_hat_q: np.ndarray,
    b_true_q: np.ndarray,
    v_hat_q: np.ndarray,
    v_true_q: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Compute all five contract error metrics on query epochs in float64."""
    ah = np.asarray(a_hat_q, dtype=np.float64)
    at = np.asarray(a_true_q, dtype=np.float64)
    bh = np.asarray(b_hat_q, dtype=np.float64)
    bt = np.asarray(b_true_q, dtype=np.float64)
    vh = np.asarray(v_hat_q, dtype=np.float64)
    vt = np.asarray(v_true_q, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)

    # 1. Source error: RMS(A_hat - A) / RMS(A), all regions and times
    denom_a = _rms(at)
    if denom_a <= 0.0:
        raise ValueError("Zero RMS(A) denominator in scoring.")
    source = _rms(ah - at) / denom_a

    # 2. Volume error: RMS(V_hat - V) / RMS(V), tissue voxels only
    vt_m = vt[:, m]
    vh_m = vh[:, m]
    denom_v = _rms(vt_m)
    if denom_v <= 0.0:
        raise ValueError("Zero RMS(V) denominator in scoring.")
    volume = _rms(vh_m - vt_m) / denom_v

    # 3. Structure error: sqrt(max(0, mean(1 - SSIM) over query tissue centers))
    mx = _box_mean_3x3x3(vt)
    my = _box_mean_3x3x3(vh)
    mx2 = _box_mean_3x3x3(vt * vt)
    my2 = _box_mean_3x3x3(vh * vh)
    mxy = _box_mean_3x3x3(vt * vh)

    vx = mx2 - mx * mx
    vy = my2 - my * my
    cov = mxy - mx * my

    num1 = 2.0 * mx * my + 0.01
    den1 = mx * mx + my * my + 0.01
    num2 = 2.0 * cov + 0.03
    den2 = vx + vy + 0.03
    ssim = (num1 / den1) * (num2 / den2)

    one_minus_ssim_tissue = 1.0 - ssim[:, m]
    structure = float(np.sqrt(max(0.0, float(np.mean(one_minus_ssim_tissue)))))

    # 4. Active error: relative L1 where abs(B) >= 90th percentile (linear interp)
    abs_bt = np.abs(bt).ravel()
    count = abs_bt.size
    sorted_abs = np.sort(abs_bt)
    pos = 0.9 * (count - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    frac = pos - lo
    q90 = float(sorted_abs[lo] * (1.0 - frac) + sorted_abs[hi] * frac)

    active_sel = np.abs(bt) >= q90
    if not np.any(active_sel):
        raise ValueError("Empty active scoring set.")
    if not np.any(bt[active_sel]):
        raise ValueError("Zero active coefficient mass.")
    active = float(np.abs(bh[active_sel] - bt[active_sel]).sum() / np.abs(bt[active_sel]).sum())

    # 5. Quiet error: RMS(B_hat) where abs(B) <= 0.04
    quiet_sel = np.abs(bt) <= 0.04
    if not np.any(quiet_sel):
        raise ValueError("Empty quiet scoring set.")
    quiet = _rms(bh[quiet_sel])

    return {
        "source": source,
        "volume": volume,
        "structure": structure,
        "active": active,
        "quiet": quiet,
    }
