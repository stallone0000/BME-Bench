"""Exact scoring and physical hard-limit verification per CONTRACT.md."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

import measures
import modules


POOLED_LIMITS: dict[str, float] = {
    "position": 0.041,
    "normal": 0.1135,
    "acceleration": 0.00765,
    "volume": 0.14,
    "strain": 0.047,
    "timing": 2.04,
}

REGIME_LIMITS: dict[str, float] = {
    "position": 0.0515,
    "normal": 0.143,
    "acceleration": 0.00934,
    "volume": 0.175,
    "strain": 0.0592,
    "timing": 2.45,
}

METRIC_KEYS: tuple[str, ...] = (
    "position",
    "normal",
    "acceleration",
    "volume",
    "strain",
    "timing",
)

STRAIN_PATH = np.array([72, 0, 12, 24, 36, 48, 60, 73], dtype=np.int64)
GRID32 = np.arange(32, dtype=np.float64) / 32.0
SIN_GRID32 = np.sin(2.0 * math.pi * GRID32)


def compute_volumes(cine: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return chamber volumes (T, 2) in mL."""
    v0 = cine[:, :, faces[:, 0], :]
    v1 = cine[:, :, faces[:, 1], :]
    v2 = cine[:, :, faces[:, 2], :]
    return np.einsum("tbic,tbic->tbi", v0, np.cross(v1, v2)).sum(axis=-1) / 6000.0


def min_continuous_face_dot_ratio(
    ed: np.ndarray,
    fields: np.ndarray,
    bank: np.ndarray,
    code: np.ndarray,
    faces: np.ndarray,
) -> float:
    """Exact analytic minimum of dot(cross(u+r du, v+r dv), n) / dot(n, n) over all 128 linear intervals."""
    cine = ed[None] + np.einsum("vck,bkp,tp->tbvc", fields, code, bank, optimize=True)
    u = cine[:, :, faces[:, 1], :] - cine[:, :, faces[:, 0], :]
    v = cine[:, :, faces[:, 2], :] - cine[:, :, faces[:, 0], :]
    du = np.roll(u, -1, axis=0) - u
    dv = np.roll(v, -1, axis=0) - v

    n = np.cross(u[0], v[0])
    denom = np.einsum("bfc,bfc->bf", n, n)
    if np.any(denom <= 0.0) or not np.isfinite(denom).all():
        return float("-inf")

    c0 = np.einsum("tbfc,bfc->tbf", np.cross(u, v), n) / denom[None]
    c1 = np.einsum("tbfc,bfc->tbf", np.cross(u, dv) + np.cross(du, v), n) / denom[None]
    c2 = np.einsum("tbfc,bfc->tbf", np.cross(du, dv), n) / denom[None]

    min_q = np.minimum(c0, c0 + c1 + c2)
    pos = c2 > 1e-18
    r_star = np.zeros_like(c1)
    r_star[pos] = -c1[pos] / (2.0 * c2[pos])
    interior = pos & (r_star > 0.0) & (r_star < 1.0)
    if np.any(interior):
        q_star = c0[interior] + r_star[interior] * (c1[interior] + c2[interior] * r_star[interior])
        min_q[interior] = np.minimum(min_q[interior], q_star)
    return float(min_q.min())


def check_hard_limits(
    ed: np.ndarray,
    fields: np.ndarray,
    bank: np.ndarray,
    z_hat: np.ndarray,
    clocks_hat: np.ndarray,
    faces: np.ndarray,
) -> tuple[bool, list[str], dict[str, float]]:
    """Verify all per-case physical and clock hard limits from CONTRACT.md."""
    failures: list[str] = []

    if not (np.isfinite(z_hat).all() and np.isfinite(clocks_hat).all()):
        return False, ["non_finite_output"], {}

    col_means = np.abs(clocks_hat.mean(axis=0))
    max_clock = float(np.abs(clocks_hat).max())
    if float(col_means.max()) >= 1e-6:
        failures.append(f"clock_col_mean={col_means.tolist()}")
    if max_clock > 0.15:
        failures.append(f"clock_max_abs={max_clock:.6f}")

    cine32 = modules.decode(ed, fields, bank, z_hat, GRID32)
    vols = compute_volumes(cine32, faces)  # (32, 2)
    min_vol = float(vols.min())
    if min_vol < 12.0:
        failures.append(f"min_vol={min_vol:.4f}<12")

    v0 = vols[0]
    if np.any(v0 <= 0.0):
        failures.append(f"non_positive_v0={v0.tolist()}")
        ef = np.array([float("nan"), float("nan")])
    else:
        ef = 1.0 - vols.min(axis=0) / v0
        if float(ef.min()) < 0.10 or float(ef.max()) > 0.86:
            failures.append(f"ef={ef.tolist()} outside [0.10,0.86]")

    min_dot = min_continuous_face_dot_ratio(ed, fields, bank, z_hat, faces)
    if not (min_dot > 0.04):
        failures.append(f"min_cont_face_dot={min_dot:.6f}<=0.04")

    stats = {
        "max_clock_col_mean": float(col_means.max()),
        "max_clock_abs": max_clock,
        "min_vol": min_vol,
        "ef_min": float(ef.min()) if np.isfinite(ef).all() else float("nan"),
        "ef_max": float(ef.max()) if np.isfinite(ef).all() else float("nan"),
        "min_cont_face_dot": min_dot,
    }
    return len(failures) == 0, failures, stats


def compute_subject_metrics(
    ed: np.ndarray,
    fields: np.ndarray,
    bank: np.ndarray,
    z_hat: np.ndarray,
    clocks_hat: np.ndarray,
    z_true: np.ndarray,
    clocks_true: np.ndarray,
    faces: np.ndarray,
    faces_t: torch.Tensor,
) -> dict[str, float]:
    """Compute the 6 exact per-subject lower-is-better metrics from CONTRACT.md."""
    pred = modules.decode(ed, fields, bank, z_hat, GRID32)  # (32, 2, 74, 3)
    targ = modules.decode(ed, fields, bank, z_true, GRID32)  # (32, 2, 74, 3)

    # Convert to [B=2, V=74, T=32, C=3] for upstream measures.py functions
    pred_bvtc = np.transpose(pred, (1, 2, 0, 3))
    targ_bvtc = np.transpose(targ, (1, 2, 0, 3))

    sums = measures.reconstruction_metric_sums(
        torch.from_numpy(np.ascontiguousarray(pred_bvtc)),
        torch.from_numpy(np.ascontiguousarray(targ_bvtc)),
        faces_t,
    )
    position = sums["euclid_sum"] / sums["euclid_count"]
    normal = sums["normal_sum"] / sums["normal_count"]
    acceleration = sums["accel_sum"] / sums["accel_count"]

    vol_pred = compute_volumes(pred, faces)
    vol_targ = compute_volumes(targ, faces)
    volume = float(np.abs(vol_pred - vol_targ).mean())

    # Exact float64->float32->float64 polyline length matching measures._polyline_length_bvtc
    len_pred = measures._polyline_length_bvtc(pred_bvtc, STRAIN_PATH).astype(np.float64)
    len_targ = measures._polyline_length_bvtc(targ_bvtc, STRAIN_PATH).astype(np.float64)
    strain_pred = 100.0 * (len_pred / len_pred[:, :1] - 1.0)
    strain_targ = 100.0 * (len_targ / len_targ[:, :1] - 1.0)
    strain = float(np.abs(strain_pred - strain_targ).mean())

    c_hat = clocks_hat[:, 0:1] + clocks_hat[:, 1:2] * SIN_GRID32[None, :]
    c_true = clocks_true[:, 0:1] + clocks_true[:, 1:2] * SIN_GRID32[None, :]
    timing = float(1000.0 * np.abs(c_hat - c_true).mean())

    return {
        "position": float(position),
        "normal": float(normal),
        "acceleration": float(acceleration),
        "volume": volume,
        "strain": strain,
        "timing": timing,
    }
