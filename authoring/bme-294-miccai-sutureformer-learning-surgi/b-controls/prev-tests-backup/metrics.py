"""Exact float32 trace replay, operating-limit checks, and scoring metrics per CONTRACT.md."""

from typing import Dict, Tuple

import numpy as np

SCALE_F32 = np.array([1263.0, 901.0], dtype=np.float32)

# Exact 9 direction unit vectors matching direction_map.py in float32
DIRECTION_VECTORS_F32 = np.array(
    [
        [0.0, -1.0],  # 0: up
        [1.0, -1.0],  # 1: NE
        [1.0, 0.0],   # 2: right
        [1.0, 1.0],   # 3: SE
        [0.0, 1.0],   # 4: down
        [-1.0, 1.0],  # 5: SW
        [-1.0, 0.0],  # 6: left
        [-1.0, -1.0], # 7: NW
        [0.0, 0.0],   # 8: idle
    ],
    dtype=np.float32,
)
for _i in (1, 3, 5, 7):
    DIRECTION_VECTORS_F32[_i] = DIRECTION_VECTORS_F32[_i] / np.linalg.norm(
        DIRECTION_VECTORS_F32[_i]
    ).astype(np.float32)

# Exact ceilings from CONTRACT.md (all inclusive <=)
POOLED_CEILINGS = {
    "ade": 1.2849,
    "landing": 3.3119,
    "advance": 2.7824,
    "velocity": 0.3307,
    "acceleration": 0.2677,
    "brier": 0.2286
}

REGIME_CEILINGS = {
    "early_yield": {
        "ade": 1.3435,
        "landing": 3.476,
        "advance": 2.8100,
        "velocity": 0.3236,
        "acceleration": 0.2506,
        "brier": 0.2319
    },
    "late_drag": {
        "ade": 1.2482,
        "landing": 3.1800,
        "advance": 2.6534,
        "velocity": 0.3039,
        "acceleration": 0.2417,
        "brier": 0.2273
    },
    "elastic_recoil": {
        "ade": 1.3579,
        "landing": 3.6645,
        "advance": 3.0657,
        "velocity": 0.392,
        "acceleration": 0.3367,
        "brier": 0.2414
    },
    "shear_retention": {
        "ade": 1.286,
        "landing": 3.2506,
        "advance": 2.77,
        "velocity": 0.3279,
        "acceleration": 0.2619,
        "brier": 0.2311
    }
}

REPLAY_TOL_PX = 0.001
MAX_STEP_PX = 13.0
MAX_ACCEL_PX = 8.0
MAX_MAGNITUDE = 0.05


def discrete_frechet(p: np.ndarray, q: np.ndarray) -> float:
    """Exact discrete Fréchet distance between two equal-length 2D sequences."""
    n = len(p)
    m = len(q)
    dist = np.linalg.norm(p[:, None, :] - q[None, :, :], axis=-1)
    dp = np.empty((n, m), dtype=np.float64)
    dp[0, 0] = dist[0, 0]
    for i in range(1, n):
        dp[i, 0] = max(dp[i - 1, 0], dist[i, 0])
    for j in range(1, m):
        dp[0, j] = max(dp[0, j - 1], dist[0, j])
    for i in range(1, n):
        for j in range(1, m):
            dp[i, j] = max(dist[i, j], min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1]))
    return float(dp[n - 1, m - 1])


def replay_and_score_movie(
    pred_px_row: np.ndarray,
    trace_row: np.ndarray,
    guidance_row: np.ndarray,
    last_obs_xy: np.ndarray,
    truth: np.ndarray,
    n_obs: int,
    spacing: int,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    """Independently replay trace in float32, verify all hard limits, and score one movie.

    Returns:
        metrics: dict of float metric values (ade, landing, advance, velocity, acceleration, brier)
        checks: dict of hard invariant diagnostics (ok bool, violations list, max_* stats)
    """
    H = len(truth) - n_obs
    pred_act = pred_px_row[:H]
    trace_act = trace_row[:H]
    guid_act = guidance_row[:H]

    violations = []

    if not (
        np.isfinite(pred_act).all()
        and np.isfinite(trace_act).all()
        and np.isfinite(guid_act).all()
    ):
        violations.append("non_finite_active_output")
        return (
            {k: float("inf") for k in ("ade", "landing", "advance", "velocity", "acceleration", "brier")},
            {"ok": False, "violations": violations},
        )

    # Guidance must be normalized in [0, 1]
    if float(np.min(guid_act)) < 0.0 or float(np.max(guid_act)) > 1.0:
        violations.append(
            f"guidance_out_of_range:[{float(np.min(guid_act)):.6f},{float(np.max(guid_act)):.6f}]"
        )

    # Magnitudes must be in [0, 0.05]
    mags = trace_act[:, 9]
    if float(np.min(mags)) < 0.0 or float(np.max(mags)) > float(np.float32(MAX_MAGNITUDE)):
        violations.append(
            f"magnitude_out_of_range:[{float(np.min(mags)):.6f},{float(np.max(mags)):.6f}]"
        )

    # Independent float32 replay starting from last observed annotation (exact stream.py rounding)
    pos = (last_obs_xy.astype(np.float64) / np.array([1263.0, 901.0], dtype=np.float64)).astype(
        np.float32
    )
    replayed_px = np.empty((H, 2), dtype=np.float32)
    probs_all = np.empty((H, 9), dtype=np.float32)

    for k in range(H):
        logits = trace_act[k, :9].astype(np.float32)
        mag = np.float32(trace_act[k, 9])
        shifted = logits - np.max(logits)
        exps = np.exp(shifted, dtype=np.float32)
        probs = exps / np.sum(exps, dtype=np.float32)
        probs_all[k] = probs
        weighted_dir = (probs @ DIRECTION_VECTORS_F32).astype(np.float32)
        pos = np.clip(pos + weighted_dir * mag, np.float32(0.0), np.float32(1.0))
        replayed_px[k] = pos * SCALE_F32

    max_replay_diff = float(np.max(np.abs(replayed_px - pred_act.astype(np.float32))))
    if max_replay_diff > REPLAY_TOL_PX:
        violations.append(f"replay_mismatch:{max_replay_diff:.6f}px")

    # Positions p_0..p_H and q_0..q_H (replayed p_i used per CONTRACT.md)
    p0 = last_obs_xy.astype(np.float64)
    q0 = truth[n_obs - 1].astype(np.float64)
    p = replayed_px.astype(np.float64)
    q = truth[n_obs:].astype(np.float64)

    # Velocities v_i = p_i - p_{i-1}, w_i = q_i - q_{i-1} for i = 1..H
    v = np.diff(np.vstack([p0[None, :], p]), axis=0)
    w = np.diff(np.vstack([q0[None, :], q]), axis=0)

    step_lens = np.linalg.norm(v, axis=1)
    max_step = float(np.max(step_lens))
    if max_step > MAX_STEP_PX:
        violations.append(f"step_limit_exceeded:{max_step:.6f}px")

    dv = np.diff(v, axis=0)
    dw = np.diff(w, axis=0)
    accel_lens = np.linalg.norm(dv, axis=1)
    max_accel = float(np.max(accel_lens)) if len(accel_lens) > 0 else 0.0
    if max_accel > MAX_ACCEL_PX:
        violations.append(f"accel_limit_exceeded:{max_accel:.6f}px")

    # Future keyframes: k+1 divisible by s -> 0-based index k = s-1, 2s-1, ..., H-1
    kf_idx = np.arange(spacing - 1, H, spacing, dtype=np.int64)
    p_kf = p[kf_idx]
    q_kf = q[kf_idx]
    kf_dists = np.linalg.norm(p_kf - q_kf, axis=1)

    ade = float(np.mean(kf_dists))
    fde = float(kf_dists[-1])
    fd = discrete_frechet(p_kf, q_kf)

    vel_err = float(np.mean(np.linalg.norm(v - w, axis=1)))
    acc_err = float(np.mean(np.linalg.norm(dv - dw, axis=1)))

    # Direction Brier score per CONTRACT.md:
    # Convert w_i to float32, divide by (1263, 901), norm < 1e-6 -> idle (8),
    # else max cosine similarity to 0..7 with smallest index winning ties.
    brier_sum = 0.0
    for k in range(H):
        w_norm = w[k].astype(np.float32) / SCALE_F32
        wn = float(np.linalg.norm(w_norm))
        if wn < 1e-6:
            expert = 8
        else:
            cos_sim = (DIRECTION_VECTORS_F32[:8] @ w_norm) / np.float32(wn)
            expert = int(np.argmax(cos_sim))
        pr = probs_all[k].astype(np.float64)
        # Sum of squared differences to one-hot expert vector
        diff_sq = float(np.sum(pr * pr)) - 2.0 * float(pr[expert]) + 1.0
        brier_sum += diff_sq
    brier = brier_sum / float(H)

    # Evaluate longitudinal miss along the incoming expert motion in pixels.
    incoming = w[kf_idx]
    tangent = incoming / np.maximum(np.linalg.norm(incoming, axis=1, keepdims=True), 1e-6)
    along = ((p_kf-q_kf)*tangent).sum(axis=1)
    metrics = {
        "ade": ade,
        "landing": fde + 2*max(0., -along[-1]),
        "advance": fd + max(0., float(along.max())),
        "velocity": vel_err,
        "acceleration": acc_err,
        "brier": brier,
    }
    checks = {
        "ok": len(violations) == 0,
        "violations": violations,
        "max_replay_diff_px": max_replay_diff,
        "max_step_px": max_step,
        "max_accel_px": max_accel,
    }
    return metrics, checks
