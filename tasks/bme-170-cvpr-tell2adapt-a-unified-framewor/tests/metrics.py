"""Exact geometry, conservation, association, and metric evaluation per CONTRACT.md."""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

N_RAYS = 72
N_SECTORS = 6
RAYS_PER_SECTOR = 12

POOLED_LIMITS = {
    "lv_loss": 0.0112,
    "wall_loss": 0.0230,
    "emptying_rate_error": 0.0448,
    "sector_thickness_error": 0.270,
    "through_plane_slope_error": 0.0370,
}

REGIME_LIMITS = {
    "lv_loss": 0.0131,
    "wall_loss": 0.0269,
    "emptying_rate_error": 0.0526,
    "sector_thickness_error": 0.322,
    "through_plane_slope_error": 0.0445,
}

CONSERVATION_LIMIT = 0.001
ASSOCIATION_RADIUS_PX = 6.0


def check_geometry_and_conservation(
    radii: np.ndarray,
    centers: np.ndarray,
    H: int,
    W: int,
    spacing: float,
    depth: np.ndarray,
) -> Tuple[bool, Dict[str, float], str]:
    """Validate mandatory radial geometry and myocardial volume conservation in float64.

    Parameters
    ----------
    radii : ndarray of shape (3, T, 2, 72) or (3*T, 2, 72)
    centers : ndarray of shape (3*T, 2) in (row, col)
    H, W : int
    spacing : float (mm/px)
    depth : ndarray of shape (T,) (mm)
    """
    R = np.asarray(radii, dtype=np.float64)
    T = len(depth)
    if R.shape == (3 * T, 2, N_RAYS):
        R = R.reshape(3, T, 2, N_RAYS)
    if R.shape != (3, T, 2, N_RAYS):
        return False, {}, f"bad radii shape {R.shape}"
    if not np.all(np.isfinite(R)):
        return False, {}, "nonfinite radii"

    r_in = R[:, :, 0, :]
    r_out = R[:, :, 1, :]

    min_in = float(np.min(r_in))
    max_out = float(np.max(r_out))
    min_gap = float(np.min(r_out - r_in))
    max_step = float(np.max(np.abs(R - np.roll(R, -1, axis=-1))))

    c = np.asarray(centers, dtype=np.float64).reshape(3, T, 2)
    margin = np.minimum(
        np.minimum(c[:, :, 0], c[:, :, 1]),
        np.minimum((H - 1.0) - c[:, :, 0], (W - 1.0) - c[:, :, 1]),
    )
    max_bound_excess = float(np.max(np.max(r_out, axis=-1) - margin))

    # Continuous areas and slab volumes
    A = np.pi * (float(spacing) ** 2) * np.mean(R ** 2, axis=-1)  # (3, T, 2)
    h = np.asarray(depth, dtype=np.float64)
    M = h * np.sum(A[:, :, 1] - A[:, :, 0], axis=0)  # (T,)
    mean_M = float(np.mean(M))
    if not np.isfinite(mean_M) or mean_M <= 0.0:
        return False, {}, "nonpositive myocardial volume"
    cons_err = float(np.max(np.abs(M / mean_M - 1.0)))

    diag = {
        "min_r_in": min_in,
        "max_r_out": max_out,
        "min_wall_gap": min_gap,
        "max_ray_step": max_step,
        "max_bound_excess": max_bound_excess,
        "conservation_error": cons_err,
    }

    if min_in < 3.0:
        return False, diag, f"min_r_in {min_in:.6f} < 3.0"
    if max_out > 33.0:
        return False, diag, f"max_r_out {max_out:.6f} > 33.0"
    if min_gap < 1.5:
        return False, diag, f"min_wall_gap {min_gap:.6f} < 1.5"
    if max_step > 4.0:
        return False, diag, f"max_ray_step {max_step:.6f} > 4.0"
    if max_bound_excess > 0.0:
        return False, diag, f"outer radius exceeds image boundary by {max_bound_excess:.6f}"
    if cons_err > CONSERVATION_LIMIT:
        return False, diag, f"conservation_error {cons_err:.6e} > {CONSERVATION_LIMIT}"

    return True, diag, ""


def compute_study_metrics(
    pred_radii: np.ndarray,
    true_radii: np.ndarray,
    centers: np.ndarray,
    H: int,
    W: int,
    spacing: float,
    dt: float,
    depth: np.ndarray,
) -> Tuple[bool, Dict[str, float], str]:
    """Compute all 5 CONTRACT.md metrics on a single study.

    Assumes association is already verified so pred_radii and true_radii share centers.
    """
    T = len(depth)
    F = 3 * T
    s = float(spacing)
    dt = float(dt)
    h = np.asarray(depth, dtype=np.float64)

    R_pred = np.asarray(pred_radii, dtype=np.float64).reshape(3, T, 2, N_RAYS)
    R_true = np.asarray(true_radii, dtype=np.float64).reshape(3, T, 2, N_RAYS)
    C = np.asarray(centers, dtype=np.float64).reshape(F, 2)

    # 1 & 2. Rasterized LV loss and Wall loss using exact periodic linear ray interpolation.
    # Because r_out <= 33.0, any pixel with |y - cy| >= 34 or |x - cx| >= 34 is guaranteed
    # background for both pred and true. Restricting to the valid bounding box is bit-exact.
    R_p_flat = R_pred.reshape(F, 2, N_RAYS)
    R_t_flat = R_true.reshape(F, 2, N_RAYS)
    scale_ang = N_RAYS / (2.0 * np.pi)

    lv_losses = np.empty(F, dtype=np.float64)
    wall_losses = np.empty(F, dtype=np.float64)

    for f in range(F):
        cy, cx = float(C[f, 0]), float(C[f, 1])
        r_max = max(float(np.max(R_p_flat[f, 1])), float(np.max(R_t_flat[f, 1])))
        pad = int(np.ceil(r_max)) + 1
        y0 = max(0, int(np.floor(cy)) - pad)
        y1 = min(H, int(np.ceil(cy)) + pad + 1)
        x0 = max(0, int(np.floor(cx)) - pad)
        x1 = min(W, int(np.ceil(cx)) + pad + 1)

        dy = np.arange(y0, y1, dtype=np.float64)[:, None] - cy
        dx = np.arange(x0, x1, dtype=np.float64)[None, :] - cx
        dist = np.hypot(dy, dx)
        theta = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
        u = np.mod(theta * scale_ang, float(N_RAYS))
        j0 = np.floor(u).astype(np.int32)
        j1 = (j0 + 1) % N_RAYS
        frac = u - j0
        one_minus = 1.0 - frac

        rp_in = one_minus * R_p_flat[f, 0, j0] + frac * R_p_flat[f, 0, j1]
        rp_out = one_minus * R_p_flat[f, 1, j0] + frac * R_p_flat[f, 1, j1]
        rt_in = one_minus * R_t_flat[f, 0, j0] + frac * R_t_flat[f, 0, j1]
        rt_out = one_minus * R_t_flat[f, 1, j0] + frac * R_t_flat[f, 1, j1]

        pred_lv = dist < rp_in
        pred_wall = (~pred_lv) & (dist < rp_out)
        true_lv = dist < rt_in
        true_wall = (~true_lv) & (dist < rt_out)

        p_lv_n = int(np.count_nonzero(pred_lv))
        p_w_n = int(np.count_nonzero(pred_wall))
        t_lv_n = int(np.count_nonzero(true_lv))
        t_w_n = int(np.count_nonzero(true_wall))
        if p_lv_n == 0 or p_w_n == 0:
            return False, {}, f"empty predicted mask on frame {f} (lv={p_lv_n}, wall={p_w_n})"
        if t_lv_n == 0 or t_w_n == 0:
            return False, {}, f"empty target mask on frame {f}"

        lv_losses[f] = np.count_nonzero(pred_lv ^ true_lv) / float(p_lv_n + t_lv_n)
        wall_losses[f] = np.count_nonzero(pred_wall ^ true_wall) / float(p_w_n + t_w_n)

    lv_loss = float(np.mean(lv_losses))
    wall_loss = float(np.mean(wall_losses))

    # 3. Emptying-rate error (1/s)
    A_pred = np.pi * (s ** 2) * np.mean(R_pred ** 2, axis=-1)  # (3, T, 2)
    A_true = np.pi * (s ** 2) * np.mean(R_true ** 2, axis=-1)
    V_pred = h * np.sum(A_pred[:, :, 0], axis=0)  # (T,)
    V_true = h * np.sum(A_true[:, :, 0], axis=0)
    dV = V_pred - V_true
    diff_dV = np.roll(dV, -1) - dV
    emptying_rate_error = float(np.sqrt(np.mean((diff_dV / (dt * np.mean(V_true))) ** 2)))

    # 4. Sector thickness error (mm)
    Q_pred = s * np.mean(R_pred.reshape(3, T, 2, N_SECTORS, RAYS_PER_SECTOR), axis=-1)  # (3, T, 2, 6)
    Q_true = s * np.mean(R_true.reshape(3, T, 2, N_SECTORS, RAYS_PER_SECTOR), axis=-1)
    dW = (Q_pred[:, :, 1, :] - Q_pred[:, :, 0, :]) - (Q_true[:, :, 1, :] - Q_true[:, :, 0, :])
    sector_thickness_error = float(np.sqrt(np.mean(dW ** 2)))

    # 5. Through-plane slope error (dimensionless)
    G_pred = (Q_pred[1:, :, :, :] - Q_pred[:-1, :, :, :]) / h[None, :, None, None]  # (2, T, 2, 6)
    G_true = (Q_true[1:, :, :, :] - Q_true[:-1, :, :, :]) / h[None, :, None, None]
    through_plane_slope_error = float(np.sqrt(np.mean((G_pred - G_true) ** 2)))

    metrics = {
        "lv_loss": lv_loss,
        "wall_loss": wall_loss,
        "emptying_rate_error": emptying_rate_error,
        "sector_thickness_error": sector_thickness_error,
        "through_plane_slope_error": through_plane_slope_error,
    }
    return True, metrics, ""
