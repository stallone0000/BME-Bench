"""Exact float64 evaluation metrics matching CONTRACT.md."""
import numpy as np


def box_mean_3d(vol):
    """Centered 3x3x3 box mean with zero padding beyond slab, dividing by 27."""
    vol = np.asarray(vol, dtype=np.float64)
    Q, Z, Y, X = vol.shape
    p = np.pad(vol, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    s = p[:, 0:Z, :, :] + p[:, 1:Z + 1, :, :] + p[:, 2:Z + 2, :, :]
    s = s[:, :, 0:Y, :] + s[:, :, 1:Y + 1, :] + s[:, :, 2:Y + 2, :]
    s = s[:, :, :, 0:X] + s[:, :, :, 1:X + 1] + s[:, :, :, 2:X + 2]
    return s / 27.0


def score_subject(A_hat, B_hat, V_hat, subj):
    """Compute the five per-subject query-epoch metrics in exact float64."""
    M = int(subj["M"])
    mask = subj["mask"]

    A_t = np.asarray(subj["A_true"][M:], dtype=np.float64)
    A_p = np.asarray(A_hat[M:], dtype=np.float64)
    denom_a = float(np.sqrt(np.mean(A_t * A_t)))
    if denom_a <= 0.0:
        raise RuntimeError("Invalid test subject: zero RMS(A)")
    source = float(np.sqrt(np.mean((A_p - A_t) ** 2)) / denom_a)

    V_t = np.asarray(subj["V_true"][M:], dtype=np.float64)
    V_p = np.asarray(V_hat, dtype=np.float64)
    Vt_m = V_t[:, mask]
    Vp_m = V_p[:, mask]
    denom_v = float(np.sqrt(np.mean(Vt_m * Vt_m)))
    if denom_v <= 0.0:
        raise RuntimeError("Invalid test subject: zero RMS(V)")
    volume = float(np.sqrt(np.mean((Vp_m - Vt_m) ** 2)) / denom_v)

    mx = box_mean_3d(V_t)
    my = box_mean_3d(V_p)
    vx = box_mean_3d(V_t * V_t) - mx * mx
    vy = box_mean_3d(V_p * V_p) - my * my
    cxy = box_mean_3d(V_t * V_p) - mx * my
    ssim = ((2.0 * mx * my + 0.01) / (mx * mx + my * my + 0.01)) * (
        (2.0 * cxy + 0.03) / (vx + vy + 0.03)
    )
    structure = float(np.sqrt(max(0., np.mean(1.0 - ssim[:, mask]))))

    B_t = np.asarray(subj["B_true"][M:], dtype=np.float64)
    B_p = np.asarray(B_hat, dtype=np.float64)
    act_mask = np.abs(B_t) >= np.quantile(np.abs(B_t), .9, method="linear")
    qui_mask = np.abs(B_t) <= 0.04
    if not np.any(act_mask) or not np.any(qui_mask):
        raise RuntimeError("Invalid test subject: empty Active or Quiet scoring set")
    active = float(np.sqrt(np.mean((B_p[act_mask] - B_t[act_mask]) ** 2)))
    quiet = float(np.sqrt(np.mean(B_p[qui_mask] ** 2)))

    return {
        "source": source,
        "volume": volume,
        "structure": structure,
        "active": active,
        "quiet": quiet,
    }
