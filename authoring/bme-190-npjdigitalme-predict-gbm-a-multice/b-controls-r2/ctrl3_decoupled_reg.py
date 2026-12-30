# Control 3: decoupled/static global affine refinement (no slice-history, no packet motion, no phase B, no non-rigid).
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    mat = np.eye(4)
    mat[:3, :3] = matrix
    mat[:3, 3] = translation + centre - matrix @ centre
    return mat


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    aff = affine_pre_to_post_mm(parameters, centre)
    inv_aff = np.linalg.inv(aff)
    S = pre.shape[1:]
    sp = np.asarray(spacing, dtype=np.float64)
    grid = np.indices(S, dtype=np.float64).transpose(1, 2, 3, 0) * sp
    mask = (post[0] > 0) & (follow == 0)
    pts = grid[mask] - centre
    step = max(1, len(pts) // 900)
    pts_s = pts[::step]
    y0 = post[0][mask][::step].astype(np.float64)
    y1 = post[1][mask][::step].astype(np.float64)
    y0 = y0 / (np.mean(y0) + 1e-6)
    y1 = y1 / (np.mean(y1) + 1e-6)
    p0_img = pre[0].astype(np.float64)
    p1_img = pre[1].astype(np.float64)

    A0 = inv_aff[:3, :3]
    b0 = inv_aff[:3, 3] + A0 @ centre - centre
    x0 = np.concatenate([A0.ravel(), b0])

    def loss(x):
        A = x[:9].reshape(3, 3)
        b = x[9:]
        p = (pts_s @ A.T + centre + b) / sp
        s0 = map_coordinates(p0_img, p.T, order=1, mode="nearest")
        s1 = map_coordinates(p1_img, p.T, order=1, mode="nearest")
        s0 = s0 / (np.mean(s0) + 1e-6)
        s1 = s1 / (np.mean(s1) + 1e-6)
        return float(np.mean((s0 - y0) ** 2 + (s1 - y1) ** 2)) + 0.02 * float(np.sum((x - x0) ** 2))

    res = minimize(loss, x0, method="Powell", options={"maxiter": 12, "ftol": 1e-4})
    A_opt = res.x[:9].reshape(3, 3)
    b_opt = res.x[9:]
    inv_opt = np.eye(4)
    inv_opt[:3, :3] = A_opt
    inv_opt[:3, 3] = b_opt + centre - A_opt @ centre
    fwd_opt = np.linalg.inv(inv_opt)
    f = grid @ (fwd_opt[:3, :3] - np.eye(3)).T + fwd_opt[:3, 3]
    g = grid @ (inv_opt[:3, :3] - np.eye(3)).T + inv_opt[:3, 3]
    return f, g
