"""Wrong control 4: Strong competent multi-modal classical baseline.

Combines:
1. RGB tissue velocity estimation (masked phase correlation across observed crops) from model.encode_observation.
2. Mean unwrapped angular program & calibrated radius from the 24 calibration demos.
3. Weak-perspective tilted ellipse + constant tissue drift + load gain (g in [0.93, 1.07])
   fit via regularized nonlinear least squares on tissue-compensated observed tip coordinates.
4. Optimal 2-neighbor softmax action synthesis in Navigator.predict_step.

What it omits vs full coupled physics:
- Does NOT extract the full half-circle shank ellipse per frame to recover instantaneous needle centers c(t)
  and sub-pixel tip/angle estimates, and does NOT decouple the single-cycle sinusoidal center oscillation
  from tissue drift & rotation.
"""

import numpy as np
import torch
from scipy.optimize import least_squares


def _extract_demo_program(demos_np: np.ndarray, L: int):
    """Extract calibrated radius R and denoised nominal angular program theta_nom[0..L-1]."""
    pts = demos_np[:, :L, :].astype(np.float64)  # [24, L, 2]
    radii = np.linalg.norm(pts, axis=-1)
    R = float(np.median(radii))
    angles = np.arctan2(pts[:, :, 1], pts[:, :, 0])
    angles_unwrapped = np.unwrap(angles, axis=1)
    # Shift each demo so t=0 starts near 0
    angles_unwrapped -= angles_unwrapped[:, :1]
    theta_nom = np.median(angles_unwrapped, axis=0)
    return R, theta_nom


def _fit_tilted_ellipse_with_gain(obs_px: np.ndarray, v_tissue: np.ndarray, R: float, theta_nom: np.ndarray, n: int):
    """Fit q(t) = c0 + v_tissue * t + A @ [R cos(g*theta_nom(t)), R sin(g*theta_nom(t))]
    subject to weak-perspective singular values (1, rho in [0.45, 1]) and g in [0.93, 1.07].
    """
    t_obs = np.arange(n, dtype=np.float64)
    y_detrend = obs_px - t_obs[:, None] * v_tissue[None, :]

    def build_traj(params, th_all, handed):
        psi, rho, th0, g, cx, cy = params
        th = th0 + g * th_all
        dv = np.stack([np.cos(th), handed * np.sin(th)], axis=1)  # [T, 2]
        c_p, s_p = np.cos(psi), np.sin(psi)
        P = np.array([[c_p, -s_p], [s_p, c_p]], dtype=np.float64) @ np.diag([1.0, rho])
        return np.array([cx, cy], dtype=np.float64)[None, :] + R * (dv @ P.T)

    best_cost = float("inf")
    best_pred = None
    th_obs = theta_nom[:n]

    # Try both handednesses and 4 initial orientations
    for handed in (1.0, -1.0):
        for init_th0 in (0.0, np.pi / 2, np.pi, 1.5 * np.pi):
            # Rough center guess from initial point
            c_init = y_detrend[0] - R * np.array([np.cos(init_th0), handed * np.sin(init_th0)])
            x0 = np.array([0.0, 0.78, init_th0, 1.0, c_init[0], c_init[1]], dtype=np.float64)
            lb = np.array([-2.0 * np.pi, 0.45, -2.0 * np.pi, 0.93, -200.0, -200.0])
            ub = np.array([2.0 * np.pi, 1.00, 4.0 * np.pi, 1.07, 1500.0, 1200.0])

            def res_fn(p):
                pred = build_traj(p, th_obs, handed)
                r = (pred - y_detrend).ravel()
                # Mild prior on gain near 1.0 when few frames observed
                reg = np.array([(p[3] - 1.0) * 6.0], dtype=np.float64)
                return np.concatenate([r, reg])

            sol = least_squares(res_fn, x0, bounds=(lb, ub), max_nfev=60)
            if sol.cost < best_cost:
                best_cost = sol.cost
                best_pred = (sol.x, handed)

    params, handed = best_pred
    L = len(theta_nom)
    t_all = np.arange(L, dtype=np.float64)
    full_pred = build_traj(params, theta_nom, handed) + t_all[:, None] * v_tissue[None, :]
    return full_pred


def generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context):
    B = obs_coords.shape[0]
    P = int(n_pred.max().item())
    device = obs_coords.device
    out = torch.zeros(B, P, 2, dtype=torch.float32, device=device)
    scale = np.array([1263.0, 901.0], dtype=np.float64)

    v_tissue_batch = context.cpu().numpy().astype(np.float64)  # [B, 2]

    for b in range(B):
        n = int(obs_mask[b].sum().item())
        h = int(n_pred[b].item())
        L = n + h
        obs_px = obs_coords[b, :n].cpu().numpy().astype(np.float64) * scale
        demos_np = demos[b, :, :L, :].cpu().numpy()
        R, theta_nom = _extract_demo_program(demos_np, L)
        v_t = v_tissue_batch[b]

        full_pred = _fit_tilted_ellipse_with_gain(obs_px, v_t, R, theta_nom, n)
        fut_px = full_pred[n:L]
        fut_norm = np.clip(fut_px / scale, 0.0, 1.0)
        out[b, :h] = torch.from_numpy(fut_norm.astype(np.float32)).to(device)
    return out
