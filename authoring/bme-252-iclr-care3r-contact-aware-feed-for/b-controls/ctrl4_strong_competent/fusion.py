import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import savgol_filter
from prepare import FOCAL, PRINCIPAL

STATIONS = np.array([0.0, 0.08, 0.2, 0.4, 0.7, 1.0], dtype=np.float64)


def _unproj(u, v, z):
    return np.stack([(u - PRINCIPAL[0]) / FOCAL * z, (v - PRINCIPAL[1]) / FOCAL * z, z], axis=-1)


def _huber_loss(r, delta=0.12):
    ar = np.abs(r)
    return np.sum(np.where(ar <= delta, 0.5 * r * r, delta * (ar - 0.5 * delta)))


def profile(c, coeff, ranges, rows):
    n = len(rows)
    tip = c['tip']
    shaft = c['shaft']
    anchors = c['anchors']
    depth = c['depth'].astype(np.float64)
    mask = c['mask']

    intercept = np.array([r['intercept'] for r in rows], dtype=np.float64)
    proj = np.array([r['projection'] for r in rows], dtype=np.float64)

    # 1. Solve per-frame gap via direct 3D multi-anchor Huber loss over gap in [0, 5.5]
    #    (properly resolves both roots without relying on d_perp_frame!)
    gap_side = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        valid = ranges[i] > 0.0
        if np.sum(valid) < 2:
            continue
        au = anchors[i, valid, 0]
        av = anchors[i, valid, 1]
        ax = (au - tip[i, 0]) / 16.0
        ay = (av - tip[i, 1]) / 16.0
        b = coeff[i]
        az = b[0] + b[1] * ax + b[2] * ay + b[3] * ax * ax + b[4] * ax * ay + b[5] * ay * ay
        p_anc = _unproj(au, av, az)
        d_obs = ranges[i, valid]

        # Grid search to avoid local minima from two-root ambiguity, then refine
        grid = np.linspace(0.0, 5.0, 101)
        best_g, best_val = 0.0, float("inf")
        for g_try in grid:
            zt = intercept[i] - g_try / proj[i]
            pt = _unproj(tip[i, 0], tip[i, 1], zt)
            d_pred = np.linalg.norm(p_anc - pt[None, :], axis=-1)
            val = _huber_loss(d_pred - d_obs, delta=0.15)
            if val < best_val:
                best_val = val
                best_g = g_try

        def obj(g_try):
            zt = intercept[i] - g_try / proj[i]
            pt = _unproj(tip[i, 0], tip[i, 1], zt)
            d_pred = np.linalg.norm(p_anc - pt[None, :], axis=-1)
            return _huber_loss(d_pred - d_obs, delta=0.12)

        res = minimize_scalar(obj, bounds=(max(0.0, best_g - 0.25), min(5.8, best_g + 0.25)), method="bounded")
        gap_side[i] = float(res.x)

    # 2. Fit per-frame quadratic blade profile to knife stereo pixels (no exponential tip bend)
    v_grid, u_grid = np.indices((80, 96), dtype=np.float64)
    quad_params = np.full((n, 3), np.nan, dtype=np.float64)
    for i in range(n):
        du, dv = shaft[i] - tip[i]
        L = max(np.hypot(du, dv), 1e-6)
        s = ((u_grid - tip[i, 0]) * du + (v_grid - tip[i, 1]) * dv) / (L * L)
        km = (mask[i] == 1) & (depth[i] > 0) & (s >= 0.0) & (s <= 1.05)
        if np.sum(km) >= 12:
            sk = s[km]
            zk = depth[i][km]
            X = np.column_stack([np.ones_like(sk), sk, sk * sk])
            w = np.ones_like(zk)
            p = np.array([np.median(zk), -2.0, 0.0], dtype=np.float64)
            for _ in range(5):
                sw = np.sqrt(w)
                p, *_ = np.linalg.lstsq(X * sw[:, None], zk * sw, rcond=None)
                res = zk - X @ p
                sig = max(1.4826 * np.median(np.abs(res)), 0.1)
                w = np.where(np.abs(res) <= 1.5 * sig, 1.0, 1.5 * sig / np.maximum(np.abs(res), 1e-9))
            quad_params[i] = p

    idx = np.arange(n)
    for k in range(3):
        good = np.isfinite(quad_params[:, k])
        if np.any(good):
            quad_params[:, k] = np.interp(idx, idx[good], quad_params[good, k])
        else:
            quad_params[:, k] = 35.0 if k == 0 else 0.0

    # Smooth quadratic shape slopes a1, a2
    if n >= 9:
        quad_params[:, 1] = savgol_filter(quad_params[:, 1], 9, 2)
        quad_params[:, 2] = savgol_filter(quad_params[:, 2], 9, 2)

    # 3. Estimate single constant knife stereo offset across the clip to bridge side outages
    z_tip_side = intercept - gap_side / proj
    have_both = np.isfinite(z_tip_side)
    if np.any(have_both):
        const_offset = float(np.median(quad_params[have_both, 0] - z_tip_side[have_both]))
    else:
        const_offset = 0.0

    z_tip_stereo = quad_params[:, 0] - const_offset
    gap_stereo = np.clip((intercept - z_tip_stereo) * proj, 0.0, 5.8)

    # Fill side outages using stereo-predicted gap, then smooth gap mildly
    gap_final = np.where(np.isfinite(gap_side), gap_side, gap_stereo)
    if n >= 7:
        gap_final = np.clip(savgol_filter(gap_final, 7, 2), 0.0, 5.95)
    else:
        gap_final = np.clip(gap_final, 0.0, 5.95)

    z_tip_final = intercept - gap_final / proj
    z_out = z_tip_final[:, None] + quad_params[:, 1:2] * STATIONS[None, :] + quad_params[:, 2:3] * (STATIONS[None, :] ** 2)
    return np.clip(z_out, 10.0, 65.0)
