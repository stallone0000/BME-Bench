import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import minimize_scalar
from scipy.signal import savgol_filter
from prepare import FOCAL, PRINCIPAL

STATIONS = np.array([0.0, 0.08, 0.2, 0.4, 0.7, 1.0], dtype=np.float64)


def _unproj(u, v, z):
    return np.stack([(u - PRINCIPAL[0]) / FOCAL * z, (v - PRINCIPAL[1]) / FOCAL * z, z], axis=-1)


def _log_loss(r, s=0.18):
    return np.sum(np.log1p((r / s) ** 2))


def profile(c, coeff, ranges, rows):
    n = len(rows)
    tip = c['tip']
    shaft = c['shaft']
    anchors = c['anchors']
    depth = c['depth'].astype(np.float64)
    mask = c['mask']

    intercept = np.array([r['intercept'] for r in rows], dtype=np.float64)
    proj = np.array([r['projection'] for r in rows], dtype=np.float64)

    # 1. Per-frame 2-branch 3D range solver with robust Cauchy/log loss
    gap_side = np.full(n, np.nan, dtype=np.float64)
    grid = np.linspace(0.0, 5.2, 105)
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

        zt_g = intercept[i] - grid / proj[i]
        pt_g = _unproj(np.full_like(grid, tip[i, 0]), np.full_like(grid, tip[i, 1]), zt_g)
        dists = np.linalg.norm(p_anc[None, :, :] - pt_g[:, None, :], axis=-1)
        costs = np.sum(np.log1p(((dists - d_obs[None, :]) / 0.16) ** 2), axis=1)
        best_g = float(grid[int(np.argmin(costs))])

        def obj(g_try):
            zt = intercept[i] - g_try / proj[i]
            pt = _unproj(tip[i, 0], tip[i, 1], zt)
            return float(_log_loss(np.linalg.norm(p_anc - pt[None, :], axis=-1) - d_obs, s=0.16))

        res = minimize_scalar(obj, bounds=(max(0.0, best_g - 0.15), min(5.8, best_g + 0.15)), method="bounded")
        gap_side[i] = float(res.x)

    # 2. Per-frame Huber exponential blade fit at nominal lam=0.125, then temporally smoothed
    lam = 0.125
    v_grid, u_grid = np.indices((80, 96), dtype=np.float64)
    params = np.full((n, 4), np.nan, dtype=np.float64)
    for i in range(n):
        du, dv = shaft[i] - tip[i]
        L = max(np.hypot(du, dv), 1e-6)
        s = ((u_grid - tip[i, 0]) * du + (v_grid - tip[i, 1]) * dv) / (L * L)
        km = (mask[i] == 1) & (depth[i] > 0) & (s >= 0.0) & (s <= 1.05)
        if np.sum(km) >= 16:
            sk = s[km]
            zk = depth[i][km]
            X = np.column_stack([np.ones_like(sk), sk, sk * sk, 1.0 - np.exp(-sk / lam)])
            reg = np.diag([0.0, 0.05, 0.2, 0.25])
            w = np.ones_like(zk)
            p = np.array([np.median(zk), -3.5, 0.0, 0.0], dtype=np.float64)
            for _ in range(5):
                WX = X * w[:, None]
                p = np.linalg.solve(WX.T @ X + reg, WX.T @ zk)
                res = zk - X @ p
                sig = max(1.4826 * np.median(np.abs(res)), 0.12)
                w = np.minimum(1.0, (1.5 * sig) / np.maximum(np.abs(res), 1e-6)) ** 2
            params[i] = p

    idx = np.arange(n)
    for k in range(4):
        good = np.isfinite(params[:, k])
        if np.any(good):
            params[:, k] = np.interp(idx, idx[good], params[good, k])
        else:
            params[:, k] = 35.0 if k == 0 else 0.0
    if n >= 11:
        for k in (1, 2, 3):
            params[:, k] = gaussian_filter1d(median_filter(params[:, k], size=5), sigma=2.0)

    # 3. Median-filtered drifting knife stereo offset to bridge outages + mild gap smoothing
    z_tip_side = intercept - gap_side / proj
    have = np.isfinite(z_tip_side)
    if np.any(have):
        raw_off = np.interp(idx, idx[have], params[have, 0] - z_tip_side[have])
        off_smooth = gaussian_filter1d(median_filter(raw_off, size=5), sigma=1.5)
    else:
        off_smooth = np.zeros(n, dtype=np.float64)

    gap_stereo = np.clip((intercept - (params[:, 0] - off_smooth)) * proj, 0.0, 5.8)
    gap_fused = np.where(have, 0.72 * gap_side + 0.28 * gap_stereo, gap_stereo)
    if n >= 7:
        gap_fused = np.clip(savgol_filter(gap_fused, 7, 2), 0.0, 5.95)
    else:
        gap_fused = np.clip(gap_fused, 0.0, 5.95)

    z_tip_final = intercept - gap_fused / proj
    basis = np.column_stack([STATIONS, STATIONS ** 2, 1.0 - np.exp(-STATIONS / lam)])
    z_out = z_tip_final[:, None] + params[:, 1:4] @ basis.T
    return np.clip(z_out, 10.0, 65.0)
