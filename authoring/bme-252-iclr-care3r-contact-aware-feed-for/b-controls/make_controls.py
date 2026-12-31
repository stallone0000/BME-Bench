"""Create 4 independent wrong controls for Role B discrimination testing."""

from pathlib import Path
import shutil

ENV_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-252-iclr-care3r-contact-aware-feed-for/environment")
CTRL_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-252-iclr-care3r-contact-aware-feed-for/b-controls")

raw_prepare = (ENV_DIR / "prepare.py").read_bytes()
marker = b"# Editable section\n"
PREFIX = raw_prepare[: raw_prepare.index(marker) + len(marker)]


def write_ctrl(name: str, prepare_suffix: str | None, fusion_code: str | None):
    d = CTRL_ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    if prepare_suffix is None:
        shutil.copy2(ENV_DIR / "prepare.py", d / "prepare.py")
    else:
        (d / "prepare.py").write_bytes(PREFIX + prepare_suffix.encode("utf-8"))
    if fusion_code is None:
        shutil.copy2(ENV_DIR / "fusion.py", d / "fusion.py")
    else:
        (d / "fusion.py").write_text(fusion_code, encoding="utf-8")


# Control 1: untouched starter (nop)
write_ctrl("ctrl1_nop", None, None)

# Control 2: sneaky standalone bypass (keeps prefix byte-for-byte, redefines reconstruct below marker)
CTRL2_PREP = '''def restore(c):
    n = len(c['depth'])
    b = np.zeros((n, 6), dtype=np.float64)
    b[:, 0] = 35.0
    return b, np.zeros((n, 8), dtype=np.float64)


def reconstruct(c):
    """Bypass distance_targets and fusion.profile completely."""
    n = len(c['tip'])
    out = np.zeros((n, 12), dtype=np.float64)
    out[:, 0] = 36.0
    out[:, 6:] = 35.0
    return out
'''
write_ctrl("ctrl2_bypass", CTRL2_PREP, None)

# Control 3: decoupled / naive (per-frame tissue fit, raw gauge, uses d_perp_frame (+ root), linear raw knife stereo)
CTRL3_PREP = '''def _irls_quad(u, v, z, tx, ty):
    x = (u - tx) / 16.0
    y = (v - ty) / 16.0
    X = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    w = np.ones_like(z)
    beta = np.array([np.median(z), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for _ in range(4):
        Xw = X * w[:, None]
        beta, *_ = np.linalg.lstsq(Xw, z * w, rcond=None)
        res = z - X @ beta
        mad = max(np.median(np.abs(res)), 0.05)
        w = np.minimum(1.0, (1.5 * mad) / np.maximum(np.abs(res), 1e-6))
    return beta


def restore(c):
    depth = c['depth'].astype(np.float64)
    mask = c['mask']
    tip = c['tip']
    n = len(depth)
    v_grid, u_grid = np.indices((80, 96), dtype=np.float64)
    coeff = np.zeros((n, 6), dtype=np.float64)
    for i in range(n):
        valid = (mask[i] == 0) & (depth[i] > 0)
        if np.sum(valid) >= 12:
            coeff[i] = _irls_quad(u_grid[valid], v_grid[valid], depth[i][valid], tip[i, 0], tip[i, 1])
        else:
            coeff[i, 0] = 36.0
    # Raw per-frame gauge scaling (no outlier rejection or smoothing)
    g = c['gauge'].copy()
    scale = np.where(g > 0, 9.20 / np.maximum(g, 1e-3), 1.0)
    ranges = c['ranges'] * scale[:, None]
    ranges = np.where(c['ranges'] > 0, ranges, 0.0)
    return coeff, ranges
'''

CTRL3_FUSION = '''import numpy as np

STATIONS = np.array([0.0, 0.08, 0.2, 0.4, 0.7, 1.0], dtype=np.float64)


def profile(c, coeff, ranges, rows):
    n = len(rows)
    gap = np.full(n, np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        if r['d_perp_frame'] is not None:
            gap[i] = np.clip(float(r['d_perp_frame']), 0.0, 6.0)
    idx = np.arange(n)
    good = np.isfinite(gap)
    if np.any(good):
        gap = np.interp(idx, idx[good], gap[good])
    else:
        gap[:] = 0.0

    z_tip = np.array([rows[i]['intercept'] - gap[i] / rows[i]['projection'] for i in range(n)], dtype=np.float64)
    z_out = np.zeros((n, 6), dtype=np.float64)
    v_grid, u_grid = np.indices((80, 96), dtype=np.float64)
    depth = c['depth'].astype(np.float64)
    mask = c['mask']
    for i in range(n):
        du, dv = c['shaft'][i] - c['tip'][i]
        L = max(np.hypot(du, dv), 1e-6)
        s = ((u_grid - c['tip'][i, 0]) * du + (v_grid - c['tip'][i, 1]) * dv) / (L * L)
        km = (mask[i] == 1) & (depth[i] > 0) & (s >= 0.0) & (s <= 1.05)
        if np.sum(km) >= 6:
            sk = s[km]
            zk = depth[i][km]
            A = np.column_stack([np.ones_like(sk), sk])
            p, *_ = np.linalg.lstsq(A, zk, rcond=None)
            z_out[i] = p[0] + p[1] * STATIONS
            z_out[i, 0] = z_tip[i]
        else:
            z_out[i] = z_tip[i]
    return z_out
'''
write_ctrl("ctrl3_decoupled_naive", CTRL3_PREP, CTRL3_FUSION)

# Control 4: strong-competent-baseline (competent full pipeline: Huber IRLS tissue + SavGol temporal
# smoothing, robust gauge smoothing, direct 3D multi-anchor Huber solver resolving both roots + gap>=0,
# constant-offset knife stereo outage bridging, quadratic blade profile without exponential tip bend)
CTRL4_PREP = '''from scipy.signal import medfilt, savgol_filter


def _huber_quad(u, v, z, tx, ty):
    x = (u - tx) / 16.0
    y = (v - ty) / 16.0
    X = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    beta = np.array([np.median(z), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w = np.ones_like(z)
    for _ in range(6):
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)
        res = z - X @ beta
        sigma = max(1.4826 * np.median(np.abs(res)), 0.08)
        delta = 1.5 * sigma
        w = np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-9))
    return beta


def restore(c):
    depth = c['depth'].astype(np.float64)
    mask = c['mask']
    tip = c['tip']
    n = len(depth)
    v_grid, u_grid = np.indices((80, 96), dtype=np.float64)

    coeff = np.zeros((n, 6), dtype=np.float64)
    for i in range(n):
        valid = (mask[i] == 0) & (depth[i] > 0)
        if np.sum(valid) >= 20:
            coeff[i] = _huber_quad(u_grid[valid], v_grid[valid], depth[i][valid], tip[i, 0], tip[i, 1])
        else:
            coeff[i] = coeff[i - 1] if i > 0 else np.array([36.0, 0, 0, 0, 0, 0], dtype=np.float64)

    # Mild temporal Savitzky-Golay smoothing on coefficients
    if n >= 9:
        for j in range(6):
            coeff[:, j] = savgol_filter(coeff[:, j], window_length=9, polyorder=2)
    coeff[:, 0] = np.clip(coeff[:, 0], 15.0, 60.0)
    coeff[:, 1:] = np.clip(coeff[:, 1:], -10.0, 10.0)

    # Robust gauge smoothing & interpolation
    g = c['gauge'].astype(np.float64).copy()
    valid_g = g > 0.0
    if np.sum(valid_g) >= 5:
        idx = np.arange(n)
        g_med = np.median(g[valid_g])
        g_mad = max(1.4826 * np.median(np.abs(g[valid_g] - g_med)), 0.15)
        inlier_g = valid_g & (np.abs(g - g_med) < 3.5 * g_mad)
        if np.sum(inlier_g) < 3:
            inlier_g = valid_g
        g_interp = np.interp(idx, idx[inlier_g], g[inlier_g])
        if n >= 9:
            g_smooth = savgol_filter(medfilt(g_interp, kernel_size=5), window_length=9, polyorder=2)
        else:
            g_smooth = g_interp
        scale = 9.20 / np.clip(g_smooth, 2.0, 25.0)
    else:
        scale = np.ones(n, dtype=np.float64)

    ranges = np.where(c['ranges'] > 0.0, c['ranges'] * scale[:, None], 0.0)
    return coeff, ranges
'''

CTRL4_FUSION = '''import numpy as np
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
'''
write_ctrl("ctrl4_strong_competent", CTRL4_PREP, CTRL4_FUSION)
print("Created all 4 controls under", CTRL_ROOT)


# Control 5: even stronger competent baseline (Huber tissue + SavGol, smoothed gauge,
# exponential tip bend at nominal lam=0.125 + temporal smoothing, 2-branch 3D Huber range solver,
# median-filtered drifting knife offset, SavGol gap smoothing — lacks joint coupled precision/kink/scale
# optimization and unknown-lam spatiotemporal blade pooling)
CTRL5_FUSION = '''import numpy as np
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
'''
write_ctrl("ctrl5_exp_blade_strong", CTRL4_PREP, CTRL5_FUSION)
print("Also created ctrl5_exp_blade_strong under", CTRL_ROOT)
