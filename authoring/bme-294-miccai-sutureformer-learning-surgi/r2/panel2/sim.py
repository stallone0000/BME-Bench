"""Independent hidden physical simulator for endoscopic curved-needle forecasting.

Strictly derived from CONTRACT.md for blind independent verification.
Generates weak-perspective endoscopic RGB crops, natural-spline annotations,
24 frontoparallel calibration jig tracks (radius + contact displacement),
3-bridge pre-drive indentation pulses with drift and impulsive errors, and
continuous unrounded ground-truth tip trajectories across four mechanical
fixture regimes and diverse optical/kinematic operating conditions.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

IMG_W = 1264
IMG_H = 902
CROP_SIZE = 128
HALF_CROP = 64

REGIME_NAMES = (
    "early_yield",
    "late_drag",
    "elastic_recoil",
    "shear_retention",
)

# Diverse optical/kinematic operating profiles crossed with every fixture regime
_OPTICAL_PROFILES = (
    # (tilt_lo, tilt_hi, vel_lo, vel_hi, osc_lo, osc_hi, gain_hi, res_hi, exp_lo, exp_hi, blur_hi, noise_lo, noise_hi, spec_max, occ_p, border)
    (0.76, 1.00, 0.25, 0.95, 0.4, 1.4, 0.035, 0.025, 0.93, 1.08, 0.40, 2.0, 4.5, 1, 0.00, False),  # clean nominal
    (0.45, 0.58, 0.30, 1.10, 0.5, 1.8, 0.045, 0.030, 0.90, 1.10, 0.50, 2.5, 5.5, 2, 0.00, False),  # steep tilt
    (0.62, 0.96, 1.35, 1.98, 0.7, 2.2, 0.045, 0.030, 0.90, 1.10, 0.50, 2.5, 5.5, 2, 0.00, False),  # fast tissue drift
    (0.62, 0.96, 0.40, 1.30, 2.7, 3.98, 0.045, 0.030, 0.90, 1.10, 0.45, 2.5, 5.5, 2, 0.00, False), # large oscillation
    (0.55, 0.90, 1.25, 1.96, 2.4, 3.92, 0.050, 0.034, 0.88, 1.12, 0.50, 2.5, 6.0, 2, 0.00, False), # coupled drift+osc
    (0.60, 0.95, 0.40, 1.30, 0.6, 2.2, 0.055, 0.036, 0.90, 1.10, 0.45, 2.5, 5.0, 2, 0.00, False),  # strong rate var
    (0.56, 0.88, 0.40, 1.30, 0.8, 2.2, 0.062, 0.038, 0.90, 1.12, 0.45, 2.5, 5.0, 2, 0.00, False),  # heavy gain/res
    (0.60, 0.95, 0.40, 1.30, 0.7, 2.3, 0.045, 0.030, 0.82, 0.95, 0.42, 5.0, 9.0, 2, 0.00, False),  # low exp / high noise
    (0.60, 0.94, 0.50, 1.40, 0.7, 2.3, 0.045, 0.030, 0.88, 1.12, 0.92, 2.5, 5.5, 2, 0.00, False),  # defocus blur
    (0.58, 0.92, 0.50, 1.40, 0.8, 2.4, 0.045, 0.030, 1.02, 1.18, 0.45, 2.5, 5.5, 6, 0.00, False),  # wet specular glare
    (0.58, 0.92, 0.40, 1.40, 0.8, 2.4, 0.045, 0.030, 0.88, 1.12, 0.50, 2.5, 6.0, 3, 0.85, False),  # transient occlusion
    (0.54, 0.82, 0.70, 1.55, 1.1, 2.6, 0.050, 0.032, 0.86, 1.14, 0.60, 3.0, 6.5, 4, 0.35, True),   # border + combined
)


def _build_tissue_bank(seed: int = 20260923, n_textures: int = 64, size: int = 320) -> np.ndarray:
    """Pre-synthesize a bank of richly textured red-brown mucosa canvases (RGB float32)."""
    rng = np.random.default_rng(seed)
    bank = np.empty((n_textures, size, size, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    for i in range(n_textures):
        base = np.array([
            rng.uniform(124.0, 156.0),
            rng.uniform(54.0, 76.0),
            rng.uniform(46.0, 68.0),
        ], dtype=np.float32)

        n_coarse = rng.standard_normal((size, size)).astype(np.float32)
        n_coarse = cv2.GaussianBlur(n_coarse, (0, 0), sigmaX=rng.uniform(9.0, 13.0))
        n_coarse /= max(float(n_coarse.std()), 1e-6)

        n_med = rng.standard_normal((size, size)).astype(np.float32)
        n_med = cv2.GaussianBlur(n_med, (0, 0), sigmaX=rng.uniform(2.8, 4.5))
        n_med /= max(float(n_med.std()), 1e-6)

        n_fine = rng.standard_normal((size, size)).astype(np.float32)
        n_fine = cv2.GaussianBlur(n_fine, (0, 0), sigmaX=rng.uniform(1.0, 1.6))
        n_fine /= max(float(n_fine.std()), 1e-6)

        ang = rng.uniform(0.0, math.pi)
        freq = rng.uniform(0.09, 0.17)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        fibers = np.sin((xx * math.cos(ang) + yy * math.sin(ang)) * freq + phase) * rng.uniform(3.5, 7.5)

        vessel_canvas = np.zeros((size, size), dtype=np.float32)
        for _ in range(int(rng.integers(7, 14))):
            p0 = rng.uniform(0, size, size=2)
            v_ang = rng.uniform(0, 2.0 * math.pi)
            pts = [p0]
            for _ in range(9):
                v_ang += rng.uniform(-0.35, 0.35)
                pts.append(pts[-1] + np.array([math.cos(v_ang), math.sin(v_ang)]) * rng.uniform(12.0, 24.0))
            pts_i = np.rint(np.asarray(pts)).astype(np.int32)
            cv2.polylines(
                vessel_canvas,
                [pts_i],
                False,
                float(rng.uniform(12.0, 22.0)),
                int(rng.integers(1, 3)),
                cv2.LINE_AA,
            )
        vessel_canvas = cv2.GaussianBlur(vessel_canvas, (0, 0), sigmaX=1.2)

        tex = np.empty((size, size, 3), dtype=np.float32)
        lum = (
            rng.uniform(13.0, 20.0) * n_coarse
            + rng.uniform(10.0, 16.0) * n_med
            + rng.uniform(6.0, 10.0) * n_fine
            + fibers
        )
        tex[:, :, 0] = base[0] + 1.10 * lum - 0.85 * vessel_canvas
        tex[:, :, 1] = base[1] + 0.70 * lum - 1.05 * vessel_canvas
        tex[:, :, 2] = base[2] + 0.60 * lum - 1.00 * vessel_canvas
        bank[i] = np.clip(tex, 16.0, 215.0)
    return bank


_TISSUE_BANK: np.ndarray | None = None
_NOISE_BANK: np.ndarray | None = None
_YY_C, _XX_C = np.mgrid[0:CROP_SIZE, 0:CROP_SIZE].astype(np.float32)
_ALPHA_GRID = np.linspace(0.0, math.pi, 76, dtype=np.float64)


def get_tissue_bank() -> np.ndarray:
    global _TISSUE_BANK
    if _TISSUE_BANK is None:
        _TISSUE_BANK = _build_tissue_bank()
    return _TISSUE_BANK


def get_noise_bank() -> np.ndarray:
    global _NOISE_BANK
    if _NOISE_BANK is None:
        rng = np.random.default_rng(20260929)
        _NOISE_BANK = rng.standard_normal((512, 512, 3), dtype=np.float32)
    return _NOISE_BANK


def _c1_ramp(tau: np.ndarray, center: np.ndarray, width: float) -> np.ndarray:
    """Smooth C1 cubic Hermite ramp in [0, 1] centered at `center` with total span `width`."""
    z = np.clip(0.5 + (tau[None, :] - center) / max(width, 1e-4), 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def _sample_nominal_angle(rng: np.random.Generator, L: int, total_rot: float) -> np.ndarray:
    """Generate smooth monotonically increasing nominal angle theta_nom[0..L-1] in [0, total_rot]."""
    grid = np.linspace(0.0, 1.0, 129, dtype=np.float64)
    mode = int(rng.integers(0, 3))
    c1 = float(rng.uniform(-0.20, 0.20))
    c2 = float(rng.uniform(-0.14, 0.14))
    rate = 1.0 + c1 * np.cos(math.pi * grid) + c2 * np.cos(2.0 * math.pi * grid)
    if mode == 1:
        # Smooth mid-stroke deceleration
        uc = float(rng.uniform(0.32, 0.68))
        sc = float(rng.uniform(0.15, 0.24))
        rate -= float(rng.uniform(0.30, 0.50)) * np.exp(-0.5 * ((grid - uc) / sc) ** 2)
    elif mode == 2:
        # Smooth mid-stroke acceleration
        uc = float(rng.uniform(0.32, 0.68))
        sc = float(rng.uniform(0.15, 0.24))
        rate = 0.85 + c1 * np.cos(math.pi * grid) + float(rng.uniform(0.32, 0.52)) * np.exp(-0.5 * ((grid - uc) / sc) ** 2)
    rate = np.clip(rate, 0.25, None)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[:-1] + rate[1:]))])
    cum /= cum[-1]
    tau = np.linspace(0.0, 1.0, L, dtype=np.float64)
    return total_rot * np.interp(tau, grid, cum)


def _synthesize_fixture_panel(
    rng: np.random.Generator,
    regime: str,
    tau: np.ndarray,
    theta_nom: np.ndarray,
    extreme_spikes: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize 25 strokes (24 cal + 1 test) with 3-bridge probes and coupled nonlinear load dynamics.

    Returns:
        probe: [25, 21, 3] float32 pre-drive strain bridge pulses
        theta_panel: [25, L] float64 angular progress including fixture load (before individual gain/residual)
        disp_panel: [25, L, 2] float64 contact center displacements in jig pixels
    """
    # 3-axis independent preload state per stroke in [-1, 1]^3
    preload = rng.uniform(-1.0, 1.0, size=(25, 3))

    # Common setup mounting, gain, and cross-axis mixing into 3 strain bridges
    M_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    gains = rng.uniform(0.80, 1.22, size=(1, 3))
    bridge_step = (preload @ M_rot) * gains  # [25, 3], O(1) instrument units

    # Pre-drive standardized indentation pulse: 0-6 rest, 7-13 indented, 14-20 rest
    t_s = np.linspace(-1.0, 1.0, 21, dtype=np.float64)
    pulse = np.zeros(21, dtype=np.float64)
    pulse[7:14] = 1.0
    offsets = rng.normal(0.0, 1.15, size=(25, 1, 3))
    drifts = rng.normal(0.0, 0.24, size=(25, 1, 3))
    noise = rng.normal(0.0, 0.036, size=(25, 21, 3))
    probe = offsets + t_s[None, :, None] * drifts + pulse[None, :, None] * bridge_step[:, None, :] + noise

    # Occasional large impulsive errors
    sp_p = 0.075 if extreme_spikes else 0.042
    sp_mask = rng.random(probe.shape) < sp_p
    if sp_mask.any():
        sp_std = 6.0 if extreme_spikes else 1.4
        probe = np.where(sp_mask, probe + rng.normal(0.0, sp_std, size=probe.shape), probe)

    # Strong nonlinear cross-axis coupling + quadratic relaxation mode (makes linear transfer models fail)
    p1, p2, p3 = preload[:, 0], preload[:, 1], preload[:, 2]
    primary_nl = np.column_stack([
        p1 + 0.85 * p2 * p3,
        p2 + 0.80 * p1 * p3,
        p3 + 0.90 * p1 * p2,
    ])
    secondary_nl = np.column_stack([
        p2 * p2 - p3 * p3,
        p1 * p1 - p2 * p2,
        p3 * p3 - p1 * p1,
    ])
    # Repetition noise at matched preload
    primary_nl += rng.normal(0.0, 0.032, size=primary_nl.shape)
    secondary_nl += rng.normal(0.0, 0.015, size=secondary_nl.shape)

    # Regime-specific mechanical envelopes (approach -> engagement -> release/recoil)
    if regime == "early_yield":
        t_eng, w_eng = 0.47, float(rng.uniform(0.37, 0.45))
        t_rel, w_rel = 0.74, float(rng.uniform(0.32, 0.40))
        rebound, twist_s, shear_s, sec_w = 0.46, 0.32, 6.4, 0.65
    elif regime == "late_drag":
        t_eng, w_eng = 0.65, float(rng.uniform(0.37, 0.45))
        t_rel, w_rel = 0.92, float(rng.uniform(0.32, 0.40))
        rebound, twist_s, shear_s, sec_w = 0.20, 0.35, 6.0, 0.62
    elif regime == "elastic_recoil":
        t_eng, w_eng = 0.54, float(rng.uniform(0.37, 0.45))
        t_rel, w_rel = 0.81, float(rng.uniform(0.33, 0.41))
        rebound, twist_s, shear_s, sec_w = 1.18, 0.29, 6.4, 0.64
    elif regime == "shear_retention":
        t_eng, w_eng = 0.56, float(rng.uniform(0.37, 0.45))
        t_rel, w_rel = 0.85, float(rng.uniform(0.32, 0.40))
        rebound, twist_s, shear_s, sec_w = 0.32, 0.23, 8.0, 0.64
    else:
        raise ValueError(f"Unknown regime: {regime}")

    c_eng = t_eng + float(rng.uniform(-0.034, 0.034)) + rng.normal(0.0, 0.005, size=(25, 1))
    c_rel = t_rel + float(rng.uniform(-0.034, 0.034)) + rng.normal(0.0, 0.005, size=(25, 1))
    e_eng = _c1_ramp(tau, c_eng, w_eng)
    e_rel = _c1_ramp(tau, c_rel, w_rel)

    # Combine engagement, recoil, and quadratic release modes in unknown fixture principal frame
    Q_fix, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    raw_mode = (
        (e_eng - rebound * e_rel)[:, :, None] * primary_nl[:, None, :]
        + (sec_w * e_rel)[:, :, None] * secondary_nl[:, None, :]
    )
    # Smooth saturation at extremes keeping load within CONTRACT limits (<= 0.6 rad, <= 14 px)
    proj_mode = raw_mode @ Q_fix
    abs_m = np.abs(proj_mode)
    excess = np.maximum(0.0, abs_m - 1.35)
    mode = np.sign(proj_mode) * (np.minimum(abs_m, 1.35) + 0.30 * np.tanh(excess / 0.30))
    mode[:, 0, :] = 0.0

    # Angular progress (preserving non-negative baseline forward advance)
    desired = theta_nom[None, :] + twist_s * mode[:, :, 0]
    theta_panel = np.maximum.accumulate(desired - 0.08 * tau[None, :], axis=1) + 0.08 * tau[None, :]
    theta_panel[:, 0] = 0.0

    disp_panel = shear_s * mode[:, :, 1:]  # [25, L, 2]
    disp_panel = np.clip(disp_panel, -13.9, 13.9)
    disp_panel[:, 0, :] = 0.0

    return probe.astype(np.float32), theta_panel, disp_panel


def _apply_individual_timing(
    rng: np.random.Generator,
    tau: np.ndarray,
    theta_base: np.ndarray,
    gain_hi: float,
    res_hi: float,
) -> np.ndarray:
    """Apply individual angular gain (within +/-7%) and smooth residual (<= 0.05 rad)."""
    g = 1.0 + float(rng.uniform(-gain_hi, gain_hi))
    g = float(np.clip(g, 0.93, 1.07))
    a1 = float(rng.normal(0.0, 1.0))
    a2 = float(rng.normal(0.0, 0.16))
    a3 = float(rng.normal(0.0, 0.42))
    raw = a1 * np.sin(math.pi * tau) + a2 * np.sin(2.0 * math.pi * tau) + a3 * 0.5 * (1.0 - np.cos(math.pi * tau))
    pk = float(np.max(np.abs(raw)))
    amp = float(rng.uniform(0.0, res_hi))
    res = (raw * (amp / pk)) if pk > 1e-9 else np.zeros_like(tau)
    res[0] = 0.0
    res = np.clip(res, -0.05, 0.05)
    out = g * theta_base + res
    out[0] = 0.0
    return out


def _compute_annotations(true_xy: np.ndarray, n_obs: int, spacing: int) -> Tuple[np.ndarray, np.ndarray]:
    """Rounded observed keyframes + coordinate-wise natural cubic spline through observed pins only."""
    kf_times = np.arange(0, n_obs, spacing, dtype=np.int32)
    kf_xy = np.rint(true_xy[kf_times])  # IEEE ties-to-even
    cs_x = CubicSpline(kf_times.astype(np.float64), kf_xy[:, 0], bc_type="natural")
    cs_y = CubicSpline(kf_times.astype(np.float64), kf_xy[:, 1], bc_type="natural")
    t_obs = np.arange(n_obs, dtype=np.float64)
    ann_x = np.rint(cs_x(t_obs)).astype(np.int32)
    ann_y = np.rint(cs_y(t_obs)).astype(np.int32)
    xy = np.stack([ann_x, ann_y], axis=-1)
    conf = np.full(n_obs, 0.9, dtype=np.float32)
    conf[kf_times] = 1.0
    return xy, conf


def _render_crops(
    xy: np.ndarray,
    C_obs: np.ndarray,
    d_obs: np.ndarray,
    theta_obs: np.ndarray,
    A: np.ndarray,
    R: float,
    v_tissue: np.ndarray,
    prof: Tuple[object, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Render N observed 128x128 RGB crops with translating tissue, metallic shank, and visual artifacts."""
    (_, _, _, _, _, _, _, _, exp_lo, exp_hi, blur_hi, noise_lo, noise_hi, spec_max, occ_p, _) = prof
    bank = get_tissue_bank()
    tex = bank[int(rng.integers(0, len(bank)))]
    if rng.random() < 0.5:
        tex = tex[::-1, :, :]
    if rng.random() < 0.5:
        tex = tex[:, ::-1, :]
    if rng.random() < 0.5:
        tex = np.transpose(tex, (1, 0, 2))
    tex = np.ascontiguousarray(tex)
    tex_h, tex_w = tex.shape[:2]

    origin_xy = xy[0].astype(np.float64) - np.array([tex_w * 0.5, tex_h * 0.5])
    n_obs = len(xy)
    frames = np.empty((n_obs, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)

    exp_gain = float(rng.uniform(float(exp_lo), float(exp_hi)))
    exp_bias = float(rng.uniform(-4.0, 4.0))
    blur_sigma = float(rng.uniform(0.0, float(blur_hi))) if float(blur_hi) > 0.0 else 0.0
    noise_sigma = float(rng.uniform(float(noise_lo), float(noise_hi)))

    # Bright slightly-blue metallic shank consistent with CONTRACT.md and smoke.py (190, 211, 232)
    b_val = float(rng.uniform(224.0, 246.0))
    g_val = b_val - float(rng.uniform(14.0, 24.0))
    r_val = g_val - float(rng.uniform(16.0, 28.0))
    shank_rgb = (r_val, g_val, b_val)
    shank_hi = (min(238.0, r_val + 14.0), min(248.0, g_val + 16.0), min(255.0, b_val + 16.0))

    # Small specular spots anchored on wet tissue
    n_spec = int(rng.integers(0, int(spec_max) + 1)) if int(spec_max) > 0 else 0
    spec_pos_tex = rng.uniform(36.0, tex_w - 36.0, size=(n_spec, 2)) if n_spec > 0 else np.empty((0, 2))
    spec_rad = rng.uniform(1.4, 3.0, size=n_spec) if n_spec > 0 else np.empty((0,))
    spec_amp = rng.uniform(45.0, 95.0, size=n_spec) if n_spec > 0 else np.empty((0,))

    # Transient tool occlusion on 1-2 frames
    occ_frames = set()
    if rng.random() < float(occ_p):
        n_occ = int(rng.integers(1, min(3, n_obs)))
        occ_frames = set(int(i) for i in rng.choice(n_obs, size=n_occ, replace=False))
    occ_side = int(rng.integers(0, 4))
    occ_width = int(rng.integers(10, 17))

    alpha_grid = _ALPHA_GRID
    noise_bank = get_noise_bank()
    nb_lim = noise_bank.shape[0] - CROP_SIZE

    for t in range(n_obs):
        ax, ay = int(xy[t, 0]), int(xy[t, 1])
        tx0 = float(ax - HALF_CROP) - float(v_tissue[0] * t) - float(origin_xy[0])
        ty0 = float(ay - HALF_CROP) - float(v_tissue[1] * t) - float(origin_xy[1])
        tx0 = tx0 % (tex_w - CROP_SIZE - 4) + 2.0
        ty0 = ty0 % (tex_h - CROP_SIZE - 4) + 2.0

        crop = cv2.getRectSubPix(tex, (CROP_SIZE, CROP_SIZE), (tx0 + 63.5, ty0 + 63.5))

        # Specular glare blobs on tissue
        for s_idx in range(n_spec):
            sx = float(spec_pos_tex[s_idx, 0]) - tx0
            sy = float(spec_pos_tex[s_idx, 1]) - ty0
            rad = float(spec_rad[s_idx])
            r_box = int(math.ceil(3.2 * rad))
            x0 = max(0, int(math.floor(sx)) - r_box)
            x1 = min(CROP_SIZE, int(math.ceil(sx)) + r_box + 1)
            y0 = max(0, int(math.floor(sy)) - r_box)
            y1 = min(CROP_SIZE, int(math.ceil(sy)) + r_box + 1)
            if x0 < x1 and y0 < y1:
                r2 = (_XX_C[y0:y1, x0:x1] - sx) ** 2 + (_YY_C[y0:y1, x0:x1] - sy) ** 2
                blob = np.float32(spec_amp[s_idx]) * np.exp(np.float32(-0.5 / (rad * rad)) * r2)
                crop[y0:y1, x0:x1] += blob[:, :, None]

        # Curved bright slightly-blue metallic half-circle shank (~3px thick, subpixel AA)
        ang = theta_obs[t] - alpha_grid
        jig_pts = d_obs[t][None, :] + R * np.stack([np.cos(ang), np.sin(ang)], axis=-1)
        img_pts = C_obs[t][None, :] + jig_pts @ A.T
        crop_pts = img_pts - np.array([ax - HALF_CROP, ay - HALF_CROP], dtype=np.float64)
        pts_q = np.rint(crop_pts * 16.0).astype(np.int32).reshape(-1, 1, 2)

        crop_u8 = np.clip(crop, 0.0, 255.0).astype(np.uint8)
        cv2.polylines(crop_u8, [pts_q], False, shank_rgb, thickness=2, lineType=cv2.LINE_AA, shift=4)
        cv2.polylines(crop_u8, [pts_q], False, shank_hi, thickness=1, lineType=cv2.LINE_AA, shift=4)

        # Transient dark instrument occlusion near edge
        if t in occ_frames:
            tool_col = float(rng.uniform(35.0, 72.0))
            if occ_side == 0:
                p1, p2 = (0, int(rng.integers(8, 42))), (int(rng.integers(32, 70)), 0)
            elif occ_side == 1:
                p1, p2 = (CROP_SIZE - 1, int(rng.integers(8, 42))), (int(rng.integers(58, 96)), 0)
            elif occ_side == 2:
                p1, p2 = (0, int(rng.integers(84, 120))), (int(rng.integers(32, 70)), CROP_SIZE - 1)
            else:
                p1, p2 = (CROP_SIZE - 1, int(rng.integers(84, 120))), (int(rng.integers(58, 96)), CROP_SIZE - 1)
            cv2.line(crop_u8, p1, p2, (tool_col, tool_col + 4.0, tool_col + 8.0), thickness=occ_width, lineType=cv2.LINE_AA)

        crop = crop_u8.astype(np.float32)

        # Exposure + slight flicker
        flicker = float(rng.uniform(0.98, 1.02))
        crop *= np.float32(exp_gain * flicker)
        crop += np.float32(exp_bias)

        # Defocus blur
        if blur_sigma > 0.22:
            crop = cv2.GaussianBlur(crop, (0, 0), sigmaX=blur_sigma)

        # Sensor noise
        nx = int(rng.integers(0, nb_lim))
        ny = int(rng.integers(0, nb_lim))
        nsign = np.float32(noise_sigma if rng.random() < 0.5 else -noise_sigma)
        crop += nsign * noise_bank[ny : ny + CROP_SIZE, nx : nx + CROP_SIZE]
        np.clip(crop, 0.0, 255.0, out=crop)
        crop = crop.astype(np.uint8)

        # Black padding outside native image [0, IMG_W-1] x [0, IMG_H-1]
        x_lo = ax - HALF_CROP
        x_hi = ax + HALF_CROP
        y_lo = ay - HALF_CROP
        y_hi = ay + HALF_CROP
        if x_lo < 0:
            crop[:, : -x_lo] = 0
        if x_hi > IMG_W:
            crop[:, CROP_SIZE - (x_hi - IMG_W) :] = 0
        if y_lo < 0:
            crop[: -y_lo, :] = 0
        if y_hi > IMG_H:
            crop[CROP_SIZE - (y_hi - IMG_H) :, :] = 0

        frames[t] = crop

    return frames


def wrist_panel(seed, regime, L):
    """Separate excitation trials and a live torque-limited wrist.
    Positions are relative to the locked carrier, in arc pixels and jig pixels.
    """
    rng = np.random.default_rng([seed, 871])
    # Principal coupling of the two loaded faces of a backlash joint.
    axes = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    mounts = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    cross = rng.uniform(-.65, .65, (2, 3))
    face = np.stack([axes, axes * np.array([[-.8], [1.25], [-1.]])])
    # Opposing torque and lateral moment arms. A lightly damped return.
    inertia, spring, drive = {
        "early_yield": (.52, .23, 2.45),
        "late_drag": (.68, .17, 1.95),
        "elastic_recoil": (.64, .37, 2.35),
        "shear_retention": (.55, .13, 2.15),
    }[regime]
    drag = inertia + rng.uniform(-.055,.055,3)
    stiffness = spring * rng.uniform(.82,1.18,3)
    scale = drive * rng.uniform(.88,1.12,3)
    # 24 dynamometer sweeps plus the free part of the drive.
    n = 25
    z = rng.uniform(-1,1,(L,n,4))
    active = np.ones((L,n),bool)
    active[:1+5*(L-1)//8,-1] = False
    z[~active] = 0
    for i in range(1,L):
        z[i,:,:3] = .76*z[i,:,:3]+.40*z[i-1,:,:3]
    # The first thrust after release takes up the clearance.
    z[0,:24,3] = rng.choice([-1.,1.],24)*rng.uniform(.65,1,24)
    z[1+5*(L-1)//8,-1,3] = rng.choice([-1.,1.])*rng.uniform(.65,1)
    threshold = rng.uniform(.32,.53)
    flank = np.zeros(n, dtype=int)
    position = np.zeros((n,3))
    velocity = position.copy()
    truth = []
    for raw, on in zip(z,active):
        thrust = raw[:,3]
        flank = np.where(abs(thrust)>threshold, thrust>0, flank).astype(int)
        load = raw[:,:3] @ mounts
        torque = load + cross[flank]*np.roll(load,1,1)*np.roll(load,2,1)
        effort = np.einsum('ni,nij->nj', torque, face[flank])
        velocity = drag*velocity - stiffness*position + scale*effort
        velocity += rng.normal(0,.045,velocity.shape)
        velocity[~on] = 0
        position += velocity
        truth.append(position.copy())
    reference = rng.normal(0,.55,(L,n,1,4))
    samples = np.concatenate([np.broadcast_to(reference,(L,n,5,4)),
                              reference + np.broadcast_to(z[:,:,None],(L,n,5,4))],axis=2)
    samples += rng.normal(0,.035,samples.shape)
    samples += (rng.random(samples.shape)<.04)*rng.normal(0,1.8,samples.shape)
    samples = samples.transpose(1,0,2,3).astype('f')
    trace = np.array(truth).transpose(1,0,2)
    encoder = trace[:-1] + rng.normal(0,.04,trace[:-1].shape)
    return samples[:-1], encoder.astype('f'), samples[-1], trace[-1]


def generate_movie(
    seed: int,
    regime: str,
    spacing: int,
    cut_kf: int,
    force_edge_pad: bool = False,
    extreme_spikes: bool = False,
    force_radius: float | None = None,
    force_minor_ratio: float | None = None,
) -> Tuple[Tuple[np.ndarray, ...], Dict[str, object]]:
    """Generate one complete movie record plus hidden ground truth strictly per CONTRACT.md."""
    rng = np.random.default_rng(seed)
    prof = _OPTICAL_PROFILES[int(rng.integers(0, len(_OPTICAL_PROFILES)))]
    (tilt_lo, tilt_hi, vel_lo, vel_hi, osc_lo, osc_hi, gain_hi, res_hi, _, _, _, _, _, _, _, near_border) = prof

    L = 8 * spacing + 1
    n_obs = (2 * spacing + 1) if cut_kf == 3 else (5 * spacing + 1)
    n_pred = L - n_obs
    tau = np.linspace(0.0, 1.0, L, dtype=np.float64)

    R = float(force_radius) if force_radius is not None else float(rng.uniform(24.0, 30.0))

    # Weak-perspective linear projection A with singular values (1, r), r in [0.45, 1.0]
    r_minor = float(force_minor_ratio) if force_minor_ratio is not None else float(rng.uniform(float(tilt_lo), float(tilt_hi)))
    psi = float(rng.uniform(0.0, 2.0 * math.pi))
    chi = float(rng.uniform(0.0, 2.0 * math.pi))
    hand = float(rng.choice([-1.0, 1.0]))
    U = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]], dtype=np.float64)
    V = np.array([[math.cos(chi), -math.sin(chi)], [math.sin(chi), math.cos(chi)]], dtype=np.float64)
    A = U @ np.diag([1.0, hand * r_minor]) @ V.T

    # Nominal angular program and 25-stroke compliant fixture panel
    total_rot = float(rng.uniform(2.05, 2.90))
    theta_nom = _sample_nominal_angle(rng, L, total_rot)
    probe, theta_panel, disp_panel = _synthesize_fixture_panel(rng, regime, tau, theta_nom, extreme_spikes=extreme_spikes)

    # 24 calibration tracks with mild repetition variation and specified measurement noise
    bank = np.empty((24, L, 2), dtype=np.float32)
    displacements = np.empty((24, L, 2), dtype=np.float32)
    for j in range(24):
        th_j = _apply_individual_timing(rng, tau, theta_panel[j], float(gain_hi) * 0.22, float(res_hi) * 0.28)
        rad_j = R * np.stack([np.cos(th_j), np.sin(th_j)], axis=-1)
        bank[j] = (rad_j + rng.normal(0.0, 0.15, size=(L, 2))).astype(np.float32)
        displacements[j] = (disp_panel[j] + rng.normal(0.0, 0.09, size=(L, 2))).astype(np.float32)

    # Test drive mechanics
    theta_test = _apply_individual_timing(rng, tau, theta_panel[24], float(gain_hi), float(res_hi))
    sweeps, enc, live, flex = wrist_panel(seed, regime, L)
    theta_test += flex[:,0]/R
    d_test = disp_panel[24] + flex[:,1:]

    # Constant tissue translation (<= 2 px/frame) + single-cycle sinusoidal oscillation (<= 4 px)
    v_speed = float(rng.uniform(float(vel_lo), float(vel_hi)))
    v_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    v_tissue = np.array([v_speed * math.cos(v_ang), v_speed * math.sin(v_ang)], dtype=np.float64)

    osc_amp = float(rng.uniform(float(osc_lo), float(osc_hi)))
    osc_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    osc_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    osc_axis = np.array([math.cos(osc_ang), math.sin(osc_ang)], dtype=np.float64)

    t_frames = np.arange(L, dtype=np.float64)
    use_edge = force_edge_pad or bool(near_border)
    if use_edge:
        edge = int(rng.integers(0, 4))
        if edge == 0:
            v_tissue[0] = abs(v_tissue[0]) * 0.5
            C0 = np.array([float(rng.uniform(52.0, 62.0)), float(rng.uniform(160.0, IMG_H - 160.0))], dtype=np.float64)
        elif edge == 1:
            v_tissue[0] = -abs(v_tissue[0]) * 0.5
            C0 = np.array([float(rng.uniform(IMG_W - 63.0, IMG_W - 53.0)), float(rng.uniform(160.0, IMG_H - 160.0))], dtype=np.float64)
        elif edge == 2:
            v_tissue[1] = abs(v_tissue[1]) * 0.5
            C0 = np.array([float(rng.uniform(160.0, IMG_W - 160.0)), float(rng.uniform(52.0, 62.0))], dtype=np.float64)
        else:
            v_tissue[1] = -abs(v_tissue[1]) * 0.5
            C0 = np.array([float(rng.uniform(160.0, IMG_W - 160.0)), float(rng.uniform(IMG_H - 63.0, IMG_H - 53.0))], dtype=np.float64)
    else:
        margin_x = 120.0 + abs(v_tissue[0]) * L
        margin_y = 120.0 + abs(v_tissue[1]) * L
        C0 = np.array([
            float(rng.uniform(margin_x, IMG_W - margin_x)),
            float(rng.uniform(margin_y, IMG_H - margin_y)),
        ], dtype=np.float64)

    C = C0[None, :] + t_frames[:, None] * v_tissue[None, :] + (osc_amp * np.sin(2.0 * math.pi * tau + osc_phase))[:, None] * osc_axis[None, :]
    tip_jig = d_test + R * np.stack([np.cos(theta_test), np.sin(theta_test)], axis=-1)
    true_xy = C + tip_jig @ A.T

    # Keep border views independent of the subsequent load.
    # Inward drift and > 65 px clearance at the edge.
    if use_edge:
        axis = edge // 2
        shift = 20. if edge % 2 == 0 else -20.
        C[:,axis] += shift
        true_xy[:,axis] += shift
    assert ((true_xy >= 0) & (true_xy <= [1263,901])).all()
    
    xy, conf = _compute_annotations(true_xy, n_obs, spacing)
    rgb = _render_crops(xy, C[:n_obs], d_test[:n_obs], theta_test[:n_obs], A, R, v_tissue, prof, rng)

    record = (rgb, xy, conf, bank, probe, displacements, sweeps, enc)
    meta = {
        "live": live[n_obs:],
        "true_xy": true_xy.astype(np.float64),
        "p0": xy[-1].astype(np.float64),
        "n_obs": n_obs,
        "n_pred": n_pred,
        "spacing": spacing,
        "cut_kf": cut_kf,
        "regime": regime,
        "seed": seed,
    }
    return record, meta


def build_scored_schedule(master_seed: int = 96173854) -> List[Dict[str, object]]:
    """Build deterministic schedule of 3072 movies (768 per regime, balanced cuts & spacings)."""
    rng = np.random.default_rng(master_seed)
    items: List[Dict[str, object]] = []
    idx = 0
    for r_i, regime in enumerate(REGIME_NAMES):
        for spacing in (2, 3):
            for cut_kf in (3, 6):
                for k in range(192):  # 192 * 4 = 768 per regime
                    seed = int(master_seed * 4096 + idx)
                    items.append({
                        "idx": idx,
                        "seed": seed,
                        "regime": regime,
                        "spacing": spacing,
                        "cut_kf": cut_kf,
                    })
                    idx += 1
    order = rng.permutation(len(items))
    return [items[int(i)] for i in order]
