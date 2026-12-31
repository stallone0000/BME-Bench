"""Independent adversarial surgical-dissection phantom generator for hidden verification.

Strictly implements the acquisition, geometry, phantom physics, and corruption
contract specified in CONTRACT.md. All 12 regimes (14 clips each, T=64 frames)
are generated deterministically from fixed seeds.
"""

from __future__ import annotations

import numpy as np

FOCAL = 170.0
PRINCIPAL = np.array([47.5, 39.5], dtype=np.float64)
HEIGHT = 80
WIDTH = 96
N_FRAMES = 64
N_ANCHORS = 8
GAUGE_MM = 9.20
STATIONS = np.array([0.0, 0.08, 0.2, 0.4, 0.7, 1.0], dtype=np.float64)

_ANGLES = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
_RING_OFFSETS = np.concatenate(
    [
        np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], axis=-1) * 6.0,
        np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], axis=-1) * 16.0,
    ],
    axis=0,
)
_GRID_V, _GRID_U = np.indices((HEIGHT, WIDTH), dtype=np.float64)


REGIME_SPECS = [
    {
        "name": "R01_nominal_touch_lift",
        "description": "Nominal dissection with repeated touch/lift cycles and mixed stereo/side noise",
        "tilt_range": (1.0, 2.0),
        "curv_range": (0.15, 0.38),
        "bend_range": (0.32, 0.72),
        "scale_drift": (0.04, 0.08),
        "gauge_sigma": 0.120,
        "range_sigma": 0.108,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.11,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.20,
        "tissue_invalid": 0.16,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (0.65, 1.15),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.22,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R02_steep_tilt_ambiguity",
        "description": "Steep tissue slopes (26-42 deg) inducing strong two-root side-camera ambiguity",
        "tilt_range": (2.1, 3.2),
        "curv_range": (0.18, 0.42),
        "bend_range": (0.35, 0.75),
        "scale_drift": (0.04, 0.08),
        "gauge_sigma": 0.115,
        "range_sigma": 0.105,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.10,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.19,
        "tissue_invalid": 0.17,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (0.65, 1.15),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.22,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R03_strong_curvature_dome",
        "description": "High quadratic tissue dome/saddle curvature penalizing planar approximations",
        "tilt_range": (1.1, 2.2),
        "curv_range": (0.50, 0.92),
        "bend_range": (0.35, 0.78),
        "scale_drift": (0.04, 0.08),
        "gauge_sigma": 0.120,
        "range_sigma": 0.108,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.10,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.20,
        "tissue_invalid": 0.17,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (0.65, 1.20),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.22,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R04_contiguous_side_outage",
        "description": "Long contiguous side-camera outages spanning hover and contact transitions",
        "tilt_range": (1.1, 2.2),
        "curv_range": (0.18, 0.42),
        "bend_range": (0.35, 0.75),
        "scale_drift": (0.05, 0.09),
        "gauge_sigma": 0.120,
        "range_sigma": 0.100,
        "range_dropout": 0.16,
        "range_outlier_prob": 0.10,
        "outage_len": (6, 8),
        "n_outages": 2,
        "tissue_pix_sigma": 0.20,
        "tissue_invalid": 0.17,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (0.65, 1.15),
        "knife_pix_sigma": 0.24,
        "knife_invalid": 0.21,
        "distal_loss_prob": 0.26,
        "distal_cut_range": (0.13, 0.20),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R05_gauge_drift_and_noise",
        "description": "Large drifting side-camera range scale with noisy gauge and dropouts",
        "tilt_range": (1.2, 2.3),
        "curv_range": (0.18, 0.44),
        "bend_range": (0.35, 0.78),
        "scale_drift": (0.10, 0.16),
        "gauge_sigma": 0.140,
        "range_sigma": 0.106,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.10,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.20,
        "tissue_invalid": 0.16,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (0.65, 1.15),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.22,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R06_gross_range_corruptions",
        "description": "Heavy gross range outliers and per-frame anchor permutation stress",
        "tilt_range": (1.2, 2.4),
        "curv_range": (0.20, 0.44),
        "bend_range": (0.35, 0.75),
        "scale_drift": (0.05, 0.09),
        "gauge_sigma": 0.120,
        "range_sigma": 0.102,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.19,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.20,
        "tissue_invalid": 0.16,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (0.65, 1.15),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.22,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R07_instrument_offset_drift",
        "description": "Large independent drifting axial stereo offset on the surgical knife",
        "tilt_range": (1.1, 2.3),
        "curv_range": (0.18, 0.44),
        "bend_range": (0.40, 0.85),
        "scale_drift": (0.05, 0.09),
        "gauge_sigma": 0.120,
        "range_sigma": 0.106,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.10,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.20,
        "tissue_invalid": 0.17,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (1.20, 1.80),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.22,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R08_severe_distal_loss",
        "description": "Pronounced positive/negative exponential tip bend with frequent distal depth loss",
        "tilt_range": (1.1, 2.2),
        "curv_range": (0.18, 0.44),
        "bend_range": (0.65, 1.15),
        "scale_drift": (0.05, 0.09),
        "gauge_sigma": 0.120,
        "range_sigma": 0.106,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.10,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.20,
        "tissue_invalid": 0.17,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (0.70, 1.25),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.24,
        "distal_loss_prob": 0.42,
        "distal_cut_range": (0.15, 0.24),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R09_tissue_patchy_and_correlated",
        "description": "Heavy patchy tissue stereo mismatches, high dropout, and correlated offset/tilt drift",
        "tilt_range": (1.1, 2.3),
        "curv_range": (0.20, 0.48),
        "bend_range": (0.35, 0.75),
        "scale_drift": (0.05, 0.09),
        "gauge_sigma": 0.120,
        "range_sigma": 0.106,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.10,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.24,
        "tissue_invalid": 0.25,
        "tissue_patches": (4, 6),
        "tissue_corr_b0": 0.078,
        "tissue_corr_tilt": 0.053,
        "tissue_wave_tilt": 0.030,
        "knife_offset_amp": (0.65, 1.20),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.23,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": False,
        "rapid_kinks": False,
    },
    {
        "name": "R10_heavy_occlusion_and_second_tool",
        "description": "Second surgical instrument and ignored regions occluding tissue and landmarks",
        "tilt_range": (1.2, 2.3),
        "curv_range": (0.22, 0.50),
        "bend_range": (0.35, 0.78),
        "scale_drift": (0.05, 0.09),
        "gauge_sigma": 0.120,
        "range_sigma": 0.106,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.10,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.21,
        "tissue_invalid": 0.19,
        "tissue_patches": (3, 5),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.049,
        "tissue_wave_tilt": 0.029,
        "knife_offset_amp": (0.65, 1.20),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.22,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": True,
        "rapid_kinks": False,
    },
    {
        "name": "R11_rapid_kinks_and_bounces",
        "description": "Frequent contact bounces with sharp touch/release velocity kinks",
        "tilt_range": (1.2, 2.4),
        "curv_range": (0.20, 0.44),
        "bend_range": (0.40, 0.85),
        "scale_drift": (0.05, 0.09),
        "gauge_sigma": 0.120,
        "range_sigma": 0.105,
        "range_dropout": 0.17,
        "range_outlier_prob": 0.10,
        "outage_len": (3, 5),
        "n_outages": 2,
        "tissue_pix_sigma": 0.20,
        "tissue_invalid": 0.17,
        "tissue_patches": (2, 4),
        "tissue_corr_b0": 0.072,
        "tissue_corr_tilt": 0.048,
        "tissue_wave_tilt": 0.028,
        "knife_offset_amp": (0.65, 1.20),
        "knife_pix_sigma": 0.25,
        "knife_invalid": 0.22,
        "distal_loss_prob": 0.28,
        "distal_cut_range": (0.13, 0.21),
        "second_tool": False,
        "rapid_kinks": True,
    },
    {
        "name": "R12_combined_adversarial_stress",
        "description": "Multi-hazard combined stress across tilt, curvature, drift, outages, and occlusion",
        "tilt_range": (1.6, 2.7),
        "curv_range": (0.35, 0.68),
        "bend_range": (0.55, 1.00),
        "scale_drift": (0.08, 0.13),
        "gauge_sigma": 0.130,
        "range_sigma": 0.110,
        "range_dropout": 0.18,
        "range_outlier_prob": 0.13,
        "outage_len": (4, 6),
        "n_outages": 2,
        "tissue_pix_sigma": 0.23,
        "tissue_invalid": 0.23,
        "tissue_patches": (3, 5),
        "tissue_corr_b0": 0.075,
        "tissue_corr_tilt": 0.052,
        "tissue_wave_tilt": 0.030,
        "knife_offset_amp": (0.95, 1.50),
        "knife_pix_sigma": 0.26,
        "knife_invalid": 0.23,
        "distal_loss_prob": 0.34,
        "distal_cut_range": (0.14, 0.22),
        "second_tool": True,
        "rapid_kinks": True,
    },
]


def bilinear_batch(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized float64 bilinear interpolation matching prepare.bilinear."""
    h, w = image.shape
    x = np.clip(xs, 0.0, w - 1.001)
    y = np.clip(ys, 0.0, h - 1.001)
    ix = x.astype(np.int64)
    iy = y.astype(np.int64)
    a = x - ix
    b = y - iy
    return (
        image[iy, ix] * (1.0 - a) * (1.0 - b)
        + image[iy, ix + 1] * a * (1.0 - b)
        + image[iy + 1, ix] * (1.0 - a) * b
        + image[iy + 1, ix + 1] * a * b
    )


def unproject_batch(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> np.ndarray:
    cx, cy = PRINCIPAL
    return np.stack([(xs - cx) / FOCAL * zs, (ys - cy) / FOCAL * zs, zs], axis=-1)


def eval_frame_plane(coeff: np.ndarray, tip_uv: np.ndarray, mask: np.ndarray):
    """Evaluate exact CONTRACT.md ring plane geometry in float64."""
    tx, ty = float(tip_uv[0]), float(tip_uv[1])
    x = (_GRID_U - tx) / 16.0
    y = (_GRID_V - ty) / 16.0
    depth = (
        coeff[0]
        + coeff[1] * x
        + coeff[2] * y
        + coeff[3] * x * x
        + coeff[4] * x * y
        + coeff[5] * y * y
    )
    inst = (mask != 0).astype(np.float64)
    pts = _RING_OFFSETS + np.array([tx, ty], dtype=np.float64)
    px = pts[:, 0]
    py = pts[:, 1]
    in_bounds = (px >= 0.0) & (px < WIDTH) & (py >= 0.0) & (py < HEIGHT)
    if not np.any(in_bounds):
        return None
    px = px[in_bounds]
    py = py[in_bounds]
    inst_val = bilinear_batch(inst, px, py)
    z_val = bilinear_batch(depth, px, py)
    keep = (inst_val < 1e-3) & (z_val > 0.0)
    n_ring = int(np.sum(keep))
    if n_ring < 6:
        return None
    samples = unproject_batch(px[keep], py[keep], z_val[keep])
    center = samples.mean(axis=0)
    centered = samples - center
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    if len(svals) < 3 or svals[1] <= 1e-9 or (svals[1] - svals[2]) <= 1e-11:
        return None
    normal = vt[-1].copy()
    if normal[2] > 0.0:
        normal = -normal
    ray = np.array([(tx - PRINCIPAL[0]) / FOCAL, (ty - PRINCIPAL[1]) / FOCAL, 1.0], dtype=np.float64)
    ray /= np.linalg.norm(ray)
    rn = float(ray @ normal)
    if abs(rn) < 1e-6:
        return None
    intersection = ((float(center @ normal)) / rn) * ray
    return {
        "normal": normal,
        "intercept": float(intersection[2]),
        "projection": float(-rn / ray[2]),
        "n_ring": n_ring,
    }


def _smooth_curve(rng: np.random.Generator, t: np.ndarray, amp: float, max_freq: float = 1.2) -> np.ndarray:
    """Low-frequency smooth curve over t in [0, 1]."""
    c = np.zeros_like(t)
    w_lin = rng.uniform(-0.5, 0.5)
    c += w_lin * (2.0 * t - 1.0)
    for k in (1, 2):
        f = rng.uniform(0.45 * k, max_freq * 0.5 * k)
        phi = rng.uniform(0.0, 2.0 * np.pi)
        c += (rng.normal(0.0, 0.55) / k) * np.sin(2.0 * np.pi * f * t + phi)
    peak = max(np.max(np.abs(c)), 1e-6)
    return (amp / peak) * c


def _make_contact_gap(rng: np.random.Generator, rapid: bool) -> np.ndarray:
    """Generate T=64 clearance trajectory with exact 0.0 contacts, low hover, kinks, and >=1.5mm hover."""
    t = np.linspace(0.0, 1.0, N_FRAMES)
    for _ in range(120):
        n_cycles = rng.integers(3, 5) if rapid else rng.integers(2, 4)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        peak_h = rng.uniform(2.0, 3.5)
        dwell_bias = rng.uniform(-0.58, -0.18)
        base = np.sin(2.0 * np.pi * n_cycles * t + phase)
        harm = rng.uniform(-0.22, 0.22) * np.sin(4.0 * np.pi * n_cycles * t + rng.uniform(0, 2 * np.pi))
        raw = base + harm - dwell_bias
        pos_max = np.max(raw)
        if pos_max <= 0.4:
            continue
        u = np.maximum(0.0, raw / pos_max)
        gap = peak_h * (u ** rng.uniform(1.05, 1.40))
        n_zero = int(np.sum(gap == 0.0))
        n_low_hover = int(np.sum((gap > 0.0) & (gap <= 0.5)))
        n_near = int(np.sum(gap <= 0.5))
        n_far = int(np.sum(gap > 0.5))
        n_high = int(np.sum(gap >= 1.5))
        if (
            8 <= n_zero <= 26
            and n_low_hover >= 5
            and n_near >= 16
            and n_far >= 26
            and n_high >= 12
            and np.max(gap) <= 4.5
        ):
            return gap
    raise RuntimeError("Failed to sample valid contact gap trajectory")


def generate_clip(regime_idx: int, clip_idx: int, base_seed: int = 20261231) -> tuple[dict, dict]:
    """Generate one independent (inputs, truth) clip pair strictly obeying CONTRACT.md."""
    spec = REGIME_SPECS[regime_idx]
    seed = base_seed + regime_idx * 1009 + clip_idx * 37
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, N_FRAMES)
    idx_f = np.arange(N_FRAMES, dtype=np.float64)

    # 1. Smooth tip and shaft trajectories strictly inside crop with safe margins
    tip_u0 = rng.uniform(35.0, 60.0)
    tip_v0 = rng.uniform(30.0, 49.0)
    tip_u = np.clip(tip_u0 + _smooth_curve(rng, t, rng.uniform(2.5, 6.0)), 23.0, 72.0)
    tip_v = np.clip(tip_v0 + _smooth_curve(rng, t, rng.uniform(2.0, 5.0)), 23.0, 56.0)
    tip = np.stack([tip_u, tip_v], axis=-1)

    blade_len = rng.uniform(26.0, 33.0) + _smooth_curve(rng, t, rng.uniform(0.5, 1.8))
    base_dir_u = -1.0 if tip_u0 >= 47.5 else 1.0
    base_dir_v = -0.35 if tip_v0 >= 40.0 else 0.35
    base_angle = float(np.arctan2(base_dir_v, base_dir_u)) + rng.uniform(-0.55, 0.55)
    phi = base_angle + _smooth_curve(rng, t, rng.uniform(0.08, 0.22))
    shaft_u = np.clip(tip_u + blade_len * np.cos(phi), 4.0, WIDTH - 5.0)
    shaft_v = np.clip(tip_v + blade_len * np.sin(phi), 4.0, HEIGHT - 5.0)
    shaft = np.stack([shaft_u, shaft_v], axis=-1)

    # 2. Clean quadratic tissue surface in world-crop coordinates, shifted to tip frame
    w0_base = rng.uniform(32.5, 40.5)
    w0 = w0_base + _smooth_curve(rng, t, rng.uniform(0.5, 1.4))
    tilt_mag = rng.uniform(*spec["tilt_range"])
    tilt_ang = rng.uniform(0.0, 2.0 * np.pi)
    w1 = tilt_mag * np.cos(tilt_ang) + _smooth_curve(rng, t, rng.uniform(0.15, 0.38))
    w2 = tilt_mag * np.sin(tilt_ang) + _smooth_curve(rng, t, rng.uniform(0.15, 0.38))
    curv_scale = rng.uniform(*spec["curv_range"])
    c_signs = rng.choice([-1.0, 1.0], size=3)
    w3 = c_signs[0] * curv_scale * rng.uniform(0.5, 1.0) + _smooth_curve(rng, t, 0.08)
    w4 = c_signs[1] * curv_scale * rng.uniform(0.2, 0.8) + _smooth_curve(rng, t, 0.06)
    w5 = c_signs[2] * curv_scale * rng.uniform(0.5, 1.0) + _smooth_curve(rng, t, 0.08)

    dx = (tip_u - PRINCIPAL[0]) / 16.0
    dy = (tip_v - PRINCIPAL[1]) / 16.0
    b_clean = np.empty((N_FRAMES, 6), dtype=np.float64)
    b_clean[:, 0] = w0 + w1 * dx + w2 * dy + w3 * dx * dx + w4 * dx * dy + w5 * dy * dy
    b_clean[:, 1] = w1 + 2.0 * w3 * dx + w4 * dy
    b_clean[:, 2] = w2 + w4 * dx + 2.0 * w5 * dy
    b_clean[:, 3] = w3
    b_clean[:, 4] = w4
    b_clean[:, 5] = w5

    # 3. Rasterize masks (0 tissue, 1 knife, 2 other instrument, 10 ignored)
    mask = np.zeros((N_FRAMES, HEIGHT, WIDTH), dtype=np.uint8)
    s_maps = np.empty((N_FRAMES, HEIGHT, WIDTH), dtype=np.float64)
    w_tip_half = rng.uniform(2.0, 2.6)
    w_shaft_half = rng.uniform(3.4, 4.4)
    s_mask_start = rng.uniform(0.0, 0.03)

    has_tool2 = bool(spec["second_tool"])
    tool2_ang = base_angle + rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 2.2)
    tool2_dist_base = rng.uniform(10.0, 16.0)
    tool2_half_w = rng.uniform(4.0, 5.8)
    tool2_shift = _smooth_curve(rng, t, 2.5)

    ign_corner = rng.integers(0, 4)
    ign_size = rng.integers(8, 15) if has_tool2 else rng.integers(4, 10)

    for i in range(N_FRAMES):
        du = shaft[i, 0] - tip[i, 0]
        dv = shaft[i, 1] - tip[i, 1]
        L = float(np.hypot(du, dv))
        ex, ey = du / L, dv / L
        rx = _GRID_U - tip[i, 0]
        ry = _GRID_V - tip[i, 1]
        s_grid = (rx * ex + ry * ey) / L
        q_grid = np.abs(-rx * ey + ry * ex)
        s_maps[i] = s_grid
        half_w = w_tip_half + (w_shaft_half - w_tip_half) * np.clip(s_grid / 0.25, 0.0, 1.0)
        knife_pix = (s_grid >= s_mask_start) & (s_grid <= 1.02) & (q_grid <= half_w)

        if has_tool2:
            a2 = tool2_ang + 0.08 * np.sin(2.0 * np.pi * t[i])
            tx2 = tip[i, 0] + (tool2_dist_base + tool2_shift[i]) * np.cos(a2)
            ty2 = tip[i, 1] + (tool2_dist_base + tool2_shift[i]) * np.sin(a2)
            ux2, uy2 = np.cos(a2), np.sin(a2)
            p2 = (_GRID_U - tx2) * ux2 + (_GRID_V - ty2) * uy2
            q2 = np.abs(-(_GRID_U - tx2) * uy2 + (_GRID_V - ty2) * ux2)
            tool2_pix = (p2 >= 0.0) & (q2 <= tool2_half_w)
            mask[i, tool2_pix] = 2

        if ign_corner == 0:
            mask[i, :ign_size, :ign_size] = 10
        elif ign_corner == 1:
            mask[i, :ign_size, WIDTH - ign_size :] = 10
        elif ign_corner == 2:
            mask[i, HEIGHT - ign_size :, :ign_size] = 10
        else:
            mask[i, HEIGHT - ign_size :, WIDTH - ign_size :] = 10

        mask[i, knife_pix] = 1

    # 4. Evaluate exact clean reference plane per frame
    normal_clean = np.empty((N_FRAMES, 3), dtype=np.float64)
    intercept_clean = np.empty(N_FRAMES, dtype=np.float64)
    proj_clean = np.empty(N_FRAMES, dtype=np.float64)
    for i in range(N_FRAMES):
        geom = eval_frame_plane(b_clean[i], tip[i], mask[i])
        if geom is None or geom["n_ring"] < 10 or geom["projection"] < 0.50:
            raise RuntimeError(f"Invalid clean geometry at regime={regime_idx}, clip={clip_idx}, frame={i}")
        normal_clean[i] = geom["normal"]
        intercept_clean[i] = geom["intercept"]
        proj_clean[i] = geom["projection"]

    # 5. Clean contact/clearance trajectory and clean blade profile
    clean_gap = _make_contact_gap(rng, rapid=bool(spec["rapid_kinks"]))
    z_tip_clean = intercept_clean - clean_gap / proj_clean

    lam = float(rng.uniform(0.095, 0.155))
    a1 = rng.uniform(-6.2, -2.5) + _smooth_curve(rng, t, rng.uniform(0.18, 0.48))
    a2 = rng.uniform(-0.80, 0.80) + _smooth_curve(rng, t, rng.uniform(0.06, 0.18))
    bend_sign = float(rng.choice([-1.0, 1.0]))
    bend_mag = rng.uniform(*spec["bend_range"])
    A_bend = bend_sign * (bend_mag + _smooth_curve(rng, t, 0.12 * bend_mag))

    z_stations_clean = np.empty((N_FRAMES, 6), dtype=np.float64)
    for k, s_val in enumerate(STATIONS):
        z_stations_clean[:, k] = z_tip_clean + a1 * s_val + a2 * (s_val ** 2) + A_bend * (1.0 - np.exp(-s_val / lam))

    assert np.all((b_clean[:, 0] >= 18.0) & (b_clean[:, 0] <= 55.0))
    assert np.all(np.abs(b_clean[:, 1:]) <= 8.0)
    assert np.all((z_stations_clean >= 14.0) & (z_stations_clean <= 58.0))
    assert np.all(np.abs(np.diff(z_stations_clean, axis=1)) <= 3.5)

    # 6. Landmarks (anchors) & side-camera ranges + drifting gauge
    anchors = np.empty((N_FRAMES, N_ANCHORS, 2), dtype=np.float64)
    ranges = np.zeros((N_FRAMES, N_ANCHORS), dtype=np.float64)
    gauge = np.zeros(N_FRAMES, dtype=np.float64)

    sd_amp = rng.uniform(*spec["scale_drift"])
    scale_true = (
        1.0
        + rng.uniform(-0.4 * sd_amp, 0.4 * sd_amp)
        + _smooth_curve(rng, t, sd_amp, max_freq=1.0)
        + rng.normal(0.0, 0.007, size=N_FRAMES)
    )
    scale_true = np.clip(scale_true, 0.78, 1.24)

    # Contiguous side-camera outage intervals (ranges and gauge both drop during side-camera blackout)
    outage_mask = np.zeros(N_FRAMES, dtype=bool)
    lo_len, hi_len = spec["outage_len"]
    for o_idx in range(spec["n_outages"]):
        olen = int(rng.integers(lo_len, hi_len + 1))
        if spec["n_outages"] == 2:
            start = int(rng.integers(4, 21)) if o_idx == 0 else int(rng.integers(34, N_FRAMES - olen - 3))
        else:
            start = int(rng.integers(8, N_FRAMES - olen - 6))
        outage_mask[start : start + olen] = True

    assert int(np.sum(~outage_mask)) >= 38

    base_az = np.linspace(0.0, 2.0 * np.pi, N_ANCHORS, endpoint=False) + rng.uniform(0.0, 2.0 * np.pi)
    base_rad = rng.uniform(9.0, 21.0, size=N_ANCHORS)
    az_drift = np.stack([_smooth_curve(rng, t, 0.12) for _ in range(N_ANCHORS)], axis=-1)
    rad_drift = np.stack([_smooth_curve(rng, t, 1.4) for _ in range(N_ANCHORS)], axis=-1)

    for i in range(N_FRAMES):
        az = base_az + az_drift[i]
        rad = base_rad + rad_drift[i]
        au = np.clip(tip[i, 0] + rad * np.cos(az), 3.0, WIDTH - 4.0)
        av = np.clip(tip[i, 1] + rad * np.sin(az), 3.0, HEIGHT - 4.0)

        # Permute anchor indices per frame (CONTRACT: indices do not guarantee identity across time)
        perm = rng.permutation(N_ANCHORS)
        au = au[perm]
        av = av[perm]
        anchors[i, :, 0] = au
        anchors[i, :, 1] = av

        ax = (au - tip[i, 0]) / 16.0
        ay = (av - tip[i, 1]) / 16.0
        az_depth = (
            b_clean[i, 0]
            + b_clean[i, 1] * ax
            + b_clean[i, 2] * ay
            + b_clean[i, 3] * ax * ax
            + b_clean[i, 4] * ax * ay
            + b_clean[i, 5] * ay * ay
        )
        p_anc = unproject_batch(au, av, az_depth)
        p_tip = unproject_batch(
            np.array([tip[i, 0]]), np.array([tip[i, 1]]), np.array([z_tip_clean[i]])
        )[0]
        d_true = np.linalg.norm(p_anc - p_tip[None, :], axis=-1)

        if not outage_mask[i]:
            gauge[i] = max(0.5, GAUGE_MM * scale_true[i] + rng.normal(0.0, spec["gauge_sigma"]))
            d_meas = scale_true[i] * d_true + rng.normal(0.0, spec["range_sigma"], size=N_ANCHORS)
            drop = rng.random(N_ANCHORS) < spec["range_dropout"]
            if int(np.sum(~drop)) < 3:
                keep_idx = rng.choice(N_ANCHORS, size=4, replace=False)
                drop[:] = True
                drop[keep_idx] = False
            outl = (~drop) & (rng.random(N_ANCHORS) < spec["range_outlier_prob"])
            if np.any(outl):
                n_out = int(np.sum(outl))
                d_meas[outl] += rng.normal(0.0, 1.35, size=n_out)
            d_meas = np.clip(d_meas, 0.15, 19.8)
            d_meas[drop] = 0.0
            ranges[i] = d_meas

    # 7. Corrupted stereo depth map (float32, 0 = missing)
    depth = np.zeros((N_FRAMES, HEIGHT, WIDTH), dtype=np.float32)

    # Correlated tissue offset & tilt errors (smooth wave + frame-level Gaussian)
    err_b0 = (
        rng.normal(0.0, spec["tissue_corr_b0"], size=N_FRAMES)
        + 0.045 * np.sin(2.0 * np.pi * idx_f / rng.uniform(22.0, 34.0) + rng.uniform(0, 2 * np.pi))
    )
    err_b1 = (
        rng.normal(0.0, spec["tissue_corr_tilt"], size=N_FRAMES)
        + spec["tissue_wave_tilt"] * np.sin(2.0 * np.pi * idx_f / rng.uniform(18.0, 28.0) + rng.uniform(0, 2 * np.pi))
    )
    err_b2 = (
        rng.normal(0.0, spec["tissue_corr_tilt"], size=N_FRAMES)
        + spec["tissue_wave_tilt"] * np.sin(2.0 * np.pi * idx_f / rng.uniform(16.0, 26.0) + rng.uniform(0, 2 * np.pi))
    )

    # Separate drifting axial offset on the instrument (independent of tissue!)
    k_amp = rng.uniform(*spec["knife_offset_amp"])
    knife_offset = (
        rng.choice([-1.0, 1.0]) * rng.uniform(0.35 * k_amp, 0.70 * k_amp)
        + _smooth_curve(rng, t, 0.60 * k_amp, max_freq=1.1)
        + rng.normal(0.0, 0.080, size=N_FRAMES)
    )
    knife_slope_jitter = rng.normal(0.0, 0.05, size=N_FRAMES)

    # Distal loss frames (ensure >= 52% of frames retain clean distal blade observations!)
    distal_loss_frames = rng.random(N_FRAMES) < spec["distal_loss_prob"]
    if int(np.sum(distal_loss_frames)) > int(0.48 * N_FRAMES):
        dl_idx = np.where(distal_loss_frames)[0]
        distal_loss_frames[:] = False
        distal_loss_frames[rng.choice(dl_idx, size=int(0.48 * N_FRAMES), replace=False)] = True

    # Moving patchy stereo mismatches on tissue
    n_patches = int(rng.integers(spec["tissue_patches"][0], spec["tissue_patches"][1] + 1))
    patch_specs = []
    for _ in range(n_patches):
        patch_specs.append(
            (
                rng.uniform(-18.0, 18.0),
                rng.uniform(-16.0, 16.0),
                rng.uniform(4.0, 9.0),
                rng.uniform(4.0, 9.0),
                float(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 2.8)),
                rng.uniform(20.0, 35.0),
                rng.uniform(0.0, 2.0 * np.pi),
            )
        )

    for i in range(N_FRAMES):
        tx, ty = tip[i, 0], tip[i, 1]
        x = (_GRID_U - tx) / 16.0
        y = (_GRID_V - ty) / 16.0

        z_t = (
            (b_clean[i, 0] + err_b0[i])
            + (b_clean[i, 1] + err_b1[i]) * x
            + (b_clean[i, 2] + err_b2[i]) * y
            + b_clean[i, 3] * x * x
            + b_clean[i, 4] * x * y
            + b_clean[i, 5] * y * y
            + rng.normal(0.0, spec["tissue_pix_sigma"], size=(HEIGHT, WIDTH))
        )

        for du0, dv0, ru, rv, bias, per, ph in patch_specs:
            pu = tx + du0 + 4.5 * np.sin(2.0 * np.pi * i / per + ph)
            pv = ty + dv0 + 3.5 * np.cos(2.0 * np.pi * i / (per * 1.15) + ph)
            patch = ((_GRID_U - pu) / ru) ** 2 + ((_GRID_V - pv) / rv) ** 2 <= 1.0
            z_t[patch] += bias

        # Sparse pixel-level matching faults
        faults_t = rng.random((HEIGHT, WIDTH)) < 0.055
        if np.any(faults_t):
            z_t[faults_t] += rng.normal(0.0, 1.8, size=int(np.sum(faults_t)))

        inv_t = rng.random((HEIGHT, WIDTH)) < spec["tissue_invalid"]
        z_t[inv_t] = 0.0

        s_g = np.clip(s_maps[i], 0.0, 1.05)
        z_k = (
            z_tip_clean[i]
            + knife_offset[i]
            + (a1[i] + knife_slope_jitter[i]) * s_g
            + a2[i] * (s_g ** 2)
            + A_bend[i] * (1.0 - np.exp(-s_g / lam))
            + rng.normal(0.0, spec["knife_pix_sigma"], size=(HEIGHT, WIDTH))
        )
        k_out = rng.random((HEIGHT, WIDTH)) < 0.05
        if np.any(k_out):
            z_k[k_out] += rng.normal(0.0, 1.8, size=int(np.sum(k_out)))
        inv_k = rng.random((HEIGHT, WIDTH)) < spec["knife_invalid"]
        if distal_loss_frames[i]:
            s_cut = rng.uniform(*spec["distal_cut_range"])
            inv_k |= s_maps[i] < s_cut
        z_k[inv_k] = 0.0

        frame_d = np.where(mask[i] == 0, z_t, 0.0)
        frame_d = np.where(mask[i] == 1, z_k, frame_d)
        if has_tool2:
            tool2_d = rng.uniform(24.0, 32.0) + rng.normal(0.0, 0.3, size=(HEIGHT, WIDTH))
            frame_d = np.where(mask[i] == 2, tool2_d, frame_d)
        ign_d = np.where(rng.random((HEIGHT, WIDTH)) < 0.5, 0.0, rng.uniform(12.0, 65.0, size=(HEIGHT, WIDTH)))
        frame_d = np.where(mask[i] == 10, ign_d, frame_d)

        frame_d = np.where(frame_d > 0.0, np.clip(frame_d, 0.5, 80.0), 0.0)
        depth[i] = frame_d.astype(np.float32)

    inputs = {
        "depth": depth,
        "mask": mask,
        "tip": tip.astype(np.float64),
        "shaft": shaft.astype(np.float64),
        "anchors": anchors.astype(np.float64),
        "ranges": ranges.astype(np.float64),
        "gauge": gauge.astype(np.float64),
    }
    for arr in inputs.values():
        arr.setflags(write=False)

    truth = {
        "regime": spec["name"],
        "clip_idx": clip_idx,
        "b_clean": b_clean,
        "z_stations_clean": z_stations_clean,
        "normal_clean": normal_clean,
        "intercept_clean": intercept_clean,
        "proj_clean": proj_clean,
        "clean_gap": clean_gap,
        "lam": lam,
        "scale_true": scale_true,
        "knife_offset": knife_offset,
    }
    return inputs, truth
