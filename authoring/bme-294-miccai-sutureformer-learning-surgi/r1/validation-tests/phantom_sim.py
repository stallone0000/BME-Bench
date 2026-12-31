"""Four compliant fixtures crossed with 12 optical and motion profiles in an endoscopic curved-needle phantom simulator.

Built strictly from CONTRACT.md specifications:
- Native 1264x902 weak-perspective camera, square pixels, x right, y down.
- Rigid half-circle needle (radius 24..30 px) rotating in a tilted drive plane
  (minor-to-major ratio 0.45..1.0, arbitrary image orientation, pose, handedness).
- Constant tissue translation (<= 2 px/frame) + single-cycle sinusoidal needle
  center oscillation relative to tissue along an unknown fixed axis (<= 4 px).
- Smoothly varying angular program (2..3 rad) with contact slowdown/speedup;
  24 noisy frontoparallel calibration jig tracks (sigma=0.15 px) sharing nominal
  program with per-stroke gain within +/-7% and smooth deviation <= 0.05 rad.
- Natural cubic spline observed annotations through rounded observed keyframes.
- 128x128 RGB crops (offsets -64..+63) with black padding outside native image,
  textured red-brown tissue, ~3px bright slightly-blue metallic half-circle shank,
  and regime-specific exposure, blur, noise, specular glare, and transient occlusion.
"""

from dataclasses import dataclass
from contact import REGIME_SPECS, Fixture, panel
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

IMG_W = 1264
IMG_H = 902
CROP_SIZE = 128
HALF_CROP = 64
N_DEMOS = 24
JIG_NOISE_STD = 0.15


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    tilt_range: Tuple[float, float]
    radius_range: Tuple[float, float]
    total_rot_range: Tuple[float, float]
    tissue_vel_range: Tuple[float, float]
    osc_amp_range: Tuple[float, float]
    gain_dev_range: Tuple[float, float]     # |g - 1| bounds within [0, 0.07]
    prog_dev_range: Tuple[float, float]     # max |delta(t)| within [0, 0.05]
    rate_mod_mode: str                      # 'mild', 'slowdown', 'surge', 'mixed'
    exposure_range: Tuple[float, float]
    exposure_flicker: float
    blur_sigma_range: Tuple[float, float]
    motion_blur_prob: float
    noise_std_range: Tuple[float, float]
    specular_count_range: Tuple[int, int]
    occlusion_prob: float
    near_border: bool


PROFILES: List[RegimeSpec] = [
    RegimeSpec(
        name="nominal_baseline",
        description="Mild tilt, moderate drift/oscillation, clean optics",
        tilt_range=(0.78, 1.00),
        radius_range=(24.5, 29.5),
        total_rot_range=(2.1, 2.8),
        tissue_vel_range=(0.25, 0.95),
        osc_amp_range=(0.4, 1.4),
        gain_dev_range=(0.00, 0.035),
        prog_dev_range=(0.00, 0.025),
        rate_mod_mode="mild",
        exposure_range=(0.92, 1.08),
        exposure_flicker=0.015,
        blur_sigma_range=(0.0, 0.45),
        motion_blur_prob=0.0,
        noise_std_range=(2.0, 4.5),
        specular_count_range=(0, 1),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="steep_foreshortening",
        description="Severe drive-plane tilt near 0.45 minor/major ratio",
        tilt_range=(0.45, 0.58),
        radius_range=(24.0, 30.0),
        total_rot_range=(2.1, 2.9),
        tissue_vel_range=(0.3, 1.1),
        osc_amp_range=(0.5, 1.8),
        gain_dev_range=(0.00, 0.045),
        prog_dev_range=(0.00, 0.03),
        rate_mod_mode="mild",
        exposure_range=(0.88, 1.10),
        exposure_flicker=0.02,
        blur_sigma_range=(0.0, 0.55),
        motion_blur_prob=0.0,
        noise_std_range=(2.5, 5.5),
        specular_count_range=(0, 2),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="fast_tissue_drift",
        description="High constant tissue translation up to 2.0 px/frame",
        tilt_range=(0.62, 0.96),
        radius_range=(24.0, 30.0),
        total_rot_range=(2.0, 2.85),
        tissue_vel_range=(1.40, 2.00),
        osc_amp_range=(0.8, 2.2),
        gain_dev_range=(0.00, 0.045),
        prog_dev_range=(0.00, 0.03),
        rate_mod_mode="mild",
        exposure_range=(0.88, 1.10),
        exposure_flicker=0.02,
        blur_sigma_range=(0.0, 0.55),
        motion_blur_prob=0.15,
        noise_std_range=(2.5, 5.5),
        specular_count_range=(0, 2),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="large_center_oscillation",
        description="Peak sinusoidal needle-center excursion up to 4.0 px",
        tilt_range=(0.62, 0.96),
        radius_range=(24.0, 30.0),
        total_rot_range=(2.0, 2.85),
        tissue_vel_range=(0.4, 1.3),
        osc_amp_range=(2.80, 4.00),
        gain_dev_range=(0.00, 0.045),
        prog_dev_range=(0.00, 0.03),
        rate_mod_mode="mild",
        exposure_range=(0.88, 1.10),
        exposure_flicker=0.02,
        blur_sigma_range=(0.0, 0.5),
        motion_blur_prob=0.0,
        noise_std_range=(2.5, 5.5),
        specular_count_range=(0, 2),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="coupled_drift_oscillation",
        description="Simultaneous fast tissue drift and large center oscillation",
        tilt_range=(0.55, 0.90),
        radius_range=(24.0, 29.5),
        total_rot_range=(2.0, 2.8),
        tissue_vel_range=(1.30, 1.98),
        osc_amp_range=(2.50, 3.95),
        gain_dev_range=(0.00, 0.05),
        prog_dev_range=(0.00, 0.035),
        rate_mod_mode="mixed",
        exposure_range=(0.86, 1.12),
        exposure_flicker=0.025,
        blur_sigma_range=(0.0, 0.55),
        motion_blur_prob=0.1,
        noise_std_range=(2.5, 6.0),
        specular_count_range=(0, 2),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="contact_slowdown_surge",
        description="Strong non-uniform angular velocity during tissue contact",
        tilt_range=(0.60, 0.95),
        radius_range=(24.0, 30.0),
        total_rot_range=(2.05, 2.85),
        tissue_vel_range=(0.4, 1.3),
        osc_amp_range=(0.6, 2.2),
        gain_dev_range=(0.005, 0.055),
        prog_dev_range=(0.005, 0.038),
        rate_mod_mode="slowdown",
        exposure_range=(0.88, 1.10),
        exposure_flicker=0.02,
        blur_sigma_range=(0.0, 0.50),
        motion_blur_prob=0.0,
        noise_std_range=(2.5, 5.0),
        specular_count_range=(0, 2),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="heavy_load_mismatch",
        description="Large angular gain (+/-1.5..6.2%) and smooth deviation (0.005..0.038 rad)",
        tilt_range=(0.56, 0.88),
        radius_range=(24.5, 30.0),
        total_rot_range=(2.1, 2.88),
        tissue_vel_range=(0.4, 1.3),
        osc_amp_range=(0.8, 2.2),
        gain_dev_range=(0.015, 0.062),
        prog_dev_range=(0.005, 0.038),
        rate_mod_mode="surge",
        exposure_range=(0.88, 1.12),
        exposure_flicker=0.02,
        blur_sigma_range=(0.0, 0.50),
        motion_blur_prob=0.0,
        noise_std_range=(2.5, 5.0),
        specular_count_range=(0, 2),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="low_exposure_high_noise",
        description="Underexposed flickering endoscope with elevated sensor noise",
        tilt_range=(0.60, 0.95),
        radius_range=(24.0, 30.0),
        total_rot_range=(2.0, 2.85),
        tissue_vel_range=(0.4, 1.3),
        osc_amp_range=(0.7, 2.3),
        gain_dev_range=(0.00, 0.045),
        prog_dev_range=(0.00, 0.030),
        rate_mod_mode="mixed",
        exposure_range=(0.79, 0.94),
        exposure_flicker=0.035,
        blur_sigma_range=(0.0, 0.45),
        motion_blur_prob=0.0,
        noise_std_range=(5.5, 9.5),
        specular_count_range=(0, 2),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="defocus_motion_blur",
        description="Endoscopic defocus and directional motion blur",
        tilt_range=(0.60, 0.94),
        radius_range=(24.0, 30.0),
        total_rot_range=(2.0, 2.85),
        tissue_vel_range=(0.5, 1.4),
        osc_amp_range=(0.7, 2.3),
        gain_dev_range=(0.00, 0.045),
        prog_dev_range=(0.00, 0.030),
        rate_mod_mode="mixed",
        exposure_range=(0.86, 1.12),
        exposure_flicker=0.02,
        blur_sigma_range=(0.55, 1.00),
        motion_blur_prob=0.35,
        noise_std_range=(2.5, 5.5),
        specular_count_range=(0, 2),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="specular_glare_wet_tissue",
        description="Wet mucosa with multiple bright flickering specular reflections",
        tilt_range=(0.58, 0.92),
        radius_range=(24.0, 30.0),
        total_rot_range=(2.0, 2.85),
        tissue_vel_range=(0.5, 1.4),
        osc_amp_range=(0.8, 2.4),
        gain_dev_range=(0.00, 0.045),
        prog_dev_range=(0.00, 0.030),
        rate_mod_mode="mixed",
        exposure_range=(1.04, 1.20),
        exposure_flicker=0.025,
        blur_sigma_range=(0.0, 0.50),
        motion_blur_prob=0.0,
        noise_std_range=(2.5, 5.5),
        specular_count_range=(4, 8),
        occlusion_prob=0.0,
        near_border=False,
    ),
    RegimeSpec(
        name="transient_tool_occlusion",
        description="Transient instrument/shadow occlusion on subset of observed frames",
        tilt_range=(0.58, 0.92),
        radius_range=(24.0, 30.0),
        total_rot_range=(2.0, 2.85),
        tissue_vel_range=(0.4, 1.4),
        osc_amp_range=(0.8, 2.4),
        gain_dev_range=(0.00, 0.045),
        prog_dev_range=(0.00, 0.030),
        rate_mod_mode="mixed",
        exposure_range=(0.86, 1.12),
        exposure_flicker=0.025,
        blur_sigma_range=(0.0, 0.55),
        motion_blur_prob=0.0,
        noise_std_range=(2.5, 6.0),
        specular_count_range=(1, 3),
        occlusion_prob=1.0,
        near_border=False,
    ),
    RegimeSpec(
        name="border_crop_combined_stress",
        description="Near-border crop black padding + combined tilt, drift, oscillation, glare",
        tilt_range=(0.54, 0.80),
        radius_range=(24.0, 29.5),
        total_rot_range=(2.0, 2.80),
        tissue_vel_range=(0.75, 1.55),
        osc_amp_range=(1.20, 2.60),
        gain_dev_range=(0.01, 0.050),
        prog_dev_range=(0.005, 0.032),
        rate_mod_mode="mixed",
        exposure_range=(0.84, 1.14),
        exposure_flicker=0.025,
        blur_sigma_range=(0.15, 0.65),
        motion_blur_prob=0.15,
        noise_std_range=(3.5, 6.5),
        specular_count_range=(1, 4),
        occlusion_prob=0.35,
        near_border=True,
    ),
]


def _smooth_angular_program(
    rng: np.random.Generator, L: int, total_rot: float, mode: str
) -> np.ndarray:
    """Generate smooth monotonically increasing nominal angular program theta_nom[0..L-1]."""
    grid_n = 257
    u = np.linspace(0.0, 1.0, grid_n, dtype=np.float64)

    if mode == "mixed":
        mode = str(rng.choice(["mild", "slowdown", "surge"]))

    if mode == "mild":
        c1 = rng.uniform(-0.22, 0.22)
        c2 = rng.uniform(-0.14, 0.14)
        c3 = rng.uniform(-0.18, 0.18)
        rate = 1.0 + c1 * np.cos(np.pi * u) + c2 * np.cos(2.0 * np.pi * u) + c3 * np.sin(np.pi * u)
    elif mode == "slowdown":
        # Substantial slowing during tissue contact
        uc = rng.uniform(0.30, 0.70)
        sc = rng.uniform(0.14, 0.24)
        depth = rng.uniform(0.36, 0.56)
        c1 = rng.uniform(-0.15, 0.15)
        rate = 1.0 + c1 * np.cos(np.pi * u) - depth * np.exp(-0.5 * ((u - uc) / sc) ** 2)
    else:  # surge
        # Substantial speedup / breakthrough during drive
        uc = rng.uniform(0.30, 0.70)
        sc = rng.uniform(0.14, 0.24)
        amp = rng.uniform(0.36, 0.58)
        c1 = rng.uniform(-0.15, 0.15)
        rate = 0.80 + c1 * np.cos(np.pi * u) + amp * np.exp(-0.5 * ((u - uc) / sc) ** 2)

    rate = np.clip(rate, 0.22, None)
    cum = np.cumsum(0.5 * (rate[:-1] + rate[1:]))
    cum = np.concatenate([[0.0], cum])
    cum /= cum[-1]

    u_frames = np.linspace(0.0, 1.0, L, dtype=np.float64)
    return total_rot * np.interp(u_frames, u, cum)


def _sample_load_deviation(
    rng: np.random.Generator,
    u_frames: np.ndarray,
    gain_dev_range: Tuple[float, float],
    prog_dev_range: Tuple[float, float],
) -> Tuple[float, np.ndarray]:
    """Sample per-stroke angular gain within +/-7% and smooth deviation <= 0.05 rad."""
    g_mag = rng.uniform(*gain_dev_range)
    g_sign = 1.0 if rng.random() < 0.5 else -1.0
    gain = float(np.clip(1.0 + g_sign * g_mag, 0.93, 1.07))

    d_mag = rng.uniform(*prog_dev_range)
    a1 = rng.normal(0.0, 1.0)
    a2 = rng.normal(0.0, 0.15)
    a3 = rng.normal(0.0, 0.45)
    raw = (
        a1 * np.sin(np.pi * u_frames)
        + a2 * np.sin(2.0 * np.pi * u_frames)
        + a3 * 0.5 * (1.0 - np.cos(np.pi * u_frames))
    )
    peak = float(np.max(np.abs(raw)))
    if peak > 1e-9:
        delta = raw * (d_mag / peak)
    else:
        delta = np.zeros_like(u_frames)
    delta[0] = 0.0
    delta = np.clip(delta, -0.05, 0.05)
    return gain, delta


def _make_tissue_tile(rng: np.random.Generator, tile_size: int = 256) -> np.ndarray:
    """Generate a seamless-free 256x256 float32 textured red-brown tissue canvas (RGB)."""
    base_r = rng.uniform(126.0, 158.0)
    base_g = rng.uniform(54.0, 78.0)
    base_b = rng.uniform(48.0, 70.0)

    tile = np.empty((tile_size, tile_size, 3), dtype=np.float32)
    tile[:, :, 0] = base_r
    tile[:, :, 1] = base_g
    tile[:, :, 2] = base_b

    # Multi-scale mucosal folds + texture grain (strong enough for sub-pixel optical flow)
    n_coarse = rng.normal(0.0, 1.0, (tile_size, tile_size)).astype(np.float32)
    n_coarse = cv2.GaussianBlur(n_coarse, (0, 0), sigmaX=11.0, borderType=cv2.BORDER_REFLECT)
    n_coarse /= (float(np.std(n_coarse)) + 1e-6)

    n_med = rng.normal(0.0, 1.0, (tile_size, tile_size)).astype(np.float32)
    n_med = cv2.GaussianBlur(n_med, (0, 0), sigmaX=3.2, borderType=cv2.BORDER_REFLECT)
    n_med /= (float(np.std(n_med)) + 1e-6)

    n_fine = rng.normal(0.0, 1.0, (tile_size, tile_size)).astype(np.float32)
    n_fine = cv2.GaussianBlur(n_fine, (0, 0), sigmaX=1.1, borderType=cv2.BORDER_REFLECT)
    n_fine /= (float(np.std(n_fine)) + 1e-6)

    amp_c = rng.uniform(12.0, 20.0)
    amp_m = rng.uniform(10.0, 17.0)
    amp_f = rng.uniform(6.0, 11.0)
    lum = amp_c * n_coarse + amp_m * n_med + amp_f * n_fine

    # Chromatic modulation keeps tissue strictly warm red-brown
    tile[:, :, 0] += lum * 1.15
    tile[:, :, 1] += lum * 0.72 + rng.uniform(2.0, 5.0) * n_med
    tile[:, :, 2] += lum * 0.62 - rng.uniform(1.5, 4.0) * n_coarse

    # Subtle red-brown capillary/fiber streaks for sharp textured landmarks
    n_vessels = int(rng.integers(10, 20))
    for _ in range(n_vessels):
        x0 = rng.uniform(0, tile_size)
        y0 = rng.uniform(0, tile_size)
        ang = rng.uniform(0, 2.0 * np.pi)
        length = rng.uniform(30.0, 110.0)
        steps = 12
        ts = np.linspace(0.0, 1.0, steps)
        bend = rng.uniform(-16.0, 16.0)
        xs = x0 + length * ts * np.cos(ang) - bend * np.sin(np.pi * ts) * np.sin(ang)
        ys = y0 + length * ts * np.sin(ang) + bend * np.sin(np.pi * ts) * np.cos(ang)
        pts = np.rint(np.stack([xs, ys], axis=1) * 16.0).astype(np.int32)
        dark = rng.uniform(0.62, 0.85)
        col = (float(base_r * dark), float(base_g * dark * 0.85), float(base_b * dark * 0.82))
        thick = int(rng.choice([1, 2]))
        cv2.polylines(tile, [pts], False, col, thickness=thick, lineType=cv2.LINE_AA, shift=4)

    return np.clip(tile, 15.0, 215.0)


def _apply_motion_blur(img: np.ndarray, angle: float, length: int) -> np.ndarray:
    k = max(3, int(length) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    c = k // 2
    dx = np.cos(angle) * c
    dy = np.sin(angle) * c
    cv2.line(
        kernel,
        (int(round(c - dx)), int(round(c - dy))),
        (int(round(c + dx)), int(round(c + dy))),
        1.0,
        1,
    )
    s = float(kernel.sum())
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)


def generate_movie(
    rng: np.random.Generator,
    fixture: Fixture,
    spacing: int,
    cut_kf: int,
) -> Dict[str, object]:
    """Generate one movie record + ground truth strictly per CONTRACT.md.

    Args:
        rng: NumPy random generator.
        fixture: contact mechanics regime.
        spacing: Keyframe spacing s in {2, 3}.
        cut_kf: Cut keyframe index in {3, 6} (1-based: 3rd or 6th keyframe).

    Returns:
        Dict containing:
            record: (rgb [N,128,128,3] uint8, xy [N,2] int32, conf [N] float64, bank [24,L,2], probe [25,21,3], displacement [24,L,2])
            truth: [L, 2] float64 continuous unrounded projected tip trajectory
            spacing: int (2 or 3)
            n_obs: int
            n_pred: int
            meta: dict of physical ground-truth parameters (for audit/diagnostics)
    """
    spec = PROFILES[int(rng.integers(len(PROFILES)))]
    assert spacing in (2, 3)
    assert cut_kf in (3, 6)
    L = 8 * spacing + 1
    n_obs = (cut_kf - 1) * spacing + 1
    n_pred = L - n_obs
    t_arr = np.arange(L, dtype=np.float64)
    u_arr = t_arr / float(L - 1)

    # Sample kinematic parameters ensuring ground truth comfortably satisfies simulator limits
    for _attempt in range(32):
        radius = float(rng.uniform(*spec.radius_range))
        total_rot = float(rng.uniform(*spec.total_rot_range))
        theta_nom = _smooth_angular_program(rng, L, total_rot, spec.rate_mod_mode)

        test_gain, test_delta = _sample_load_deviation(
            rng, u_arr, spec.gain_dev_range, spec.prog_dev_range
        )
        probe, progress, shift = panel(rng, fixture, u_arr, theta_nom)
        theta_test = test_gain * progress[-1] + test_delta

        # 3D weak-perspective projection of drive plane: singular values (1, rho)
        rho = float(rng.uniform(*spec.tilt_range))
        psi = float(rng.uniform(0.0, 2.0 * np.pi))
        handedness = 1.0 if rng.random() < 0.5 else -1.0
        theta0 = float(rng.uniform(0.0, 2.0 * np.pi))

        c_psi, s_psi = np.cos(psi), np.sin(psi)
        rot_psi = np.array([[c_psi, -s_psi], [s_psi, c_psi]], dtype=np.float64)
        proj = rot_psi @ np.diag([1.0, rho])

        # Constant tissue velocity (<= 2.0 px/frame)
        v_mag = float(rng.uniform(*spec.tissue_vel_range))
        v_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        v_tissue = np.array([v_mag * np.cos(v_ang), v_mag * np.sin(v_ang)], dtype=np.float64)

        # Single-cycle sinusoidal oscillation relative to tissue along unknown fixed axis
        osc_amp = float(rng.uniform(*spec.osc_amp_range))
        osc_axis_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        osc_axis = np.array([np.cos(osc_axis_ang), np.sin(osc_axis_ang)], dtype=np.float64)
        osc_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        osc = (osc_amp * np.sin(2.0 * np.pi * u_arr + osc_phase))[:, None] * osc_axis[None, :]

        # Relative tip trajectory (before adding c0)
        drive_vec = np.stack(
            [np.cos(theta0 + theta_test), handedness * np.sin(theta0 + theta_test)], axis=1
        )  # [L, 2]
        tip_rel_center = (radius * (drive_vec @ proj.T))  # [L, 2]
        center_rel = t_arr[:, None] * v_tissue[None, :] + osc  # [L, 2]
        basis = np.array([[np.cos(theta0), handedness*np.sin(theta0)],
                          [-np.sin(theta0), handedness*np.cos(theta0)]]) @ proj.T
        center_rel += shift[-1] @ basis
        q_rel = center_rel + tip_rel_center

        # Check ground truth respects operating limits with comfortable safety margin
        steps = np.linalg.norm(np.diff(q_rel, axis=0), axis=1)
        accels = np.linalg.norm(np.diff(q_rel, n=2, axis=0), axis=1)
        if float(np.max(steps)) <= 11.2 and float(np.max(accels)) <= 6.2:
            break
    else:
        raise RuntimeError("No feasible trajectory")

    # Compute bounding box of entire needle (tip + trailing half-circle shank) across all L frames
    alpha_bb = np.linspace(0.0, np.pi, 17)
    all_pts = []
    for t in range(L):
        ang = theta0 + theta_test[t] - alpha_bb
        dv = np.stack([np.cos(ang), handedness * np.sin(ang)], axis=1)
        pts = center_rel[t] + radius * (dv @ proj.T)
        all_pts.append(pts)
    all_pts_arr = np.concatenate(all_pts, axis=0)
    min_x, min_y = float(all_pts_arr[:, 0].min()), float(all_pts_arr[:, 1].min())
    max_x, max_y = float(all_pts_arr[:, 0].max()), float(all_pts_arr[:, 1].max())

    if spec.near_border:
        # Place drive strictly inside native image with the tip near enough to an edge
        # (32..52 px) so the 128x128 crop (-64..+63) exhibits genuine black padding
        # outside [0, 1263] x [0, 901] while keeping the central needle region on tissue.
        edge = int(rng.integers(0, 4))
        pad_margin = float(rng.uniform(32.0, 48.0))
        if edge == 0:  # left border
            c0_x = pad_margin - min_x
            c0_y = float(rng.uniform(90.0 - min_y, IMG_H - 90.0 - max_y))
        elif edge == 1:  # right border
            c0_x = (IMG_W - 1 - pad_margin) - max_x
            c0_y = float(rng.uniform(90.0 - min_y, IMG_H - 90.0 - max_y))
        elif edge == 2:  # top border
            c0_x = float(rng.uniform(90.0 - min_x, IMG_W - 90.0 - max_x))
            c0_y = pad_margin - min_y
        else:  # bottom border
            c0_x = float(rng.uniform(90.0 - min_x, IMG_W - 90.0 - max_x))
            c0_y = (IMG_H - 1 - pad_margin) - max_y
    else:
        c0_x = float(rng.uniform(110.0 - min_x, IMG_W - 110.0 - max_x))
        c0_y = float(rng.uniform(110.0 - min_y, IMG_H - 110.0 - max_y))

    c0 = np.array([c0_x, c0_y], dtype=np.float64)
    centers = center_rel + c0[None, :]
    truth = q_rel + c0[None, :]

    # Generate 24 independent frontoparallel calibration jig tracks
    bank = np.empty((N_DEMOS, L, 2), dtype=np.float32)
    for m in range(N_DEMOS):
        demo_g_hi = min(0.05, max(0.03, spec.gain_dev_range[1]))
        demo_d_hi = min(0.035, max(0.02, spec.prog_dev_range[1]))
        gm, dm = _sample_load_deviation(rng, u_arr, (0.0, demo_g_hi), (0.0, demo_d_hi))
        tm = gm * progress[m] + dm
        pts = np.stack([radius * np.cos(tm), radius * np.sin(tm)], axis=1)
        pts += rng.normal(0.0, JIG_NOISE_STD, size=(L, 2))
        bank[m] = pts.astype(np.float32)

    displacement = (shift[:-1] + rng.normal(0, .09, shift[:-1].shape)).astype("f")

    # Observed annotations: rounded observed keyframes + natural cubic spline through observed pins
    obs_kf_idx = np.arange(0, n_obs, spacing, dtype=np.int64)
    obs_kf_xy = np.rint(truth[obs_kf_idx]).astype(np.float64)
    cs_x = CubicSpline(obs_kf_idx.astype(np.float64), obs_kf_xy[:, 0], bc_type="natural")
    cs_y = CubicSpline(obs_kf_idx.astype(np.float64), obs_kf_xy[:, 1], bc_type="natural")
    obs_t = np.arange(n_obs, dtype=np.float64)
    xy_obs = np.rint(np.stack([cs_x(obs_t), cs_y(obs_t)], axis=1)).astype(np.int32)
    xy_obs[:, 0] = np.clip(xy_obs[:, 0], 0, IMG_W - 1)
    xy_obs[:, 1] = np.clip(xy_obs[:, 1], 0, IMG_H - 1)

    conf = np.where((np.arange(n_obs) % spacing) == 0, 1.0, 0.9).astype(np.float64)

    # Render 128x128 RGB crops for observed frames 0..n_obs-1
    tile = _make_tissue_tile(rng, tile_size=256)
    shank_color = np.array(
        [
            rng.uniform(182.0, 206.0),
            rng.uniform(204.0, 224.0),
            rng.uniform(224.0, 244.0),
        ],
        dtype=np.float32,
    )
    shank_highlight = np.clip(shank_color + np.array([22.0, 18.0, 12.0], dtype=np.float32), 0, 255)
    base_exp = float(rng.uniform(*spec.exposure_range))
    blur_sigma = float(rng.uniform(*spec.blur_sigma_range))
    use_mblur = rng.random() < spec.motion_blur_prob
    mblur_ang = float(rng.uniform(0.0, np.pi))
    mblur_len = 3
    noise_std = float(rng.uniform(*spec.noise_std_range))

    # Specular glints anchored to tissue coordinates (plus small jitter)
    n_spec = int(rng.integers(spec.specular_count_range[0], spec.specular_count_range[1] + 1))
    spec_pos_tile = rng.uniform(76.0, 180.0, size=(n_spec, 2)).astype(np.float32)
    spec_rad = rng.uniform(1.4, 3.2, size=(n_spec,)).astype(np.float32)
    spec_int = rng.uniform(0.55, 0.95, size=(n_spec,)).astype(np.float32)

    # Choose transient occlusion frames (never occlude all frames; keep genuinely transient)
    occ_frames = set()
    if rng.random() < spec.occlusion_prob:
        n_occ = 1 if n_obs <= 7 else (2 if n_obs <= 12 else int(rng.choice([2, 3])))
        # Avoid occluding frame 0 and final frame simultaneously so endpoints remain observable
        cand = list(range(1, n_obs - 1))
        chosen = rng.choice(cand, size=min(n_occ, len(cand)), replace=False)
        occ_frames = set(int(x) for x in chosen)
        occ_angle = float(rng.uniform(0.0, np.pi))
        occ_width = int(rng.integers(10, 17))
        occ_col = np.array(
            [rng.uniform(28.0, 58.0), rng.uniform(30.0, 62.0), rng.uniform(34.0, 68.0)],
            dtype=np.float32,
        )

    alpha_draw = np.linspace(0.0, np.pi, 81, dtype=np.float64)
    offsets = np.arange(-HALF_CROP, HALF_CROP, dtype=np.float32)
    frames = np.empty((n_obs, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    grid_y, grid_x = np.mgrid[0:CROP_SIZE, 0:CROP_SIZE].astype(np.float32)

    for t in range(n_obs):
        px, py = float(xy_obs[t, 0]), float(xy_obs[t, 1])
        nat_x = px + offsets
        nat_y = py + offsets

        # Sub-pixel remap from tissue tile centered at c0
        tx = (nat_x - float(v_tissue[0] * t) - float(c0[0]) + 128.0).astype(np.float32)
        ty = (nat_y - float(v_tissue[1] * t) - float(c0[1]) + 128.0).astype(np.float32)
        map_x = np.broadcast_to(tx[None, :], (CROP_SIZE, CROP_SIZE))
        map_y = np.broadcast_to(ty[:, None], (CROP_SIZE, CROP_SIZE))
        crop = cv2.remap(tile, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Render bright slightly-blue ~3px metallic half-circle shank with 1/16 px AA precision
        ang = theta0 + theta_test[t] - alpha_draw
        dv = np.stack([np.cos(ang), handedness * np.sin(ang)], axis=1)
        shank_global = centers[t] + radius * (dv @ proj.T)
        shank_crop = shank_global - np.array([px, py], dtype=np.float64) + float(HALF_CROP)
        pts_sub = np.rint(shank_crop * 16.0).astype(np.int32)

        mask_outer = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
        cv2.polylines(mask_outer, [pts_sub], False, 1.0, thickness=3, lineType=cv2.LINE_AA, shift=4)
        mask_core = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
        cv2.polylines(mask_core, [pts_sub], False, 1.0, thickness=1, lineType=cv2.LINE_AA, shift=4)

        crop = crop * (1.0 - mask_outer[:, :, None]) + shank_color[None, None, :] * mask_outer[:, :, None]
        crop = crop * (1.0 - 0.45 * mask_core[:, :, None]) + shank_highlight[None, None, :] * (
            0.45 * mask_core[:, :, None]
        )

        # Small wet-tissue specular reflections
        if n_spec > 0:
            for si in range(n_spec):
                # Position in crop corresponding to tissue tile coord + tiny flicker jitter
                sx = spec_pos_tile[si, 0] - tx[0] + float(rng.normal(0.0, 0.4))
                sy = spec_pos_tile[si, 1] - ty[0] + float(rng.normal(0.0, 0.4))
                if -6.0 <= sx < CROP_SIZE + 6.0 and -6.0 <= sy < CROP_SIZE + 6.0:
                    r2 = (grid_x - sx) ** 2 + (grid_y - sy) ** 2
                    glint = spec_int[si] * np.exp(-0.5 * r2 / (spec_rad[si] ** 2))
                    crop = crop * (1.0 - glint[:, :, None]) + np.array([246.0, 248.0, 252.0], dtype=np.float32)[
                        None, None, :
                    ] * glint[:, :, None]

        # Transient partial tool/shadow occlusion
        if t in occ_frames:
            # Narrow dark tool bar passing near a random offset in the crop
            ox = float(rng.uniform(24.0, 104.0))
            oy = float(rng.uniform(24.0, 104.0))
            dx_o = np.cos(occ_angle) * 140.0
            dy_o = np.sin(occ_angle) * 140.0
            occ_mask = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
            cv2.line(
                occ_mask,
                (int(round(ox - dx_o)), int(round(oy - dy_o))),
                (int(round(ox + dx_o)), int(round(oy + dy_o))),
                1.0,
                thickness=occ_width,
                lineType=cv2.LINE_AA,
            )
            occ_mask = cv2.GaussianBlur(occ_mask, (5, 5), 0.9)
            crop = crop * (1.0 - 0.92 * occ_mask[:, :, None]) + occ_col[None, None, :] * (
                0.92 * occ_mask[:, :, None]
            )

        # Optical blur
        if blur_sigma > 0.18:
            crop = cv2.GaussianBlur(crop, (0, 0), sigmaX=blur_sigma, borderType=cv2.BORDER_REFLECT)
        if use_mblur:
            crop = _apply_motion_blur(crop, mblur_ang, mblur_len)

        # Exposure scaling + slight per-frame flicker
        exp_t = base_exp * (1.0 + float(rng.uniform(-spec.exposure_flicker, spec.exposure_flicker)))
        crop = crop * exp_t

        # Additive sensor noise
        if noise_std > 0.0:
            crop = crop + rng.normal(0.0, noise_std, size=crop.shape).astype(np.float32)

        # Black padding strictly outside native 1264x902 image
        valid_x = (nat_x >= 0.0) & (nat_x < float(IMG_W))
        valid_y = (nat_y >= 0.0) & (nat_y < float(IMG_H))
        if not (valid_x.all() and valid_y.all()):
            in_bounds = valid_y[:, None] & valid_x[None, :]
            crop[~in_bounds] = 0.0

        frames[t] = np.clip(np.rint(crop), 0.0, 255.0).astype(np.uint8)

    return {
        "record": (frames, xy_obs, conf, bank, probe, displacement),
        "truth": truth,
        "spacing": spacing,
        "n_obs": n_obs,
        "n_pred": n_pred,
        "meta": {
            "regime": fixture.name, "profile": spec.name,
            "radius": radius,
            "rho": rho,
            "v_tissue": v_tissue.tolist(),
            "osc_amp": osc_amp,
            "gain": test_gain,
            "total_rot": total_rot,
        },
    }


def make_regime_schedule(regime_idx: int, panel_seed: int, movies_per_regime: int = 384, batch_size: int = 8) -> List[List[Tuple[int, int, int]]]:
    """Build deterministic mixed-length batch schedule for one regime.

    Each regime has equal counts of the 4 (spacing, cut_kf) pairs:
    (2, 3), (2, 6), (3, 3), (3, 6).
    Batches of 8 contain 2 of each configuration in deterministically shuffled order.
    """
    assert movies_per_regime % batch_size == 0
    assert batch_size == 8
    n_batches = movies_per_regime // batch_size
    rng = np.random.default_rng(panel_seed + 997 * regime_idx)
    combos = [(2, 3), (2, 6), (3, 3), (3, 6)]
    batches: List[List[Tuple[int, int, int]]] = []
    for b in range(n_batches):
        items = []
        for rep in range(2):
            for s, cut in combos:
                seed = int(rng.integers(1, 2**31 - 1))
                items.append((s, cut, seed))
        perm = rng.permutation(len(items))
        batches.append([items[int(i)] for i in perm])
    return batches
