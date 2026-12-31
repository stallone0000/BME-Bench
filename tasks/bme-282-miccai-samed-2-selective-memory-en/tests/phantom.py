"""Independent 12-regime cardiac short-axis MR cine polar phantom generator."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

N_ANG = 48
N_RAD = 48
N_FRAMES = 33
THETA = (2.0 * np.pi / N_ANG) * np.arange(N_ANG, dtype=np.float64)
COS_T = np.cos(THETA)
SIN_T = np.sin(THETA)

R_SUB = 5
DR_SUB = 1.0 / R_SUB
R_SUB_GRID = np.arange(-2.0, 49.0 + 0.5 * DR_SUB, DR_SUB, dtype=np.float64)  # 256 points
R_SAMPLE_IDX = np.arange(N_RAD, dtype=np.int64) * R_SUB + int(round(2.0 * R_SUB))

REGIME_NAMES = [
    "R00_nominal_baseline",
    "R01_papillary_intracavitary",
    "R02_exterior_bright_interface",
    "R03_regional_wall_motion",
    "R04_center_motion_drift",
    "R05_slice_migration",
    "R06_localized_signal_loss",
    "R07_spatial_gain_unclipped",
    "R08_heavy_noise_blur",
    "R09_motion_ghosts",
    "R10_adversarial_proposals",
    "R11_compound_stress",
]


def _cardiac_wave_raw(phi: np.ndarray) -> np.ndarray:
    u = 2.0 * np.pi * (phi - 0.02)
    return (
        0.50
        - 0.46 * np.cos(u)
        + 0.14 * np.sin(u)
        - 0.13 * np.cos(2.0 * u)
        + 0.05 * np.sin(2.0 * u)
        - 0.03 * np.cos(3.0 * u)
    )


_GRID_PHI = np.linspace(0.0, 1.0, 4096, endpoint=False)
_WAVE_RAW_GRID = _cardiac_wave_raw(_GRID_PHI)
_WAVE_MIN = float(_WAVE_RAW_GRID.min())
_WAVE_MAX = float(_WAVE_RAW_GRID.max())
_WAVE_MIN_PHI = float(_GRID_PHI[int(np.argmin(_WAVE_RAW_GRID))])


def cardiac_contraction(phi: np.ndarray | float) -> np.ndarray:
    """Smooth periodic LV contraction curve in [0, 1], minimum at phi=0, peak near phi=0.38."""
    phi_arr = np.asarray(phi, dtype=np.float64) + _WAVE_MIN_PHI
    val = (_cardiac_wave_raw(phi_arr) - _WAVE_MIN) / (_WAVE_MAX - _WAVE_MIN)
    return np.clip(val, 0.0, 1.0)


def _ang_dist(theta: np.ndarray, center: float) -> np.ndarray:
    return np.arctan2(np.sin(theta - center), np.cos(theta - center))


def _eval_harmonic_curve(
    theta: np.ndarray,
    r0: float,
    amps: np.ndarray,
    phases: np.ndarray,
) -> np.ndarray:
    out = np.full_like(theta, r0, dtype=np.float64)
    for k in range(len(amps)):
        m = k + 2
        out = out + amps[k] * np.cos(m * theta - phases[k])
    return out


def _translate_polar_contour(
    base_radii_fn,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Exact ray-intersection of star-shaped contour shifted by (cx, cy)."""
    r = base_radii_fn(THETA)
    if abs(cx) < 1e-12 and abs(cy) < 1e-12:
        return r
    # Fixed-point / damped iteration: point (r cos t - cx, r sin t - cy) has polar (rho, alpha)
    # where rho == base_radii_fn(alpha).
    for _ in range(10):
        dx = r * COS_T - cx
        dy = r * SIN_T - cy
        alpha = np.arctan2(dy, dx)
        target = base_radii_fn(alpha)
        rho = np.hypot(dx, dy)
        # d(rho)/dr = (dx cos t + dy sin t) / rho
        drho_dr = (dx * COS_T + dy * SIN_T) / np.maximum(rho, 1e-6)
        step = (target - rho) / np.maximum(drho_dr, 0.25)
        r = r + 0.85 * step
    return r


def _smooth_sector_mask(theta: np.ndarray, center: float, half_width: float, edge: float = 0.22) -> np.ndarray:
    d = np.abs(_ang_dist(theta, center))
    x = np.clip((d - (half_width - edge)) / (2.0 * edge), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * x))


def _polar_cartesian_ghost(img: np.ndarray, shift_mm: float, phi_pe: float) -> np.ndarray:
    """Shift a 48x48 polar image along Cartesian axis phi_pe by shift_mm and resample to polar."""
    rr = np.arange(N_RAD, dtype=np.float64)[None, :]  # (1, 48)
    x = rr * COS_T[:, None] - shift_mm * np.cos(phi_pe)
    y = rr * SIN_T[:, None] - shift_mm * np.sin(phi_pe)
    r_src = np.hypot(x, y)
    ang_src = np.mod(np.arctan2(y, x), 2.0 * np.pi) * (N_ANG / (2.0 * np.pi))
    # Pad angular axis circularly by 2 bins for seamless linear interpolation
    padded = np.concatenate([img[-2:], img, img[:2]], axis=0)
    coords = np.array([ang_src + 2.0, np.clip(r_src, 0.0, N_RAD - 1.0)])
    return map_coordinates(padded, coords, order=1, mode="nearest")


def _regime_cfg(regime_id: int) -> dict:
    cfg = {
        "pap_count": 2,
        "pap_strength": (0.45, 0.62),
        "pap_w_th": (0.14, 0.20),
        "pap_w_r": (1.4, 2.0),
        "pap_frac": (0.68, 0.78),
        "ext_bright_width": (1.05, 1.35),
        "ext_sec_strength": (0.25, 0.42),
        "ext_sec_gap": (3.2, 4.8),
        "regional_hypo": False,
        "center_amp": (0.55, 0.95),
        "slice_dr": (0.20, 0.50),
        "slice_dh": (0.10, 0.28),
        "dropout_depth": (0.0, 0.0),
        "dropout_episodes": 0,
        "gain_amp": (0.12, 0.20),
        "gain_scale": (0.95, 1.10),
        "gain_drift": 0.05,
        "sigma_r": (0.76, 0.96),
        "sigma_th": (0.50, 0.70),
        "noise_sigma": (0.050, 0.064),
        "ghost_alpha": (0.0, 0.04),
        "ghost_shift": (2.6, 4.6),
        "hint_scale": 1.05,
        "hint_corrupt_rays": False,
    }
    if regime_id == 0:
        pass
    elif regime_id == 1:  # papillary_intracavitary
        cfg["pap_count"] = 3
        cfg["pap_strength"] = (0.78, 0.94)
        cfg["pap_w_th"] = (0.18, 0.25)
        cfg["pap_w_r"] = (1.8, 2.6)
        cfg["pap_frac"] = (0.77, 0.85)
    elif regime_id == 2:  # exterior_bright_interface
        cfg["ext_bright_width"] = (1.40, 1.75)
        cfg["ext_sec_strength"] = (0.76, 0.94)
        cfg["ext_sec_gap"] = (3.4, 5.0)
    elif regime_id == 3:  # regional_wall_motion
        cfg["regional_hypo"] = True
    elif regime_id == 4:  # center_motion_drift
        cfg["center_amp"] = (2.0, 3.1)
    elif regime_id == 5:  # slice_migration
        cfg["slice_dr"] = (1.7, 2.5)
        cfg["slice_dh"] = (0.70, 1.15)
    elif regime_id == 6:  # localized_signal_loss
        cfg["dropout_depth"] = (0.72, 0.85)
        cfg["dropout_episodes"] = 2
    elif regime_id == 7:  # spatial_gain_unclipped
        cfg["gain_amp"] = (0.36, 0.48)
        cfg["gain_scale"] = (1.05, 1.42)
        cfg["gain_drift"] = 0.16
    elif regime_id == 8:  # heavy_noise_blur
        cfg["sigma_r"] = (0.98, 1.18)
        cfg["sigma_th"] = (0.72, 0.94)
        cfg["noise_sigma"] = (0.070, 0.088)
    elif regime_id == 9:  # motion_ghosts
        cfg["ghost_alpha"] = (0.26, 0.36)
        cfg["ghost_shift"] = (2.6, 4.6)
    elif regime_id == 10:  # adversarial_proposals
        cfg["hint_scale"] = 1.95
        cfg["hint_corrupt_rays"] = True
    elif regime_id == 11:  # compound_stress
        cfg["pap_count"] = 2
        cfg["pap_strength"] = (0.64, 0.80)
        cfg["pap_w_th"] = (0.16, 0.22)
        cfg["pap_w_r"] = (1.6, 2.2)
        cfg["pap_frac"] = (0.72, 0.80)
        cfg["ext_bright_width"] = (1.30, 1.65)
        cfg["ext_sec_strength"] = (0.62, 0.80)
        cfg["ext_sec_gap"] = (3.6, 5.2)
        cfg["regional_hypo"] = True
        cfg["center_amp"] = (1.3, 2.0)
        cfg["slice_dr"] = (1.1, 1.6)
        cfg["slice_dh"] = (0.45, 0.75)
        cfg["dropout_depth"] = (0.55, 0.70)
        cfg["dropout_episodes"] = 1
        cfg["gain_amp"] = (0.25, 0.35)
        cfg["gain_scale"] = (1.00, 1.26)
        cfg["gain_drift"] = 0.09
        cfg["sigma_r"] = (0.86, 1.04)
        cfg["sigma_th"] = (0.60, 0.80)
        cfg["noise_sigma"] = (0.058, 0.072)
        cfg["ghost_alpha"] = (0.16, 0.24)
        cfg["ghost_shift"] = (2.6, 4.6)
        cfg["hint_scale"] = 1.50
        cfg["hint_corrupt_rays"] = True
    else:
        raise ValueError(f"Unknown regime_id={regime_id}")
    return cfg


def generate_study(regime_id: int, study_id: int, master_seed: int = 20260401) -> dict:
    """Generate one independent 33-frame cardiac MR cine study."""
    seed = (master_seed + regime_id * 10007 + study_id * 977) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    cfg = _regime_cfg(regime_id)

    # 1. Cardiac phase trajectory (~16 frames/cycle, varying within study)
    p0 = rng.uniform(15.0, 17.2)
    hrv_amp = rng.uniform(0.04, 0.11)
    hrv_phi = rng.uniform(0.0, 2.0 * np.pi)
    hrv_slope = rng.uniform(-0.07, 0.07)
    phase0 = rng.uniform(-0.035, 0.035) % 1.0

    phases_unwrapped = np.zeros(N_FRAMES, dtype=np.float64)
    phases_unwrapped[0] = phase0
    for t in range(1, N_FRAMES):
        per_t = p0 * (1.0 + hrv_amp * np.sin(2.0 * np.pi * t / 26.0 + hrv_phi) + hrv_slope * (t / 32.0 - 0.5))
        phases_unwrapped[t] = phases_unwrapped[t - 1] + 1.0 / per_t
    phases = np.mod(phases_unwrapped, 1.0).astype(np.float32)

    # 2. Base LV anatomy (realistic mid-ventricular LV dimensions)
    r_ed = rng.uniform(19.0, 22.8)
    dr_sys = rng.uniform(4.8, 6.8)
    h_ed = rng.uniform(5.8, 7.6)
    thick_base = rng.uniform(0.36, 0.50)

    endo_amps = np.array([rng.uniform(0.6, 1.5), rng.uniform(0.25, 0.60), rng.uniform(0.08, 0.22)])
    endo_ph = rng.uniform(0.0, 2.0 * np.pi, size=3)
    sys_amps = endo_amps * rng.uniform(0.85, 1.25, size=3)
    sys_ph = endo_ph + rng.uniform(-0.35, 0.35, size=3)

    h_amps = np.array([rng.uniform(0.30, 0.75), rng.uniform(0.15, 0.40)])
    h_ph = rng.uniform(0.0, 2.0 * np.pi, size=2)

    # Regional wall thickening / hypokinesis modulation
    if cfg["regional_hypo"]:
        hypo_ang = rng.uniform(0.0, 2.0 * np.pi)
        hypo_hw = rng.uniform(0.75, 1.05)
        hypo_mask = _smooth_sector_mask(THETA, hypo_ang, hypo_hw, edge=0.35)
        hyper_mask = _smooth_sector_mask(THETA, (hypo_ang + np.pi) % (2.0 * np.pi), 0.90, edge=0.40)
        endo_reg = 1.0 - rng.uniform(0.65, 0.82) * hypo_mask + rng.uniform(0.14, 0.26) * hyper_mask
        thick_reg = thick_base * (1.0 - rng.uniform(0.75, 0.90) * hypo_mask + rng.uniform(0.25, 0.45) * hyper_mask)
        lag_theta = rng.uniform(0.045, 0.085) * hypo_mask
    else:
        reg_ang = rng.uniform(0.0, 2.0 * np.pi)
        endo_reg = 1.0 + rng.uniform(0.06, 0.14) * np.cos(THETA - reg_ang)
        thick_reg = thick_base * (1.0 + rng.uniform(0.08, 0.18) * np.cos(THETA - reg_ang + 0.7))
        lag_theta = rng.uniform(0.0, 0.02) * np.sin(THETA - reg_ang)

    # Slice migration trajectory
    slice_sign = rng.choice([-1.0, 1.0])
    slice_dr_amp = slice_sign * rng.uniform(*cfg["slice_dr"])
    slice_dh_amp = -slice_sign * rng.uniform(*cfg["slice_dh"])
    slice_freq = rng.uniform(0.35, 0.85)
    t_norm = np.linspace(0.0, 1.0, N_FRAMES)
    slice_curve = 0.75 * t_norm + 0.25 * np.sin(np.pi * slice_freq * t_norm)
    slice_curve = slice_curve - slice_curve[0]

    # Residual center motion trajectory (cx(t), cy(t))
    c_amp = rng.uniform(*cfg["center_amp"])
    c_ang = rng.uniform(0.0, 2.0 * np.pi)
    c_drift_ang = rng.uniform(0.0, 2.0 * np.pi)
    c_cardiac_x = 0.55 * c_amp * np.cos(c_ang)
    c_cardiac_y = 0.55 * c_amp * np.sin(c_ang)
    c_drift_x = 0.55 * c_amp * np.cos(c_drift_ang)
    c_drift_y = 0.55 * c_amp * np.sin(c_drift_ang)

    # 3. Generate continuous ground truth contours (N_FRAMES, 2, 48) in float64
    gt_contours = np.zeros((N_FRAMES, 2, N_ANG), dtype=np.float64)
    s_mean_t = np.zeros(N_FRAMES, dtype=np.float64)
    for t in range(N_FRAMES):
        phi_t = float(phases[t])
        s_t = cardiac_contraction(phi_t - lag_theta)
        s_mean_t[t] = float(cardiac_contraction(phi_t))
        sc = slice_curve[t]

        # Base curves as functions of arbitrary angle alpha
        e_amps_t = (1.0 - s_mean_t[t]) * endo_amps + s_mean_t[t] * sys_amps
        e_ph_t = (1.0 - s_mean_t[t]) * endo_ph + s_mean_t[t] * sys_ph

        def endo_fn(alpha):
            s_a = cardiac_contraction(phi_t - np.interp(alpha % (2 * np.pi), THETA, lag_theta, period=2 * np.pi))
            reg_a = np.interp(alpha % (2 * np.pi), THETA, endo_reg, period=2 * np.pi)
            base = _eval_harmonic_curve(alpha, r_ed + slice_dr_amp * sc, e_amps_t, e_ph_t)
            return base - dr_sys * reg_a * s_a

        def epi_fn(alpha):
            s_a = cardiac_contraction(phi_t - np.interp(alpha % (2 * np.pi), THETA, lag_theta, period=2 * np.pi))
            treg_a = np.interp(alpha % (2 * np.pi), THETA, thick_reg, period=2 * np.pi)
            h_base_a = _eval_harmonic_curve(alpha, h_ed + slice_dh_amp * sc, h_amps, h_ph)
            return endo_fn(alpha) + h_base_a * (1.0 + treg_a * s_a)

        cx = c_cardiac_x * (s_mean_t[t] - s_mean_t[0]) + c_drift_x * (0.7 * t_norm[t] + 0.3 * np.sin(2 * np.pi * t_norm[t]))
        cy = c_cardiac_y * (s_mean_t[t] - s_mean_t[0]) + c_drift_y * (0.7 * t_norm[t] + 0.3 * np.cos(2 * np.pi * t_norm[t]) - 0.3)

        a_t = _translate_polar_contour(endo_fn, cx, cy)
        b_t = _translate_polar_contour(epi_fn, cx, cy)

        # Safety verify margins well inside hard geometry
        a_t = np.clip(a_t, 7.0, 34.0)
        b_t = np.clip(np.maximum(b_t, a_t + 3.5), 10.5, 40.0)
        gt_contours[t, 0] = a_t
        gt_contours[t, 1] = b_t

    # Verify GT hard geometry strictly
    assert np.all(gt_contours >= 6.0) and np.all(gt_contours <= 41.0)
    assert np.all(gt_contours[:, 1] - gt_contours[:, 0] >= 3.0)
    jumps = np.abs(np.roll(gt_contours, -1, axis=2) - gt_contours)
    assert np.all(jumps <= 3.2), f"GT jump too large: {jumps.max()}"

    # 4. Tissue intensities and anatomical structures
    i_blood = rng.uniform(0.84, 0.96)
    i_myo = rng.uniform(0.30, 0.38)
    i_lung = rng.uniform(0.06, 0.13)
    i_rv = rng.uniform(0.74, 0.92)
    # Exterior mediastinum/fat/liver has genuine contrast vs myocardium (dark pericardial border or brighter fat/tissue)
    i_tis = rng.uniform(0.11, 0.17) if rng.random() < 0.55 else rng.uniform(0.54, 0.66)
    i_outer = rng.uniform(0.14, 0.24)
    i_sec_bright = rng.uniform(0.74, 0.94)

    theta_orient = rng.uniform(0.0, 2.0 * np.pi)
    rv_hw = 0.5 * rng.uniform(*cfg["ext_bright_width"])
    lung_center = (theta_orient + np.pi + rng.uniform(-0.25, 0.25)) % (2.0 * np.pi)
    lung_hw = rng.uniform(0.95, 1.25)

    w_rv = _smooth_sector_mask(THETA, theta_orient, rv_hw, edge=0.16)
    w_lung = _smooth_sector_mask(THETA, lung_center, lung_hw, edge=0.18) * (1.0 - w_rv)
    w_tis = np.clip(1.0 - w_rv - w_lung, 0.0, 1.0)
    rv_thick = rng.uniform(6.0, 10.5) + rng.uniform(0.8, 2.0) * np.cos(THETA - theta_orient)

    # Secondary exterior bright interface (epicardial fat / pericardial rim / vessel)
    sec_strength = rng.uniform(*cfg["ext_sec_strength"])
    sec_center = (theta_orient + rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.9)) % (2.0 * np.pi)
    sec_hw = rng.uniform(0.70, 1.25)
    sec_mask = _smooth_sector_mask(THETA, sec_center, sec_hw, edge=0.22)
    sec_gap = rng.uniform(*cfg["ext_sec_gap"])
    sec_width = rng.uniform(2.4, 3.8)

    # Papillary muscles
    n_pap = cfg["pap_count"]
    base_pap_ang = rng.uniform(0.0, 2.0 * np.pi)
    pap_angs = [(base_pap_ang + k * (2.0 * np.pi / n_pap) + rng.uniform(-0.35, 0.35)) % (2.0 * np.pi) for k in range(n_pap)]
    pap_rot = rng.uniform(-0.10, 0.10, size=n_pap)
    pap_fracs = rng.uniform(*cfg["pap_frac"], size=n_pap)
    pap_w_th = rng.uniform(*cfg["pap_w_th"], size=n_pap)
    pap_w_r = rng.uniform(*cfg["pap_w_r"], size=n_pap)
    pap_str = rng.uniform(*cfg["pap_strength"], size=n_pap)
    pap_int = i_myo + rng.uniform(-0.02, 0.06, size=n_pap)

    # Spatial gain field parameters
    gain_scale = rng.uniform(*cfg["gain_scale"])
    gain_amp = rng.uniform(*cfg["gain_amp"])
    gain_phi = rng.uniform(0.0, 2.0 * np.pi)
    gain_rad_slope = rng.uniform(-0.16, 0.16)
    gain_drift_amp = rng.uniform(-cfg["gain_drift"], cfg["gain_drift"])

    # Localized signal loss episodes
    dropouts = []
    for ep in range(cfg["dropout_episodes"]):
        d_depth = rng.uniform(*cfg["dropout_depth"])
        d_ang = rng.uniform(0.0, 2.0 * np.pi)
        d_w_th = rng.uniform(0.38, 0.62)
        d_r0 = rng.uniform(16.0, 30.0)
        d_w_r = rng.uniform(6.0, 10.5)
        if ep == 0:
            t_center = rng.uniform(6.0, 14.0)
            t_w = rng.uniform(2.5, 4.5)
        else:
            t_center = rng.uniform(18.0, 28.0)
            t_w = rng.uniform(3.0, 5.5)
        dropouts.append((d_depth, d_ang, d_w_th, d_r0, d_w_r, t_center, t_w))

    # PSF, noise, ghost parameters
    sigma_r = rng.uniform(*cfg["sigma_r"])
    sigma_th = rng.uniform(*cfg["sigma_th"])
    noise_sigma = rng.uniform(*cfg["noise_sigma"])
    ghost_alpha = rng.uniform(*cfg["ghost_alpha"])
    ghost_shift = rng.uniform(*cfg["ghost_shift"])
    ghost_phi = rng.uniform(0.0, np.pi)

    # Wall speed per frame for ghost modulation
    speed_t = np.zeros(N_FRAMES, dtype=np.float64)
    speed_t[1:] = np.mean(np.abs(gt_contours[1:] - gt_contours[:-1]), axis=(1, 2))
    speed_t[0] = speed_t[1]
    speed_ref = max(float(np.percentile(speed_t, 85)), 0.4)

    # Subtle tissue texture
    blood_tex_phi = rng.uniform(0.0, 2.0 * np.pi)
    myo_tex_phi = rng.uniform(0.0, 2.0 * np.pi)

    # 5. Render images (N_FRAMES, 48, 48) float32
    images = np.zeros((N_FRAMES, N_ANG, N_RAD), dtype=np.float32)
    r_sub_2d = R_SUB_GRID[None, :]  # (1, 256)
    r_48_2d = np.arange(N_RAD, dtype=np.float64)[None, :]  # (1, 48)

    for t in range(N_FRAMES):
        a = gt_contours[t, 0][:, None]  # (48, 1)
        b = gt_contours[t, 1][:, None]

        # Exact sub-bin continuous coverage fractions centered at a and b
        f_cav = np.clip((a - r_sub_2d) / DR_SUB + 0.5, 0.0, 1.0)
        f_in_epi = np.clip((b - r_sub_2d) / DR_SUB + 0.5, 0.0, 1.0)
        f_wall = np.clip(f_in_epi - f_cav, 0.0, 1.0)
        f_ext = np.clip(1.0 - f_in_epi, 0.0, 1.0)

        # Blood pool + subtle flow variation
        cav_img = i_blood * (1.0 + 0.025 * np.cos(THETA[:, None] - blood_tex_phi + 0.2 * t) * (r_sub_2d / 28.0))

        # Intracavitary papillary muscles (strictly inside cavity)
        for p_idx in range(n_pap):
            ang_p = (pap_angs[p_idx] + pap_rot[p_idx] * s_mean_t[t]) % (2.0 * np.pi)
            dth = _ang_dist(THETA[:, None], ang_p)
            a_at_p = float(np.interp(ang_p, THETA, gt_contours[t, 0], period=2.0 * np.pi))
            r_p = (pap_fracs[p_idx] + 0.05 * s_mean_t[t]) * a_at_p
            w_r_t = pap_w_r[p_idx] * (1.0 + 0.12 * s_mean_t[t])
            blob = np.exp(-0.5 * ((dth / pap_w_th[p_idx]) ** 2 + ((r_sub_2d - r_p) / w_r_t) ** 2) ** 1.35)
            mix = pap_str[p_idx] * blob
            cav_img = cav_img * (1.0 - mix) + pap_int[p_idx] * mix

        # Myocardium
        myo_img = i_myo * (1.0 + 0.03 * np.sin(2.0 * THETA[:, None] - myo_tex_phi))

        # Heterogeneous exterior (RV directly abuts septum at r=b; dark outer RV wall beyond rv_thick)
        r_out = r_sub_2d - b  # distance outside epicardium
        rv_in = np.clip((rv_thick[:, None] - r_out) / 0.8, 0.0, 1.0)
        ext_rv = i_outer * (1.0 - rv_in) + i_rv * rv_in
        ext_base = w_rv[:, None] * ext_rv + w_lung[:, None] * i_lung + w_tis[:, None] * i_tis

        # Secondary exterior bright interface (fat / pericardial / chest rim cleanly outside epicardial PSF)
        if sec_strength > 0.01:
            sec_gate = np.clip((r_out - 2.6) / 0.8, 0.0, 1.0)
            sec_band = np.exp(-0.5 * ((r_out - (sec_gap + 0.5 * sec_width)) / (0.45 * sec_width)) ** 2)
            sec_mix = sec_strength * sec_mask[:, None] * sec_band * sec_gate
            ext_base = ext_base * (1.0 - sec_mix) + i_sec_bright * sec_mix

        # Combine tissue compartments cleanly
        sub_img = f_cav * cav_img + f_wall * myo_img + f_ext * ext_base

        # Apply symmetric PSF blur in supersampled radial + circular angular coordinates
        sub_img = gaussian_filter1d(sub_img, sigma=sigma_r * R_SUB, axis=1, mode="nearest")
        sub_img = gaussian_filter1d(sub_img, sigma=sigma_th, axis=0, mode="wrap")

        # Exact integer millimeter sampling (r = 0..47, zero half-pixel offset)
        img = sub_img[:, R_SAMPLE_IDX]

        # Spatial gain shading (smooth multiplicative, unclipped!)
        g_t = gain_scale * (1.0 + gain_drift_amp * np.sin(np.pi * t_norm[t])) * (
            1.0 + gain_amp * np.cos(THETA[:, None] - gain_phi) + gain_rad_slope * ((r_48_2d - 22.0) / 24.0)
        )
        g_t = np.maximum(g_t, 0.25)
        img = img * g_t

        # Localized signal loss
        for d_depth, d_ang, d_w_th, d_r0, d_w_r, t_center, t_w in dropouts:
            tw = np.exp(-0.5 * ((t - t_center) / t_w) ** 2)
            if tw > 1e-3:
                dth = _ang_dist(THETA[:, None], d_ang)
                sp = np.exp(-0.5 * ((dth / d_w_th) ** 2 + ((r_48_2d - d_r0) / d_w_r) ** 2))
                img = img * (1.0 - d_depth * tw * sp)

        # Motion ghosts along phase-encoding axis
        if ghost_alpha > 0.005:
            w_g = ghost_alpha * min(1.25, speed_t[t] / speed_ref)
            g_pos = _polar_cartesian_ghost(img, ghost_shift, ghost_phi)
            g_neg = _polar_cartesian_ghost(img, -ghost_shift, ghost_phi)
            img = (1.0 - 0.35 * w_g) * img + 0.5 * w_g * (g_pos + g_neg)

        # Exact Rician magnitude MR noise (strictly nonnegative, unclipped)
        n_re = rng.normal(0.0, noise_sigma, size=(N_ANG, N_RAD))
        n_im = rng.normal(0.0, noise_sigma, size=(N_ANG, N_RAD))
        img_noisy = np.hypot(np.maximum(img, 0.0) + n_re, n_im)
        images[t] = img_noisy.astype(np.float32)

    # 6. Automated proposals (hint): exact float32 at t=0, correlated biased drift for t>=1
    hints = np.zeros((N_FRAMES, 2, N_ANG), dtype=np.float32)
    hints[0] = gt_contours[0].astype(np.float32)

    hs = cfg["hint_scale"]
    # Correlated AR(1) temporal drift + angular harmonic bias + phase lag + localized failure
    lag_frames = rng.uniform(0.7, 1.8) * min(hs, 1.6)
    bias_endo_0 = rng.normal(0.0, 0.9 * hs)
    bias_thick_0 = rng.normal(0.0, 0.9 * hs)

    # Temporal AR(1) harmonic state (2 surfaces x 4 harmonics: dc, cos1, sin1, cos2, sin2, cos3, sin3)
    ar_state = np.zeros((2, 7), dtype=np.float64)
    rho_t = rng.uniform(0.80, 0.91)
    basis = np.stack([
        np.ones(N_ANG),
        np.cos(THETA), np.sin(THETA),
        np.cos(2 * THETA), np.sin(2 * THETA),
        np.cos(3 * THETA), np.sin(3 * THETA),
    ], axis=0)  # (7, 48)
    innov_scales = np.array([0.55, 0.50, 0.50, 0.35, 0.35, 0.22, 0.22]) * hs

    # Localized sector failure bump in hint
    fail_ang = rng.uniform(0.0, 2.0 * np.pi)
    fail_t0 = rng.uniform(5.0, 26.0)
    fail_amp = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 3.8) * hs
    fail_surf = int(rng.integers(0, 2))
    fail_mask = np.exp(-0.5 * (_ang_dist(THETA, fail_ang) / 0.42) ** 2)

    for t in range(1, N_FRAMES):
        # Lagged truth
        t_lag = max(0.0, t - lag_frames)
        t_lo = int(np.floor(t_lag))
        t_hi = min(N_FRAMES - 1, t_lo + 1)
        frac = t_lag - t_lo
        lagged = (1.0 - frac) * gt_contours[t_lo] + frac * gt_contours[t_hi]

        # Correlated surface innovation
        z_common = rng.normal(0.0, 1.0, size=7)
        z_ind = rng.normal(0.0, 1.0, size=(2, 7))
        innov = (0.65 * z_common[None, :] + 0.76 * z_ind) * innov_scales[None, :]
        ar_state = rho_t * ar_state + np.sqrt(1.0 - rho_t ** 2) * innov

        err = ar_state @ basis  # (2, 48)
        err[0] += bias_endo_0
        err[1] += bias_endo_0 + bias_thick_0

        # Localized sector failure
        tw_fail = np.exp(-0.5 * ((t - fail_t0) / 4.0) ** 2)
        err[fail_surf] += fail_amp * tw_fail * fail_mask

        # High-frequency jagged noise
        err += rng.normal(0.0, 0.35 * hs, size=(2, N_ANG))

        h_t = lagged + err

        # Occasional out-of-order / out-of-bounds rays in adversarial proposal regimes
        if cfg["hint_corrupt_rays"] and rng.random() < 0.35:
            j0 = int(rng.integers(0, N_ANG))
            span = int(rng.integers(3, 8))
            idx = (j0 + np.arange(span)) % N_ANG
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Swap inner and outer
                tmp = h_t[0, idx].copy()
                h_t[0, idx] = h_t[1, idx] + rng.uniform(0.5, 2.5)
                h_t[1, idx] = tmp - rng.uniform(0.5, 2.5)
            elif mode == 1:
                # Out-of-bounds spike high
                h_t[1, idx] = rng.uniform(44.5, 51.0, size=span)
            else:
                # Out-of-bounds spike low
                h_t[0, idx] = rng.uniform(-2.0, 3.2, size=span)

        hints[t] = h_t.astype(np.float32)

    return {
        "regime_id": regime_id,
        "regime_name": REGIME_NAMES[regime_id],
        "study_id": study_id,
        "phases": phases,
        "images": images,
        "hints": hints,
        "gt": gt_contours,  # float64 continuous reference contours
    }


def generate_edge_case_studies(master_seed: int = 20260999) -> list[dict]:
    """Generate adversarial boundary & malformed-input stress studies for hard-geometry/stability checks."""
    studies = []

    # Edge 0: Exact phase=0.0 and phase=1.0 wraparound + completely swapped hint[0] > hint[1]
    s0 = generate_study(0, 100, master_seed=master_seed)
    s0["phases"][0] = np.float32(0.0)
    s0["phases"][16] = np.float32(1.0)
    s0["phases"][32] = np.float32(1.0)
    for t in range(1, N_FRAMES):
        s0["hints"][t] = s0["hints"][t, ::-1].copy()
    s0["edge_name"] = "E0_phase_wrap_and_swapped_hints"
    studies.append(s0)

    # Edge 1: Extreme out-of-bounds hints (-20..+90 mm) and massive radial jumps (>20 mm)
    s1 = generate_study(10, 101, master_seed=master_seed)
    rng = np.random.default_rng(master_seed + 101)
    for t in range(1, N_FRAMES):
        s1["hints"][t, 0, ::2] = rng.uniform(-15.0, 2.0, size=N_ANG // 2).astype(np.float32)
        s1["hints"][t, 1, 1::2] = rng.uniform(46.0, 85.0, size=N_ANG // 2).astype(np.float32)
    s1["edge_name"] = "E1_extreme_oob_jagged_hints"
    studies.append(s1)

    # Edge 2: High unclipped gain (intensities up to ~3.0) and very low gain (~0.15)
    s2 = generate_study(7, 102, master_seed=master_seed)
    s2["images"][1:17] = (s2["images"][1:17] * 2.1).astype(np.float32)
    s2["images"][17:] = (s2["images"][17:] * 0.22).astype(np.float32)
    s2["edge_name"] = "E2_extreme_gain_unclipped_and_dim"
    studies.append(s2)

    # Edge 3: Near-constraint tight geometry (thin wall ~3.2 mm, small cavity ~7.5 mm, large outer ~39 mm)
    s3 = generate_study(0, 103, master_seed=master_seed)
    # Rescale frame 0 prompt cleanly within hard geometry bounds
    a0 = np.full(N_ANG, 7.5, dtype=np.float32) + 0.5 * np.cos(THETA).astype(np.float32)
    b0 = a0 + np.float32(3.0)
    s3["hints"][0] = np.stack([a0, b0], axis=0)
    s3["edge_name"] = "E3_near_boundary_tight_wall"
    studies.append(s3)

    # Edge 4: Severe sudden multi-frame blackout (localized + global dark frames)
    s4 = generate_study(6, 104, master_seed=master_seed)
    s4["images"][10:14] = (s4["images"][10:14] * 0.05).astype(np.float32)
    s4["edge_name"] = "E4_severe_transient_darkout"
    studies.append(s4)

    return studies


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    for r in range(12):
        sts = [generate_study(r, s) for s in range(10)]
        img_max = max(st["images"].max() for st in sts)
        img_min = min(st["images"].min() for st in sts)
        hint_mae = np.mean([np.abs(st["hints"][1:] - st["gt"][1:]) for st in sts])
        vel_mae = np.mean([np.abs(st["gt"][1:] - st["gt"][:-1]) for st in sts])
        print(
            f"R{r:02d} {REGIME_NAMES[r]:30s} | img=[{img_min:.3f}, {img_max:.3f}] "
            f"| hint_MAE={hint_mae:.2f}mm | mean_vel={vel_mae:.2f}mm/f"
        )
    print(f"Generated 120 studies in {time.perf_counter() - t0:.2f}s")
