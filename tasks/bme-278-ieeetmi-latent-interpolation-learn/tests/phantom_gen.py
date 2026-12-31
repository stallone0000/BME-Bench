"""Independent 16-regime cardiac short-axis cine phantom and k-space simulator."""
import numpy as np
from scipy.ndimage import gaussian_filter


REGIMES = [
    {
        "name": "R01_nominal_normal",
        "sigma": 0.022,
        "p_out": 0.008,
        "sigma_out": 0.40,
        "d0_min": 0.8,
        "d0_max": 2.4,
        "amp_min": 0.12,
        "amp_max": 0.32,
        "curv": 0.95,
        "taper": 2.7,
        "r_endo_mid": 9.2,
        "wall": 4.2,
        "wall_asym": 0.16,
        "ef_rad": 0.29,
        "sys_skew": 0.20,
        "twist_z": 0.45,
        "twist_t": 0.22,
        "pap_amp": 1.5,
        "rv_size": 1.00,
        "I_lv": 0.58,
        "I_rv": 0.52,
        "I_myo": 0.205,
        "I_bg": 0.050,
        "shade": 0.08,
        "gz": 0.05,
        "bg_amp": 0.045,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.85,
    },
    {
        "name": "R02_high_noise",
        "sigma": 0.043,
        "p_out": 0.010,
        "sigma_out": 0.42,
        "d0_min": 1.0,
        "d0_max": 2.8,
        "amp_min": 0.15,
        "amp_max": 0.35,
        "curv": 0.95,
        "taper": 2.6,
        "r_endo_mid": 9.0,
        "wall": 4.3,
        "wall_asym": 0.15,
        "ef_rad": 0.28,
        "sys_skew": 0.18,
        "twist_z": 0.42,
        "twist_t": 0.20,
        "pap_amp": 1.4,
        "rv_size": 1.00,
        "I_lv": 0.57,
        "I_rv": 0.51,
        "I_myo": 0.205,
        "I_bg": 0.050,
        "shade": 0.08,
        "gz": 0.05,
        "bg_amp": 0.045,
        "pv_sigma": 0.70,
        "cardiac_shift": 0.80,
    },
    {
        "name": "R03_heavy_interference",
        "sigma": 0.029,
        "p_out": 0.0185,
        "sigma_out": 0.58,
        "d0_min": 1.4,
        "d0_max": 3.4,
        "amp_min": 0.18,
        "amp_max": 0.40,
        "curv": 1.00,
        "taper": 2.8,
        "r_endo_mid": 9.3,
        "wall": 4.1,
        "wall_asym": 0.18,
        "ef_rad": 0.30,
        "sys_skew": 0.20,
        "twist_z": 0.48,
        "twist_t": 0.24,
        "pap_amp": 1.6,
        "rv_size": 1.02,
        "I_lv": 0.59,
        "I_rv": 0.53,
        "I_myo": 0.205,
        "I_bg": 0.052,
        "shade": 0.09,
        "gz": 0.05,
        "bg_amp": 0.045,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.85,
    },
    {
        "name": "R04_extreme_static_motion",
        "sigma": 0.025,
        "p_out": 0.011,
        "sigma_out": 0.44,
        "d0_min": 3.0,
        "d0_max": 4.45,
        "amp_min": 0.20,
        "amp_max": 0.45,
        "curv": 1.00,
        "taper": 2.8,
        "r_endo_mid": 9.1,
        "wall": 4.2,
        "wall_asym": 0.16,
        "ef_rad": 0.30,
        "sys_skew": 0.20,
        "twist_z": 0.45,
        "twist_t": 0.22,
        "pap_amp": 1.5,
        "rv_size": 1.00,
        "I_lv": 0.58,
        "I_rv": 0.52,
        "I_myo": 0.205,
        "I_bg": 0.050,
        "shade": 0.09,
        "gz": 0.05,
        "bg_amp": 0.045,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.85,
    },
    {
        "name": "R05_strong_cyclic_motion",
        "sigma": 0.026,
        "p_out": 0.011,
        "sigma_out": 0.45,
        "d0_min": 1.2,
        "d0_max": 3.2,
        "amp_min": 0.46,
        "amp_max": 0.59,
        "curv": 1.00,
        "taper": 2.7,
        "r_endo_mid": 9.2,
        "wall": 4.2,
        "wall_asym": 0.16,
        "ef_rad": 0.31,
        "sys_skew": 0.22,
        "twist_z": 0.45,
        "twist_t": 0.24,
        "pap_amp": 1.5,
        "rv_size": 1.00,
        "I_lv": 0.58,
        "I_rv": 0.52,
        "I_myo": 0.205,
        "I_bg": 0.050,
        "shade": 0.09,
        "gz": 0.05,
        "bg_amp": 0.045,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.90,
    },
    {
        "name": "R06_strong_curvature_taper",
        "sigma": 0.024,
        "p_out": 0.009,
        "sigma_out": 0.40,
        "d0_min": 1.0,
        "d0_max": 2.8,
        "amp_min": 0.15,
        "amp_max": 0.35,
        "curv": 1.55,
        "taper": 3.6,
        "r_endo_mid": 9.4,
        "wall": 4.1,
        "wall_asym": 0.18,
        "ef_rad": 0.30,
        "sys_skew": 0.20,
        "twist_z": 0.62,
        "twist_t": 0.25,
        "pap_amp": 1.7,
        "rv_size": 1.04,
        "I_lv": 0.58,
        "I_rv": 0.53,
        "I_myo": 0.205,
        "I_bg": 0.050,
        "shade": 0.09,
        "gz": 0.06,
        "bg_amp": 0.045,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.95,
    },
    {
        "name": "R07_hypertrophic_thick_wall",
        "sigma": 0.027,
        "p_out": 0.012,
        "sigma_out": 0.45,
        "d0_min": 1.2,
        "d0_max": 3.0,
        "amp_min": 0.18,
        "amp_max": 0.38,
        "curv": 1.05,
        "taper": 2.6,
        "r_endo_mid": 7.8,
        "wall": 5.6,
        "wall_asym": 0.28,
        "ef_rad": 0.34,
        "sys_skew": 0.22,
        "twist_z": 0.52,
        "twist_t": 0.28,
        "pap_amp": 2.0,
        "rv_size": 0.94,
        "I_lv": 0.63,
        "I_rv": 0.55,
        "I_myo": 0.215,
        "I_bg": 0.050,
        "shade": 0.09,
        "gz": 0.05,
        "bg_amp": 0.045,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.85,
    },
    {
        "name": "R08_dilated_thin_wall",
        "sigma": 0.026,
        "p_out": 0.010,
        "sigma_out": 0.42,
        "d0_min": 1.0,
        "d0_max": 2.8,
        "amp_min": 0.15,
        "amp_max": 0.35,
        "curv": 1.00,
        "taper": 2.9,
        "r_endo_mid": 11.4,
        "wall": 2.9,
        "wall_asym": 0.14,
        "ef_rad": 0.14,
        "sys_skew": 0.14,
        "twist_z": 0.32,
        "twist_t": 0.12,
        "pap_amp": 1.3,
        "rv_size": 1.02,
        "I_lv": 0.49,
        "I_rv": 0.47,
        "I_myo": 0.195,
        "I_bg": 0.050,
        "shade": 0.12,
        "gz": 0.06,
        "bg_amp": 0.050,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.50,
    },
    {
        "name": "R09_hyperdynamic_high_ef",
        "sigma": 0.025,
        "p_out": 0.010,
        "sigma_out": 0.42,
        "d0_min": 1.2,
        "d0_max": 3.0,
        "amp_min": 0.18,
        "amp_max": 0.40,
        "curv": 1.05,
        "taper": 2.8,
        "r_endo_mid": 9.2,
        "wall": 4.2,
        "wall_asym": 0.16,
        "ef_rad": 0.44,
        "sys_skew": 0.34,
        "twist_z": 0.50,
        "twist_t": 0.36,
        "pap_amp": 1.6,
        "rv_size": 1.00,
        "I_lv": 0.60,
        "I_rv": 0.54,
        "I_myo": 0.205,
        "I_bg": 0.050,
        "shade": 0.09,
        "gz": 0.05,
        "bg_amp": 0.045,
        "pv_sigma": 0.68,
        "cardiac_shift": 1.35,
    },
    {
        "name": "R10_prominent_rv_eccentric",
        "sigma": 0.027,
        "p_out": 0.012,
        "sigma_out": 0.46,
        "d0_min": 1.2,
        "d0_max": 3.2,
        "amp_min": 0.18,
        "amp_max": 0.40,
        "curv": 1.20,
        "taper": 3.1,
        "r_endo_mid": 8.9,
        "wall": 4.0,
        "wall_asym": 0.18,
        "ef_rad": 0.28,
        "sys_skew": 0.20,
        "twist_z": 0.48,
        "twist_t": 0.22,
        "pap_amp": 1.5,
        "rv_size": 1.20,
        "cx_shift": 2.2,
        "cy_shift": -1.5,
        "I_lv": 0.57,
        "I_rv": 0.56,
        "I_myo": 0.205,
        "I_bg": 0.052,
        "shade": 0.10,
        "gz": 0.06,
        "bg_amp": 0.050,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.90,
    },
    {
        "name": "R11_strong_shading_low_contrast",
        "sigma": 0.032,
        "p_out": 0.013,
        "sigma_out": 0.48,
        "d0_min": 1.2,
        "d0_max": 3.2,
        "amp_min": 0.18,
        "amp_max": 0.40,
        "curv": 1.05,
        "taper": 2.9,
        "r_endo_mid": 9.3,
        "wall": 4.3,
        "wall_asym": 0.20,
        "ef_rad": 0.30,
        "sys_skew": 0.20,
        "twist_z": 0.48,
        "twist_t": 0.24,
        "pap_amp": 1.8,
        "rv_size": 1.04,
        "I_lv": 0.485,
        "I_rv": 0.465,
        "I_myo": 0.200,
        "I_bg": 0.058,
        "shade": 0.16,
        "gz": 0.09,
        "bg_amp": 0.070,
        "pv_sigma": 0.68,
        "cardiac_shift": 0.85,
    },
    {
        "name": "R12_combined_adversarial",
        "sigma": 0.039,
        "p_out": 0.017,
        "sigma_out": 0.55,
        "d0_min": 2.6,
        "d0_max": 4.25,
        "amp_min": 0.42,
        "amp_max": 0.56,
        "curv": 1.35,
        "taper": 3.2,
        "r_endo_mid": 9.2,
        "wall": 4.2,
        "wall_asym": 0.22,
        "ef_rad": 0.35,
        "sys_skew": 0.25,
        "twist_z": 0.55,
        "twist_t": 0.28,
        "pap_amp": 1.7,
        "rv_size": 1.06,
        "I_lv": 0.57,
        "I_rv": 0.52,
        "I_myo": 0.205,
        "I_bg": 0.052,
        "shade": 0.11,
        "gz": 0.06,
        "bg_amp": 0.050,
        "pv_sigma": 0.70,
        "cardiac_shift": 1.05,
    },
]


# Additional curved long-axis profiles (bowed ventricular centerline).
# Vary bow magnitude, direction, and cardiac dynamics independently.
for base, name, bow, cxs in [
    (0, "R13_bowed_normal", 5.6, 2.6),
    (4, "R14_bowed_cyclic", 6.0, 3.0),
    (6, "R15_bowed_hypertrophy", 5.4, 2.8),
    (8, "R16_bowed_hyperdynamic", 5.9, 2.5),
]:
    REGIMES.append(dict(REGIMES[base], name=name, bow=bow, cx_shift=cxs))


def generate_phantom(cfg, seed):
    """Generate a physically realistic (17, 8, 64, 64) float64 cardiac cine stack."""
    rng = np.random.default_rng(seed)

    # 4x supersampled coordinates for sub-voxel partial volume accuracy
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float64)
    y = (yy + 0.5) / 4.0 - 0.5
    x = (xx + 0.5) / 4.0 - 0.5

    curv = cfg["curv"]
    base_cx = 34.0 + cfg.get("cx_shift", 0.0) + rng.uniform(-1.5, 1.5)
    base_cy = 32.0 + cfg.get("cy_shift", 0.0) + rng.uniform(-1.5, 1.5)

    # Linear + nonlinear (quadratic) through-plane centerline trajectory
    curv_x1 = curv * rng.uniform(1.8, 2.8) * rng.choice([-1.0, 1.0])
    curv_x2 = curv * rng.uniform(0.7, 1.4) * rng.choice([-1.0, 1.0])
    curv_y1 = curv * rng.uniform(1.5, 2.5) * rng.choice([-1.0, 1.0])
    curv_y2 = curv * rng.uniform(0.6, 1.2) * rng.choice([-1.0, 1.0])

    if "bow" in cfg:
        theta = rng.uniform(0, 2 * np.pi)
        radius = cfg["bow"] * rng.uniform(0.94, 1.06)
        curv_x2, curv_y2 = radius * np.cos(theta), radius * np.sin(theta)

    r_endo_mid = cfg["r_endo_mid"] + rng.uniform(-0.5, 0.5)
    taper = cfg["taper"] + rng.uniform(-0.3, 0.3)
    taper_quad = rng.uniform(0.45, 0.85)
    wall_base = cfg["wall"] + rng.uniform(-0.25, 0.25)
    wall_asym = cfg["wall_asym"] * rng.uniform(0.85, 1.15)
    asym_ang = rng.uniform(-0.4, 0.4)

    ef_rad = cfg["ef_rad"] + rng.uniform(-0.025, 0.025)
    sys_phase = rng.uniform(-0.20, 0.20)
    sys_skew = cfg["sys_skew"]
    cardiac_shift = cfg["cardiac_shift"]

    twist_z = cfg["twist_z"] * rng.choice([-1.0, 1.0])
    twist_t = cfg["twist_t"]
    ellip = 1.0 + rng.uniform(-0.07, 0.07)
    rot0 = rng.uniform(-0.22, 0.22)

    pap_a1 = rng.uniform(0.5, 1.2)
    pap_a2 = rng.uniform(-2.4, -1.7)
    pap_amp = cfg["pap_amp"] * rng.uniform(0.85, 1.15)
    pap_drift = rng.uniform(-0.22, 0.22)

    rv_size = cfg["rv_size"] * rng.uniform(0.94, 1.06)
    rv_ang = rng.uniform(-0.22, 0.22)

    I_lv = cfg["I_lv"] + rng.uniform(-0.02, 0.02)
    I_rv = cfg["I_rv"] + rng.uniform(-0.02, 0.02)
    I_myo = cfg["I_myo"] + rng.uniform(-0.012, 0.012)
    I_bg = cfg["I_bg"] + rng.uniform(-0.010, 0.010)

    gx = cfg["shade"] * rng.uniform(-1.0, 1.0)
    gy = cfg["shade"] * rng.uniform(-1.0, 1.0)
    gz = cfg["gz"] * rng.uniform(-1.0, 1.0)
    shade_xy = 1.0 + gx * ((x - 32.0) / 32.0) + gy * ((y - 32.0) / 32.0)

    # Realistic soft background organ/chest-wall gradients
    bg_cx1, bg_cy1 = 14.0 + rng.uniform(-4.0, 6.0), 48.0 + rng.uniform(-6.0, 6.0)
    bg_cx2, bg_cy2 = 50.0 + rng.uniform(-6.0, 4.0), 46.0 + rng.uniform(-8.0, 6.0)
    bg_blob = (
        cfg["bg_amp"] * np.exp(-((x - bg_cx1) ** 2 + (y - bg_cy1) ** 2) / (2.0 * 13.0 ** 2))
        + cfg["bg_amp"] * 0.85 * np.exp(-((x - bg_cx2) ** 2 + (y - bg_cy2) ** 2) / (2.0 * 15.0 ** 2))
    )

    bg = np.clip(I_bg + bg_blob, 0.01, 0.15)
    pv_sigma = cfg["pv_sigma"]
    vol = np.zeros((17, 8, 64, 64), dtype=np.float64)

    for z in range(17):
        zn = (z - 8.0) / 8.0  # -1 (apical) .. +1 (basal)
        cx_z = base_cx + curv_x1 * zn + curv_x2 * (zn ** 2 - 1.0 / 3.0)
        cy_z = base_cy + curv_y1 * zn + curv_y2 * (zn ** 2 - 1.0 / 3.0)
        r_endo_z = r_endo_mid + taper * zn - taper_quad * (zn ** 2 - 1.0 / 3.0)
        wall_z = wall_base * (1.0 + 0.10 * zn - 0.05 * zn ** 2)
        pap_env = np.exp(-1.0 * (zn + 0.12) ** 2)
        shade_z = 1.0 + gz * zn

        for t in range(8):
            phi = 2.0 * np.pi * t / 8.0 + sys_phase
            s_raw = 0.5 * (1.0 - np.cos(phi - sys_skew * np.sin(phi)))
            contr = s_raw * (1.0 - 0.06 * zn)

            cx = cx_z - cardiac_shift * contr * np.cos(rot0)
            cy = cy_z + 0.7 * cardiac_shift * contr * np.sin(rot0 + 0.55)

            r_endo = max(2.6, r_endo_z * (1.0 - ef_rad * contr))
            thick_fac = 1.0 + 0.38 * (ef_rad / 0.30) * contr
            w_local_base = wall_z * thick_fac

            # Crop the expensive angular calculation to a box enclosing the
            # largest possible rotated epicardial ellipse in this frame.
            radius = (r_endo + w_local_base * (1.06 + abs(wall_asym))) * max(ellip, 1 / ellip)
            rows = np.searchsorted(y[:, 0], [cy - radius, cy + radius])
            cols = np.searchsorted(x[0], [cx - radius, cx + radius])
            roi = np.s_[rows[0]:rows[1], cols[0]:cols[1]]
            dx = x[0:1, roi[1]] - cx
            dy = y[roi[0], 0:1] - cy
            th = rot0 + twist_z * zn + twist_t * contr
            ct, st = np.cos(th), np.sin(th)
            rx = ct * dx + st * dy
            ry = -st * dx + ct * dy
            r = np.hypot(rx / ellip, ry * ellip)
            inside = r <= r_endo + w_local_base * (1.06 + abs(wall_asym))
            ang = np.arctan2(ry[inside], rx[inside])

            wall_theta = w_local_base * (
                1.0
                + wall_asym * np.cos(ang - np.pi - asym_ang)
                + 0.06 * np.cos(2.0 * ang + 0.35)
            )
            r_epi = r_endo + wall_theta

            da1 = (ang - pap_a1 - pap_drift * zn + np.pi) % (2*np.pi) - np.pi
            da2 = (ang - pap_a2 + pap_drift * zn + np.pi) % (2*np.pi) - np.pi
            pap = pap_amp * pap_env * (
                np.exp(-(da1 ** 2) / 0.14) + 0.88 * np.exp(-(da2 ** 2) / 0.16)
            )
            r_endo_eff = np.maximum(1.8, r_endo - pap)

            # RV crescent to the left (-x) of LV
            rv_dist = (r_endo_z + wall_z) * (0.64 + 0.06 * zn)
            rv_cx = cx - rv_dist * np.cos(rv_ang) - 1.3 * (1.0 + 0.3 * zn)
            rv_cy = cy + rv_dist * np.sin(rv_ang) + 0.75 * zn + 0.35 * contr
            rv_rx = (r_endo_z + wall_z) * rv_size * (0.86 + 0.16 * zn) * (1.0 - 0.20 * (ef_rad / 0.30) * contr)
            rv_ry = (r_endo_z + wall_z) * rv_size * (0.95 + 0.14 * zn) * (1.0 - 0.16 * (ef_rad / 0.30) * contr)
            # Two axis-aligned RV masks, then LV priority at intersections.
            dx2 = (x[0:1] - rv_cx) ** 2
            dy2 = (y[:, 0:1] - rv_cy) ** 2
            rv_b = dx2 / max(3., rv_rx)**2 + dy2 / max(3., rv_ry)**2 < 1.
            rv_e = dx2 / max(4.5, rv_rx+2)**2 + dy2 / max(4.5, rv_ry+2)**2 < 1.
            img = bg.copy()
            img[rv_e] = I_myo * 0.85
            img[rv_b] = I_rv
            img[roi][inside] = np.where(
                r[inside] < r_endo_eff, I_lv,
                np.where(r[inside] < r_epi, I_myo, img[roi][inside]),
            )
            img = np.clip(img * shade_xy * shade_z, 0.0, 1.0)

            s64 = img.reshape(64, 4, 64, 4).mean(axis=(1, 3))
            if pv_sigma > 0.0:
                s64 = gaussian_filter(s64, sigma=pv_sigma, mode="nearest")
            vol[z, t] = np.clip(s64, 0.0, 1.0)

    return vol


def simulate_acquisition(Q, cfg, seed):
    """Simulate 2-repeat 5-anchor 8-phase segmented Cartesian k-space per CONTRACT.md."""
    rng = np.random.default_rng(seed)
    anchors = Q[::4]  # (5, 8, 64, 64)

    # Exact native unshifted frequency convention f(i) = i/64 for i<32, (i-64)/64 for i>=32
    idx = np.arange(64, dtype=np.float64)
    freq = np.where(idx < 32, idx / 64.0, (idx - 64.0) / 64.0)
    fv = freq[:, None]  # (64, 1)
    fu = freq[None, :]  # (1, 64)

    # Base orthonormal 2D DFT of each anchor plane & frame
    K0 = np.fft.fft2(anchors, axes=(-2, -1), norm="ortho")  # (5, 8, 64, 64)

    shot = np.zeros((2, 5, 64), dtype=np.int64)
    k_clean = np.zeros((2, 5, 8, 64, 64), dtype=np.complex128)

    d0_min = cfg["d0_min"]
    d0_max = cfg["d0_max"]
    amp_min = cfg["amp_min"]
    amp_max = cfg["amp_max"]
    t_grid = np.arange(8, dtype=np.float64)

    for r in range(2):
        for s in range(5):
            # Each consecutive block of 4 rows contains {0, 1, 2, 3} in some order, fixed over t
            for blk in range(16):
                shot[r, s, 4 * blk : 4 * blk + 4] = rng.permutation(4)

            # Shot 0 stationary; shots 1..3 independent constant offset + single-cycle sinusoid
            dy_shot = np.zeros((4, 8), dtype=np.float64)
            dx_shot = np.zeros((4, 8), dtype=np.float64)
            for m in (1, 2, 3):
                dy0 = rng.uniform(d0_min, d0_max) * rng.choice([-1.0, 1.0])
                dx0 = rng.uniform(d0_min, d0_max) * rng.choice([-1.0, 1.0])
                ay = rng.uniform(amp_min, amp_max)
                ax = rng.uniform(amp_min, amp_max)
                phiy = rng.uniform(0.0, 2.0 * np.pi)
                phix = rng.uniform(0.0, 2.0 * np.pi)
                dy_shot[m] = dy0 + ay * np.sin(2.0 * np.pi * t_grid / 8.0 + phiy)
                dx_shot[m] = dx0 + ax * np.sin(2.0 * np.pi * t_grid / 8.0 + phix)

            row_ids = shot[r, s]  # (64,)
            for t in range(8):
                dy_row = dy_shot[row_ids, t][:, None]  # (64, 1)
                dx_row = dx_shot[row_ids, t][:, None]  # (64, 1)
                phase = np.exp(-2j * np.pi * (fv * dy_row + fu * dx_row))
                k_clean[r, s, t] = K0[s, t] * phase

    sigma = float(cfg["sigma"])
    p_out = float(cfg["p_out"])
    sigma_out = float(cfg["sigma_out"])

    noise = sigma * (rng.standard_normal(k_clean.shape) + 1j * rng.standard_normal(k_clean.shape))
    out_mask = rng.random(k_clean.shape) < p_out
    if np.any(out_mask):
        n_out = int(np.sum(out_mask))
        interf = sigma_out * (rng.standard_normal(n_out) + 1j * rng.standard_normal(n_out))
        noise[out_mask] += interf

    k = (k_clean + noise).astype(np.complex64)
    return k, shot, sigma


def generate_exam(regime_idx, exam_idx):
    """Return (regime_name, Q, k, shot, sigma) deterministically."""
    cfg = REGIMES[regime_idx]
    # Fresh blind Role-B seeds independent of any authoring seeds
    seed_anat = 519400 + regime_idx * 137 + exam_idx * 29 + 1
    seed_acq = 519400 + regime_idx * 137 + exam_idx * 29 + 2
    Q = generate_phantom(cfg, seed_anat)
    k, shot, sigma = simulate_acquisition(Q, cfg, seed_acq)
    return cfg["name"], Q, k, shot, sigma
