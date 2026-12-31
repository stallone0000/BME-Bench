"""Hidden 12-regime apical cardiac cine phantom generator for independent verification.
Constructed strictly from CONTRACT.md geometry, timing, and physical specifications.
"""
import numpy as np
from scipy.ndimage import gaussian_filter


H = 96
W = 96
N_FRAMES = 18


def bilinear_sample_edge(img: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """Exact bilinear interpolation with edge replication."""
    h, w = img.shape
    r = np.clip(rr, 0.0, h - 1.0)
    c = np.clip(cc, 0.0, w - 1.0)
    r0 = np.floor(r).astype(np.int64)
    c0 = np.floor(c).astype(np.int64)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    dr = r - r0
    dc = c - c0
    return (
        (1.0 - dr) * (1.0 - dc) * img[r0, c0]
        + (1.0 - dr) * dc * img[r0, c1]
        + dr * (1.0 - dc) * img[r1, c0]
        + dr * dc * img[r1, c1]
    )


def _correlated_field(rng: np.random.Generator, shape, sigma_r: float, sigma_c: float) -> np.ndarray:
    raw = rng.standard_normal(shape)
    filt = gaussian_filter(raw, sigma=(sigma_r, sigma_c), mode="reflect")
    return filt / (np.std(filt) + 1e-12)


def _smooth_step(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _build_base_anatomy(rng: np.random.Generator, params: dict):
    """Build apical cardiac phantom in polar (row, col) coordinates.
    Row r -> depth (r + 0.5) * 150 / 96 mm.
    Col j -> angle -45 + (j + 0.5) * 90 / 96 deg.
    """
    rr, cc = np.meshgrid(
        np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij"
    )
    r_mm = (rr + 0.5) * (150.0 / H)
    th_deg = -45.0 + (cc + 0.5) * (90.0 / W)

    lv_th0 = params["lv_th0"] + rng.uniform(-2.5, 2.5)
    lv_r_apex = params.get("lv_r_apex", 22.0) + rng.uniform(-2.0, 2.0)
    lv_r_base = params.get("lv_r_base", 88.0) + rng.uniform(-3.0, 3.0)
    lv_half_w = params.get("lv_half_w", 15.0) + rng.uniform(-1.5, 1.5)
    wall_thk_deg = params.get("wall_thk_deg", 6.8) + rng.uniform(-0.7, 0.7)
    wall_thk_mm = params.get("wall_thk_mm", 10.5) + rng.uniform(-1.0, 1.0)

    r_mid = 0.5 * (lv_r_apex + lv_r_base)
    r_rad = 0.5 * (lv_r_base - lv_r_apex)
    nr = (r_mm - r_mid) / r_rad
    taper = 0.78 + 0.28 * np.clip((r_mm - lv_r_apex) / (lv_r_base - lv_r_apex + 1e-6), 0.0, 1.0)
    nt = (th_deg - lv_th0) / (lv_half_w * taper)
    d_lv = np.sqrt(nr**2 + nt**2)

    nr_epi = (r_mm - r_mid) / (r_rad + wall_thk_mm)
    nt_epi = (th_deg - lv_th0) / (lv_half_w * taper + wall_thk_deg)
    d_epi = np.sqrt(nr_epi**2 + nt_epi**2)

    lv_cavity = 1.0 - _smooth_step(d_lv, 0.84, 1.08)
    lv_shell = _smooth_step(d_lv, 0.83, 1.07) * (1.0 - _smooth_step(d_epi, 0.87, 1.13))

    # Mitral valve orifice connecting LV and LA
    mv_open = _smooth_step(r_mm, lv_r_base - 5.0, lv_r_base + 4.0) * np.exp(
        -0.5 * ((th_deg - lv_th0) / (lv_half_w * 0.68)) ** 2
    )
    lv_shell = lv_shell * (1.0 - 0.80 * mv_open)

    # Left atrium posterior to mitral plane
    la_r0 = lv_r_base + 22.0 + rng.uniform(-2.0, 2.0)
    la_r_rad = 22.0 + rng.uniform(-2.0, 2.0)
    la_w = lv_half_w * 0.92
    d_la = np.sqrt(((r_mm - la_r0) / la_r_rad) ** 2 + ((th_deg - (lv_th0 + 1.5)) / la_w) ** 2)
    la_cavity = 1.0 - _smooth_step(d_la, 0.84, 1.08)
    la_wall = _smooth_step(d_la, 0.86, 1.07) * (1.0 - _smooth_step(d_la, 1.06, 1.28))

    # Neighboring right ventricle and right atrium
    rv_side = params.get("rv_side", -1.0)
    rv_th0 = lv_th0 + rv_side * (lv_half_w + wall_thk_deg + 8.5 + rng.uniform(-1.0, 1.0))
    d_rv = np.sqrt(((r_mm - (r_mid + 3.0)) / (r_rad * 0.88)) ** 2 + ((th_deg - rv_th0) / 9.5) ** 2)
    rv_cavity = 1.0 - _smooth_step(d_rv, 0.83, 1.08)
    rv_wall = _smooth_step(d_rv, 0.86, 1.07) * (1.0 - _smooth_step(d_rv, 1.06, 1.30))

    d_ra = np.sqrt(((r_mm - (la_r0 - 2.0)) / 18.0) ** 2 + ((th_deg - rv_th0) / 9.0) ** 2)
    ra_cavity = 1.0 - _smooth_step(d_ra, 0.83, 1.08)
    ra_wall = _smooth_step(d_ra, 0.86, 1.07) * (1.0 - _smooth_step(d_ra, 1.06, 1.28))

    depth_fade = 0.82 + 0.18 * np.exp(-0.5 * ((r_mm - 75.0) / 55.0) ** 2)
    bg = (0.21 + 0.07 * np.exp(-0.5 * ((th_deg - lv_th0) / 40.0) ** 2)) * depth_fade
    bg += 0.055 * _correlated_field(rng, (H, W), 5.0, 5.5)

    myo_bright = 0.54 + rng.uniform(-0.04, 0.04)
    all_cav = np.clip(lv_cavity + 0.88 * la_cavity + 0.82 * rv_cavity + 0.78 * ra_cavity, 0.0, 1.0)
    img = bg * (1.0 - 0.94 * all_cav) + 0.008 * all_cav
    img = np.maximum(img, myo_bright * lv_shell)
    img = np.maximum(img, (myo_bright * 0.78) * rv_wall)
    img = np.maximum(img, (myo_bright * 0.68) * (la_wall + 0.85 * ra_wall))

    pericard = np.exp(-0.5 * ((d_epi - 1.03) / 0.075) ** 2) * _smooth_step(r_mm, 55.0, 105.0)
    img += 0.09 * pericard

    # Beamformed ultrasound PSF
    img = gaussian_filter(img, sigma=(1.10, 1.55), mode="nearest")

    tissue_mask = np.clip(
        0.72 * (1.0 - 0.90 * all_cav)
        + 0.28 * np.clip(lv_shell + 0.7 * rv_wall + 0.5 * la_wall, 0.0, 1.0),
        0.04,
        1.0,
    )

    geom = {
        "r_mm": r_mm,
        "th_deg": th_deg,
        "lv_th0": lv_th0,
        "lv_r_apex": lv_r_apex,
        "lv_r_base": lv_r_base,
        "lv_half_w": lv_half_w,
        "wall_thk_deg": wall_thk_deg,
        "rv_th0": rv_th0,
        "rv_side": rv_side,
        "r_mid": r_mid,
        "r_rad": r_rad,
    }
    return np.clip(img, 0.0, 0.88), tissue_mask, geom


def _render_leaflets(geom: dict, phase_open: float, amp_scale: float = 0.21) -> np.ndarray:
    r_mm = geom["r_mm"]
    th_deg = geom["th_deg"]
    lv_th0 = geom["lv_th0"]
    lv_r_base = geom["lv_r_base"]
    lv_half_w = geom["lv_half_w"]

    r_hinge = lv_r_base - 1.5
    th_l = lv_th0 - 0.70 * lv_half_w
    th_r = lv_th0 + 0.70 * lv_half_w

    r_tip_l = r_hinge - (3.0 + 14.5 * phase_open)
    th_tip_l = lv_th0 - (0.06 + 0.38 * phase_open) * lv_half_w
    r_tip_r = r_hinge - (2.5 + 13.0 * phase_open)
    th_tip_r = lv_th0 + (0.06 + 0.36 * phase_open) * lv_half_w

    def seg_intensity(r0, t0, r1, t1, width_r=2.5, width_t=2.1):
        dr = r1 - r0
        dt = t1 - t0
        denom = dr * dr + dt * dt + 1e-9
        u = np.clip(((r_mm - r0) * dr + (th_deg - t0) * dt) / denom, 0.0, 1.0)
        pr = r0 + u * dr
        pt = t0 + u * dt
        d2 = ((r_mm - pr) / width_r) ** 2 + ((th_deg - pt) / width_t) ** 2
        return np.exp(-0.5 * d2)

    val = np.maximum(
        seg_intensity(r_hinge, th_l, r_tip_l, th_tip_l),
        seg_intensity(r_hinge, th_r, r_tip_r, th_tip_r),
    )
    rv_th0 = geom["rv_th0"]
    r_tr = lv_r_base + 1.0
    val_tr = seg_intensity(
        r_tr,
        rv_th0 - 4.5,
        r_tr - (2.0 + 9.0 * phase_open),
        rv_th0 - 0.8 - 2.0 * phase_open,
        width_r=2.4,
        width_t=2.0,
    )
    return amp_scale * np.maximum(val, 0.65 * val_tr)


def generate_cine(rng: np.random.Generator, regime_cfg: dict) -> np.ndarray:
    """Generate a single 19-frame (t=0..18) float64 cardiac cine in [0, 1]."""
    base_struct, tissue_mask, geom = _build_base_anatomy(rng, regime_cfg)
    rr, cc = np.meshgrid(
        np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij"
    )

    speckle_amp = regime_cfg.get("speckle_amp", 0.070)
    speckle_sr = regime_cfg.get("speckle_sr", 1.35)
    speckle_sc = regime_cfg.get("speckle_sc", 1.70)
    speckle = _correlated_field(rng, (H, W), speckle_sr, speckle_sc)

    t_arr = np.arange(N_FRAMES + 1, dtype=np.float64)
    freq = regime_cfg.get("freq", 0.82) * rng.uniform(0.92, 1.08)
    phase0 = regime_cfg.get("phase0", 0.0) + rng.uniform(-0.20, 0.20)
    omega = 2.0 * np.pi * freq * (t_arr / N_FRAMES) + phase0

    if regime_cfg.get("arrhythmic", False):
        s = t_arr / N_FRAMES
        raw_c = (
            0.50 * (1.0 - np.cos(2.0 * np.pi * (1.02 * s + 0.12 * np.sin(2.0 * np.pi * s)) + phase0))
            + 0.18 * np.exp(-0.5 * ((s - 0.66) / 0.14) ** 2)
        )
        contr = raw_c - raw_c[0]
    else:
        raw_c = 0.5 * (1.0 - np.cos(omega)) + 0.08 * np.sin(2.0 * omega)
        contr = raw_c - raw_c[0]

    leaflet_open_curve = np.clip(0.80 - 0.68 * (0.5 * (1.0 - np.cos(omega + 0.3))), 0.05, 0.96)
    if regime_cfg.get("brisk_leaflets", False):
        leaflet_open_curve = np.clip(
            0.5 + 0.44 * np.sin(2.0 * np.pi * 1.25 * (t_arr / N_FRAMES) + phase0), 0.04, 0.96
        )

    lv_c = (geom["lv_th0"] + 45.0) * (W / 90.0) - 0.5
    lv_r_mid = geom["r_mid"] * (H / 150.0) - 0.5
    lv_r_base = geom["lv_r_base"] * (H / 150.0) - 0.5
    lv_r_apex = geom["lv_r_apex"] * (H / 150.0) - 0.5

    heart_env = np.exp(-0.5 * (((rr - lv_r_mid) / 30.0) ** 2 + ((cc - lv_c) / 25.0) ** 2))
    dc_norm = (cc - lv_c) / 14.5
    inward_c = (
        -dc_norm
        * np.exp(-0.5 * (dc_norm / 1.50) ** 2)
        * np.exp(-0.5 * ((rr - lv_r_mid) / 27.0) ** 2)
    )
    long_r = -np.clip((rr - lv_r_apex) / (lv_r_base - lv_r_apex + 1e-6), 0.0, 1.35) * np.exp(
        -0.5 * (((rr - (lv_r_base - 8.0)) / 25.0) ** 2 + ((cc - lv_c) / 25.0) ** 2)
    )

    asym_amp = regime_cfg.get("asym_amp", 0.0)
    if asym_amp > 0:
        sign_side = rng.choice([-1.0, 1.0])
        dys_env = np.exp(
            -0.5
            * (
                ((rr - (lv_r_mid - 3.0)) / 14.0) ** 2
                + ((cc - (lv_c + sign_side * 12.0)) / 11.0) ** 2
            )
        )
    else:
        dys_env = np.zeros((H, W), dtype=np.float64)

    rand_ur = _correlated_field(rng, (H, W), 18.0, 18.0) * heart_env
    rand_uc = _correlated_field(rng, (H, W), 18.0, 18.0) * heart_env

    radial_amp = regime_cfg.get("radial_amp", 3.8) * rng.uniform(0.92, 1.08)
    long_amp = regime_cfg.get("long_amp", 2.9) * rng.uniform(0.92, 1.08)
    probe_c_amp = regime_cfg.get("probe_c_amp", 0.65) * rng.choice([-1.0, 1.0])
    probe_r_amp = regime_cfg.get("probe_r_amp", 0.40) * rng.choice([-1.0, 1.0])
    decorr_rate = regime_cfg.get("decorr_rate", 0.008)
    noise_amp = regime_cfg.get("noise_amp", 0.0022)
    gain_drift_amp = regime_cfg.get("gain_drift_amp", 0.025)
    shadow_amp = regime_cfg.get("shadow_amp", 0.0)
    leaflet_amp = regime_cfg.get("leaflet_amp", 0.28)
    rand_u_scale = regime_cfg.get("rand_u_scale", 0.95)

    shadow_c0 = lv_c + rng.uniform(-14.0, 14.0)
    shadow_vel = rng.uniform(-0.50, 0.50)
    gain_sign = rng.choice([-1.0, 1.0])

    frames = np.zeros((N_FRAMES + 1, H, W), dtype=np.float64)
    alpha_dec = np.sqrt(max(0.0, 1.0 - decorr_rate))
    beta_dec = np.sqrt(min(1.0, decorr_rate))
    cur_speckle = speckle.copy()

    for t in range(N_FRAMES + 1):
        if t > 0:
            eps = _correlated_field(rng, (H, W), speckle_sr, speckle_sc)
            cur_speckle = alpha_dec * cur_speckle + beta_dec * eps

        mat_img = base_struct + speckle_amp * tissue_mask * cur_speckle
        s = t / N_FRAMES
        c_t = contr[t]
        probe_c = probe_c_amp * (0.65 * np.sin(np.pi * s) + 0.35 * s)
        probe_r = probe_r_amp * np.sin(1.2 * np.pi * s)

        uc = radial_amp * c_t * inward_c + probe_c + rand_u_scale * c_t * rand_uc - asym_amp * c_t * dys_env
        ur = long_amp * c_t * long_r + probe_r + (0.78 * rand_u_scale) * c_t * rand_ur + 0.36 * asym_amp * c_t * dys_env

        if t == 0:
            warped = mat_img.copy()
        else:
            warped = bilinear_sample_edge(mat_img, rr - ur, cc - uc)

        geom_t = dict(geom)
        geom_t["lv_th0"] = geom["lv_th0"] + probe_c * (90.0 / W)
        geom_t["lv_r_base"] = geom["lv_r_base"] + (probe_r - 0.50 * long_amp * c_t) * (150.0 / H)
        geom_t["rv_th0"] = geom["rv_th0"] + probe_c * (90.0 / W)
        leaf = _render_leaflets(geom_t, leaflet_open_curve[t], amp_scale=leaflet_amp)
        frame = np.maximum(warped, leaf)

        if t > 0:
            gain_map = 1.0 + gain_sign * gain_drift_amp * s * (0.5 + 0.5 * (rr / H))
            if shadow_amp > 0:
                sc = shadow_c0 + shadow_vel * t
                wedge = np.exp(-0.5 * ((cc - sc) / 9.0) ** 2) * _smooth_step(rr, 22.0, 48.0)
                atten = 1.0 - shadow_amp * np.sin(np.pi * s) * wedge
            else:
                atten = 1.0
            frame = frame * gain_map * atten
            if noise_amp > 0:
                frame = frame + noise_amp * _correlated_field(rng, (H, W), 1.0, 1.2)

        frame = np.clip(frame, 0.0, 1.0)
        # Preserve genuine exact-zero pixels inside deepest cavity interior
        frame[frame < 0.036] = 0.0
        frames[t] = frame

    return frames


REGIMES = [
    ("R01_baseline_sinus", dict(lv_th0=2.0, radial_amp=3.8, long_amp=2.9, freq=0.85, decorr_rate=0.008, noise_amp=0.0022, gain_drift_amp=0.025)),
    ("R02_rapid_tachycardia", dict(lv_th0=-1.0, radial_amp=4.2, long_amp=3.1, freq=1.30, decorr_rate=0.009, noise_amp=0.0022, gain_drift_amp=0.025)),
    ("R03_large_excursion", dict(lv_th0=1.0, radial_amp=5.4, long_amp=4.0, freq=0.85, decorr_rate=0.008, noise_amp=0.0022, gain_drift_amp=0.025)),
    ("R04_probe_lateral_drift", dict(lv_th0=0.0, radial_amp=3.8, long_amp=2.8, probe_c_amp=4.5, probe_r_amp=2.0, freq=0.82, decorr_rate=0.008, noise_amp=0.0022)),
    ("R05_regional_dyskinesia", dict(lv_th0=2.0, radial_amp=4.3, long_amp=3.1, asym_amp=4.4, rand_u_scale=1.25, freq=0.88, decorr_rate=0.008, noise_amp=0.0022)),
    ("R06_brisk_leaflets", dict(lv_th0=1.5, radial_amp=3.8, long_amp=2.8, brisk_leaflets=True, leaflet_amp=0.40, freq=0.88, decorr_rate=0.008, noise_amp=0.0022)),
    ("R07_acoustic_shadow", dict(lv_th0=0.5, radial_amp=3.8, long_amp=2.9, shadow_amp=0.26, freq=0.85, decorr_rate=0.008, noise_amp=0.0022)),
    ("R08_gain_tgc_drift", dict(lv_th0=-1.5, radial_amp=3.8, long_amp=2.9, gain_drift_amp=0.16, freq=0.85, decorr_rate=0.008, noise_amp=0.0022)),
    ("R09_speckle_decorrelation", dict(lv_th0=1.0, radial_amp=3.7, long_amp=2.8, decorr_rate=0.020, noise_amp=0.0026, speckle_amp=0.076, freq=0.82)),
    ("R10_eccentric_window", dict(lv_th0=14.0, rv_side=-1.0, radial_amp=4.2, long_amp=3.0, probe_c_amp=2.0, freq=0.88, decorr_rate=0.008, noise_amp=0.0022)),
    ("R11_arrhythmic_biphasic", dict(lv_th0=-2.0, radial_amp=4.4, long_amp=3.2, arrhythmic=True, phase0=0.5, decorr_rate=0.009, noise_amp=0.0022)),
    ("R12_coupled_stress", dict(lv_th0=-9.5, rv_side=1.0, radial_amp=4.3, long_amp=3.1, probe_c_amp=2.8, asym_amp=2.8, shadow_amp=0.18, gain_drift_amp=0.08, brisk_leaflets=True, leaflet_amp=0.36, decorr_rate=0.011, noise_amp=0.0024)),
]


def build_hidden_suite(base_seed: int = 741900):
    """Build deterministic 12-regime x 4-cine hidden evaluation suite."""
    suite = []
    for idx, (name, cfg) in enumerate(REGIMES):
        cines = []
        for cine_idx in range(4):
            rng = np.random.default_rng(np.random.SeedSequence([base_seed, idx, cine_idx]))
            cines.append(generate_cine(rng, cfg))
        suite.append((name, cines))
    return suite


def build_edge_cases():
    """Build deterministic boundary & invariant edge-case cines."""
    edges = {}
    edges["edge_all_zeros"] = np.zeros((N_FRAMES + 1, H, W), dtype=np.float64)
    edges["edge_all_ones"] = np.ones((N_FRAMES + 1, H, W), dtype=np.float64)

    rng_s = np.random.default_rng(np.random.SeedSequence([991001, 0]))
    f0 = generate_cine(rng_s, REGIMES[0][1])[0]
    edges["edge_static_phantom"] = np.repeat(f0[None, :, :], N_FRAMES + 1, axis=0)

    # Exact-zero cavity strip + bright step discontinuity moving slightly
    step_frames = np.zeros((N_FRAMES + 1, H, W), dtype=np.float64)
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    for t in range(N_FRAMES + 1):
        shift = 0.25 * t
        band = np.exp(-0.5 * ((cc - (48.0 + shift)) / 6.0) ** 2) * 0.75
        band[:, :18] = 0.0
        band[75:, :] = 1.0
        step_frames[t] = np.clip(band, 0.0, 1.0)
    edges["edge_zero_and_saturated_bands"] = step_frames

    # Causality prefix-diverging pair: identical on t=0..9, diverging on t=10..18
    rng_c = np.random.default_rng(np.random.SeedSequence([991002, 0]))
    cine_a = generate_cine(rng_c, REGIMES[3][1])
    cine_b = cine_a.copy()
    cine_b[10:] = np.clip(1.0 - cine_a[10:], 0.0, 1.0)
    edges["causality_pair"] = (cine_a, cine_b)

    return edges
