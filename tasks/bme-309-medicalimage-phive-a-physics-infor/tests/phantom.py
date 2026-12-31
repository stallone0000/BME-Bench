"""Independent 12-regime 7T brain MRSI phantom generator for hidden verification."""
import numpy as np
from scipy.ndimage import gaussian_filter

from core import Decoder, L, SCALE

REGIMES = (
    # (name, K, cfg)
    ("nominal_gm_wm_k3", 3, dict(
        sigma_base=5.4, sigma_var=0.14, gain_span=0.15, d_base=24.0, d_gm=6.0,
        f_span=16.0, p_span=0.50, f_bump=5.5, p_bump=0.17,
        outlier_rate=0.015, outlier_burst=0.0, outlier_scale=(7.0, 15.0),
        c_mean_amp=22.0, c_spat_amp=9.5, c_loc_amp=3.5,
        lesion=False, unlabeled_focal=False, offset_span=0.12, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.025, loc_mm=0.025, loc_f=0.17, loc_d=1.10, loc_p=0.019,
    )),
    ("steep_b0_phase_k3", 3, dict(
        sigma_base=5.1, sigma_var=0.14, gain_span=0.16, d_base=24.0, d_gm=6.0,
        f_span=30.0, p_span=1.05, f_bump=10.5, p_bump=0.32,
        outlier_rate=0.015, outlier_burst=0.0, outlier_scale=(7.0, 16.0),
        c_mean_amp=22.0, c_spat_amp=9.5, c_loc_amp=3.5,
        lesion=False, unlabeled_focal=False, offset_span=0.12, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.025, loc_mm=0.025, loc_f=0.18, loc_d=1.10, loc_p=0.020,
    )),
    ("heavy_outliers_k3", 3, dict(
        sigma_base=5.1, sigma_var=0.18, gain_span=0.16, d_base=24.0, d_gm=6.0,
        f_span=18.0, p_span=0.55, f_bump=6.0, p_bump=0.20,
        outlier_rate=0.035, outlier_burst=0.008, outlier_scale=(8.0, 22.0),
        c_mean_amp=23.0, c_spat_amp=9.5, c_loc_amp=3.6,
        lesion=False, unlabeled_focal=False, offset_span=0.13, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.025, loc_mm=0.025, loc_f=0.17, loc_d=1.10, loc_p=0.019,
    )),
    ("labeled_lesion_k6", 6, dict(
        sigma_base=5.1, sigma_var=0.15, gain_span=0.16, d_base=25.0, d_gm=6.0,
        f_span=18.0, p_span=0.55, f_bump=6.0, p_bump=0.20,
        outlier_rate=0.018, outlier_burst=0.003, outlier_scale=(7.0, 16.0),
        c_mean_amp=23.0, c_spat_amp=9.5, c_loc_amp=3.4,
        lesion=True, unlabeled_focal=False, offset_span=0.13, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.025, loc_mm=0.025, loc_f=0.17, loc_d=1.10, loc_p=0.019,
    )),
    ("unlabeled_focal_k6", 6, dict(
        sigma_base=5.0, sigma_var=0.14, gain_span=0.15, d_base=24.0, d_gm=6.0,
        f_span=18.0, p_span=0.55, f_bump=6.0, p_bump=0.19,
        outlier_rate=0.018, outlier_burst=0.003, outlier_scale=(7.0, 16.0),
        c_mean_amp=23.0, c_spat_amp=9.5, c_loc_amp=3.4,
        lesion=False, unlabeled_focal=True, offset_span=0.13, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.024, loc_mm=0.025, loc_f=0.17, loc_d=1.10, loc_p=0.019,
    )),
    ("steep_gain_hetero_k6", 6, dict(
        sigma_base=5.0, sigma_var=0.30, gain_span=0.27, d_base=24.0, d_gm=6.0,
        f_span=18.0, p_span=0.55, f_bump=6.0, p_bump=0.20,
        outlier_rate=0.018, outlier_burst=0.003, outlier_scale=(7.0, 17.0),
        c_mean_amp=23.0, c_spat_amp=9.5, c_loc_amp=3.4,
        lesion=False, unlabeled_focal=False, offset_span=0.13, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.025, loc_mm=0.025, loc_f=0.17, loc_d=1.10, loc_p=0.019,
    )),
    ("broad_decay_shift_k9", 9, dict(
        sigma_base=4.3, sigma_var=0.14, gain_span=0.15, d_base=34.0, d_gm=8.0,
        f_span=18.0, p_span=0.55, f_bump=6.0, p_bump=0.19,
        outlier_rate=0.018, outlier_burst=0.003, outlier_scale=(7.0, 16.0),
        c_mean_amp=20.0, c_spat_amp=7.0, c_loc_amp=2.4,
        lesion=False, unlabeled_focal=False, offset_span=0.13, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.024, loc_mm=0.024, loc_f=0.16, loc_d=1.05, loc_p=0.018,
    )),
    ("mm_baseline_stress_k9", 9, dict(
        sigma_base=5.1, sigma_var=0.15, gain_span=0.15, d_base=25.0, d_gm=6.0,
        f_span=18.0, p_span=0.55, f_bump=6.0, p_bump=0.20,
        outlier_rate=0.020, outlier_burst=0.004, outlier_scale=(7.0, 17.0),
        c_mean_amp=24.0, c_spat_amp=8.5, c_loc_amp=2.6,
        lesion=False, unlabeled_focal=False, offset_span=0.13, tcr_mult=1.0, mm_scale=1.20,
        loc_a=0.025, loc_mm=0.025, loc_f=0.17, loc_d=1.10, loc_p=0.019,
    )),
    ("patch_offset_shift_k9", 9, dict(
        sigma_base=5.0, sigma_var=0.15, gain_span=0.16, d_base=25.0, d_gm=6.5,
        f_span=18.0, p_span=0.55, f_bump=6.0, p_bump=0.20,
        outlier_rate=0.018, outlier_burst=0.003, outlier_scale=(7.0, 16.0),
        c_mean_amp=21.0, c_spat_amp=7.5, c_loc_amp=2.4,
        lesion=True, unlabeled_focal=False, offset_span=0.26, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.025, loc_mm=0.025, loc_f=0.17, loc_d=1.10, loc_p=0.019,
    )),
    ("high_k12_baseline_k12", 12, dict(
        sigma_base=5.0, sigma_var=0.15, gain_span=0.15, d_base=24.0, d_gm=6.0,
        f_span=18.0, p_span=0.55, f_bump=5.5, p_bump=0.18,
        outlier_rate=0.020, outlier_burst=0.004, outlier_scale=(7.0, 18.0),
        c_mean_amp=21.0, c_spat_amp=6.5, c_loc_amp=2.2,
        lesion=False, unlabeled_focal=False, offset_span=0.14, tcr_mult=1.0, mm_scale=1.0,
        loc_a=0.024, loc_mm=0.024, loc_f=0.16, loc_d=1.05, loc_p=0.018,
    )),
    ("compound_pathology_k12", 12, dict(
        sigma_base=4.8, sigma_var=0.15, gain_span=0.16, d_base=24.0, d_gm=6.0,
        f_span=18.0, p_span=0.58, f_bump=5.5, p_bump=0.18,
        outlier_rate=0.020, outlier_burst=0.004, outlier_scale=(7.0, 18.0),
        c_mean_amp=20.0, c_spat_amp=6.5, c_loc_amp=2.2,
        lesion=True, unlabeled_focal=True, offset_span=0.14, tcr_mult=1.0, mm_scale=1.05,
        loc_a=0.023, loc_mm=0.023, loc_f=0.16, loc_d=1.00, loc_p=0.018,
    )),
    ("low_tcr_high_contrast_k12", 12, dict(
        sigma_base=4.8, sigma_var=0.15, gain_span=0.16, d_base=24.0, d_gm=6.0,
        f_span=20.0, p_span=0.62, f_bump=6.0, p_bump=0.20,
        outlier_rate=0.020, outlier_burst=0.004, outlier_scale=(7.0, 17.0),
        c_mean_amp=20.0, c_spat_amp=6.5, c_loc_amp=2.2,
        lesion=False, unlabeled_focal=False, offset_span=0.16, tcr_mult=0.82, mm_scale=0.95,
        loc_a=0.024, loc_mm=0.024, loc_f=0.16, loc_d=1.05, loc_p=0.018,
    )),
)


def _smooth_2d(rng, side, sigma_px):
    raw = rng.standard_normal((side, side))
    if side <= 2:
        return raw / (np.std(raw) + 1e-8)
    sm = gaussian_filter(raw, sigma=sigma_px, mode="nearest")
    std = np.std(sm)
    return (sm - np.mean(sm)) / (std + 1e-8)


def _grid_coords(side):
    r, c = np.meshgrid(np.linspace(-1.0, 1.0, side), np.linspace(-1.0, 1.0, side), indexing="ij")
    return r, c


def _bump_2d(r, c, r0, c0, rad_r, rad_c, angle=0.0):
    dr = r - r0
    dc = c - c0
    ca, sa = np.cos(angle), np.sin(angle)
    u = ca * dr + sa * dc
    v = -sa * dr + ca * dc
    return np.exp(-0.5 * ((u / rad_r) ** 2 + (v / rad_c) ** 2))


def _smooth_knot_basis(k):
    """Build smooth correlation factor across K spline knots."""
    t = np.linspace(0.0, 1.0, k)
    ell = 0.22 if k >= 9 else (0.30 if k == 6 else 0.50)
    dist = np.abs(t[:, None] - t[None, :])
    cov = np.exp(-0.5 * (dist / ell) ** 2) + 1e-4 * np.eye(k)
    return np.linalg.cholesky(cov)


_DECODER_CACHE = {}


def _get_decoder(k):
    if k not in _DECODER_CACHE:
        _DECODER_CACHE[k] = Decoder(k)
    return _DECODER_CACHE[k]


def generate_patch(regime_idx, patch_idx, side=16, seed_offset=20260309):
    """Generate one deterministic synthetic 7T MRSI patch strictly adhering to CONTRACT.md."""
    name, k, cfg = REGIMES[regime_idx]
    seed = seed_offset + regime_idx * 1009 + patch_idx * 137 + side * 17
    rng = np.random.default_rng(seed)
    v = side * side
    r, c = _grid_coords(side)

    # 1. Tissue fractions: GM and focal abnormal (WM = 1 - GM - focal)
    gm_field = _smooth_2d(rng, side, sigma_px=2.6) + 0.5 * (
        rng.uniform(-0.6, 0.6) * r + rng.uniform(-0.6, 0.6) * c
    )
    gm_prob = 1.0 / (1.0 + np.exp(-1.5 * gm_field + rng.uniform(-0.25, 0.25)))
    gm = np.clip(0.05 + 0.87 * gm_prob, 0.02, 0.94)

    focal = np.zeros((side, side), dtype=np.float64)
    lr = lc = 0.0
    if cfg["lesion"] and side >= 4:
        lr = rng.uniform(-0.45, 0.45)
        lc = rng.uniform(-0.45, 0.45)
        rad1 = rng.uniform(0.24, 0.38)
        rad2 = rng.uniform(0.20, 0.34)
        ang = rng.uniform(0.0, np.pi)
        peak = rng.uniform(0.68, 0.88)
        focal = peak * _bump_2d(r, c, lr, lc, rad1, rad2, ang)
        focal = np.where(focal < 0.02, 0.0, focal)
        gm = gm * (1.0 - focal)
    tissue = np.column_stack([gm.ravel(), focal.ravel()]).astype(np.float64)

    # 2. Coil receive sensitivity gain in [0.7, 1.3]
    g_span = cfg["gain_span"]
    g_map = (
        1.0
        + rng.uniform(-0.7, 0.7) * g_span * r
        + rng.uniform(-0.7, 0.7) * g_span * c
        + rng.uniform(-0.35, 0.35) * g_span * (r**2 + c**2 - 0.67)
        + 0.22 * g_span * _smooth_2d(rng, side, sigma_px=4.0)
    )
    gain = np.clip(g_map.ravel(), 0.70, 1.30).astype(np.float64)

    # 3. Metabolite & MM intrinsic concentrations (before gain)
    off = cfg["offset_span"]
    base_mult = rng.uniform(1.0 - off, 1.0 + off, size=7)
    base_mult[0] *= cfg["tcr_mult"]
    if name == "low_tcr_high_contrast_k12":
        base_mult[3] *= rng.uniform(1.15, 1.35)
        base_mult[5] *= rng.uniform(1.10, 1.30)
        base_mult[6] *= rng.uniform(1.15, 1.35)

    gm_contrast = np.array([
        rng.uniform(0.10, 0.24),
        rng.uniform(-0.10, 0.14),
        rng.uniform(0.12, 0.30),
        rng.uniform(-0.22, -0.05),
        rng.uniform(0.05, 0.22),
        rng.uniform(0.08, 0.25),
        rng.uniform(0.06, 0.22),
    ])
    foc_contrast = np.array([
        rng.uniform(-0.25, -0.05),
        rng.uniform(-0.48, -0.25),
        rng.uniform(-0.15, 0.22),
        rng.uniform(0.25, 0.55),
        rng.uniform(0.15, 0.40),
        rng.uniform(-0.15, 0.20),
        rng.uniform(-0.12, 0.25),
    ])

    unlab_bump = np.zeros((side, side), dtype=np.float64)
    unlab_delta = np.zeros(7, dtype=np.float64)
    if cfg["unlabeled_focal"] and side >= 4:
        for _ in range(10):
            ur = rng.uniform(-0.55, 0.55)
            uc = rng.uniform(-0.55, 0.55)
            if not cfg["lesion"] or (ur - lr) ** 2 + (uc - lc) ** 2 > 0.30:
                break
        unlab_bump = _bump_2d(
            r, c, ur, uc, rng.uniform(0.18, 0.28), rng.uniform(0.18, 0.28), rng.uniform(0, np.pi)
        )
        unlab_delta = np.array([
            rng.uniform(-0.16, -0.04),
            rng.uniform(-0.36, -0.20),
            rng.uniform(0.14, 0.30),
            rng.uniform(0.20, 0.38),
            rng.uniform(0.15, 0.32),
            rng.uniform(-0.10, 0.18),
            rng.uniform(0.10, 0.26),
        ])

    A_intr = np.zeros((v, 7), dtype=np.float64)
    for j in range(7):
        smooth_j = 0.068 * _smooth_2d(rng, side, sigma_px=3.6)
        local_j = rng.normal(0.0, cfg["loc_a"], size=(side, side))
        rel = (
            base_mult[j]
            + gm_contrast[j] * (gm - 0.5)
            + foc_contrast[j] * focal
            + unlab_delta[j] * unlab_bump
            + smooth_j
            + local_j
        )
        A_intr[:, j] = SCALE[j] * rel.ravel()

    A_obs = A_intr * gain[:, None]
    A_obs[:, 0] = np.clip(A_obs[:, 0], 0.35, 5.2)
    A_obs[:, 1:] = np.clip(A_obs[:, 1:], 0.04, 5.2)

    mm_base = cfg["mm_scale"] * rng.uniform(0.90, 1.12)
    mm_gm = rng.uniform(0.08, 0.22)
    mm_foc = rng.uniform(0.12, 0.35)
    mm_intr = (
        mm_base
        + mm_gm * (gm - 0.5)
        + mm_foc * focal
        + 0.072 * _smooth_2d(rng, side, sigma_px=3.6)
        + rng.normal(0.0, cfg["loc_mm"], size=(side, side))
    )
    mm_obs = np.clip(mm_intr.ravel() * gain, 0.25, 4.8)

    # 4. Field parameters: shift f (Hz), extra decay d (s^-1), phase p (rad)
    f_span = cfg["f_span"]
    f_map = (
        rng.uniform(-0.25, 0.25) * f_span
        + rng.uniform(-0.7, 0.7) * f_span * r
        + rng.uniform(-0.7, 0.7) * f_span * c
        + rng.uniform(-0.35, 0.35) * f_span * (r**2 - c**2)
        + 0.22 * f_span * _smooth_2d(rng, side, sigma_px=3.5)
    )
    if side >= 4:
        for _ in range(2):
            br, bc = rng.uniform(-0.65, 0.65), rng.uniform(-0.65, 0.65)
            f_map += rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.0) * cfg["f_bump"] * _bump_2d(
                r, c, br, bc, rng.uniform(0.18, 0.32), rng.uniform(0.18, 0.32), rng.uniform(0, np.pi)
            )
    f_map += rng.normal(0.0, cfg["loc_f"], size=(side, side))
    f_obs = np.clip(f_map.ravel(), -44.0, 44.0)

    p_span = cfg["p_span"]
    p_map = (
        rng.uniform(-0.25, 0.25) * p_span
        + rng.uniform(-0.7, 0.7) * p_span * r
        + rng.uniform(-0.7, 0.7) * p_span * c
        + rng.uniform(-0.30, 0.30) * p_span * (r * c)
        + 0.20 * p_span * _smooth_2d(rng, side, sigma_px=3.5)
    )
    if side >= 4:
        br, bc = rng.uniform(-0.65, 0.65), rng.uniform(-0.65, 0.65)
        p_map += rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.0) * cfg["p_bump"] * _bump_2d(
            r, c, br, bc, rng.uniform(0.20, 0.34), rng.uniform(0.20, 0.34), rng.uniform(0, np.pi)
        )
    p_map += rng.normal(0.0, cfg["loc_p"], size=(side, side))
    p_obs = np.clip(p_map.ravel(), -1.35, 1.35)

    d_map = (
        cfg["d_base"]
        + cfg["d_gm"] * (gm - 0.5)
        + rng.uniform(6.0, 14.0) * focal
        + 4.5 * _smooth_2d(rng, side, sigma_px=3.8)
        + rng.normal(0.0, cfg["loc_d"], size=(side, side))
    )
    if side >= 4:
        br, bc = rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
        d_map += rng.uniform(3.0, 9.0) * _bump_2d(
            r, c, br, bc, rng.uniform(0.20, 0.35), rng.uniform(0.20, 0.35), rng.uniform(0, np.pi)
        )
    d_obs = np.clip(d_map.ravel(), 5.0, 92.0)

    # 5. Spline baseline C with shared knot count K, varying between adjacent voxels
    Lk = _smooth_knot_basis(k)
    c_mean = cfg["c_mean_amp"] * (Lk @ rng.standard_normal(k))
    if k >= 6:
        t_k = np.linspace(0.0, 1.0, k)
        freq = 1.5 if k == 6 else (2.5 if k == 9 else 3.5)
        phase0 = rng.uniform(0.0, 2.0 * np.pi)
        c_mean = c_mean + 0.55 * cfg["c_mean_amp"] * np.cos(2.0 * np.pi * freq * t_k + phase0)

    c_spat_raw = np.stack([_smooth_2d(rng, side, sigma_px=3.5).ravel() for _ in range(k)], axis=1)
    c_spat = cfg["c_spat_amp"] * (c_spat_raw @ Lk.T)

    c_loc_raw = rng.standard_normal((v, k))
    c_loc = cfg["c_loc_amp"] * (c_loc_raw @ Lk.T)

    c_knots = np.clip(c_mean[None, :] + c_spat + c_loc, -240.0, 240.0)

    z_true = np.zeros((v, 23), dtype=np.float64)
    z_true[:, :7] = A_obs
    z_true[:, 7] = mm_obs
    z_true[:, 8 : 8 + k] = c_knots
    z_true[:, 20] = f_obs
    z_true[:, 21] = d_obs
    z_true[:, 22] = p_obs

    # 6. Exact clean components via fixed core.Decoder
    dec = _get_decoder(k)
    M_true, B_true, C_true = dec.components(z_true)
    y_clean = M_true + B_true + C_true

    # 7. Heteroscedastic Gaussian noise sigma[V] + sparse gross errors
    sig_field = 1.0 + cfg["sigma_var"] * (
        0.6 * rng.uniform(-1.0, 1.0) * r
        + 0.6 * rng.uniform(-1.0, 1.0) * c
        + 0.45 * _smooth_2d(rng, side, sigma_px=3.5)
    )
    if name == "steep_gain_hetero_k6":
        sig_field = sig_field * (1.0 / np.sqrt(gain.reshape(side, side)))
    sigma = np.clip(cfg["sigma_base"] * sig_field.ravel(), 1.5, 11.0).astype(np.float64)

    y = y_clean + rng.normal(0.0, sigma[:, None], size=(v, L))

    rate = cfg["outlier_rate"]
    lo_s, hi_s = cfg["outlier_scale"]
    if rate > 0.0:
        mask = rng.random((v, L)) < rate
        signs = rng.choice([-1.0, 1.0], size=(v, L))
        mags = rng.uniform(lo_s, hi_s, size=(v, L)) * sigma[:, None]
        y = y + np.where(mask, signs * mags, 0.0)

    burst_rate = cfg["outlier_burst"]
    if burst_rate > 0.0:
        burst_starts = rng.random((v, L - 2)) < burst_rate
        rows, cols = np.nonzero(burst_starts)
        for rv, cb in zip(rows, cols):
            blen = int(rng.integers(2, 4))
            sign = float(rng.choice([-1.0, 1.0]))
            mag = float(rng.uniform(lo_s, hi_s)) * sigma[rv]
            end = min(L, cb + blen)
            y[rv, cb:end] += sign * mag

    return dict(
        regime=name,
        regime_idx=regime_idx,
        patch_idx=patch_idx,
        k_true=k,
        y=y.astype(np.float64),
        tissue=tissue,
        gain=gain,
        sigma=sigma,
        z_true=z_true,
        M_true=M_true.astype(np.float64),
        B_true=B_true.astype(np.float64),
        C_true=C_true.astype(np.float64),
    )
