"""Independent 12-regime T1-SPGR four-phase liver MRI forward simulator."""
import itertools
import numpy as np

# Reference log signal ratios to muscle from CONTRACT.md
LANDMARKS = np.array([
    [0.0, -0.06, -0.06, 0.30, 0.22],  # Precontrast (0)
    [0.0,  1.34,  0.41, 0.44, 0.94],  # Arterial (1)
    [0.0,  0.81,  1.05, 0.64, 0.78],  # Portal venous (2)
    [0.0,  0.49,  0.58, 0.54, 0.55],  # Late (3)
], dtype=np.float64)

TR_SEC = 0.004
REF_ALPHA_DEG = 13.0
REF_R1_MUSCLE = 1.15


def spgr_signal(r1: np.ndarray, alpha_deg: np.ndarray, tr: float = TR_SEC) -> np.ndarray:
    a = np.deg2rad(alpha_deg)
    e = np.exp(-tr * r1)
    return np.sin(a) * (1.0 - e) / (1.0 - np.cos(a) * e)


def _inv_spgr(target_s: float, alpha_deg: float = REF_ALPHA_DEG, tr: float = TR_SEC) -> float:
    a = np.deg2rad(alpha_deg)
    k = target_s / np.sin(a)
    e = (1.0 - k) / (1.0 - k * np.cos(a))
    return float(-np.log(np.clip(e, 1e-6, 1.0 - 1e-9)) / tr)


_S_M0 = float(spgr_signal(np.array(REF_R1_MUSCLE), np.array(REF_ALPHA_DEG), TR_SEC))
R1_TABLE = np.zeros_like(LANDMARKS)
for _p in range(4):
    for _t in range(5):
        R1_TABLE[_p, _t] = _inv_spgr(_S_M0 * float(np.exp(LANDMARKS[_p, _t])))
R1_BASE_0 = R1_TABLE[0].copy()
DR1_0 = R1_TABLE - R1_TABLE[0:1]

# 24 candidate permutations in strict lexicographical order of phase->candidate tuple
PERMS = np.array(list(itertools.permutations(range(4))), dtype=np.int64)
PERM_MATS = np.zeros((24, 4, 4), dtype=np.float64)
for _idx, _perm in enumerate(PERMS):
    for _p in range(4):
        PERM_MATS[_idx, _p, _perm[_p]] = 1.0
PERM_FLAT = PERM_MATS.reshape(24, 16)

# 12 evaluation regimes strictly inside the CONTRACT.md acquisition envelope
REGIMES = [
    # 0: nominal_baseline (S=10)
    dict(
        name="nominal_baseline", S=10, alpha_lo=12.0, alpha_hi=15.0,
        c_str_mu=-0.03, c_str_sd=0.16, delay_max=0.22, pv_mix_max=0.15, base_r1_sd=0.10,
        anat_trend_sd=0.10, gain_sd=0.06, drift_sd=0.07, tilt_sd=0.025,
        tex_sd=0.13, tex_rho_z=0.66, misreg_px=1.0, rician_sd=26.0,
        streak_p=0.08, atten_p=0.08,
        p_copy=0.22, p_stay_copy=0.80, adj_bias=0.50, time_off_sd=0.20,
        tag_sd=(0.60, 0.25, 0.70), p_field_nan=0.22, p_block_nan=0.04, p_station_nan=0.02,
    ),
    # 1: respiratory_streaks (S=11)
    dict(
        name="respiratory_streaks", S=11, alpha_lo=11.5, alpha_hi=15.0,
        c_str_mu=-0.04, c_str_sd=0.16, delay_max=0.22, pv_mix_max=0.15, base_r1_sd=0.10,
        anat_trend_sd=0.10, gain_sd=0.06, drift_sd=0.07, tilt_sd=0.025,
        tex_sd=0.14, tex_rho_z=0.65, misreg_px=1.1, rician_sd=28.0,
        streak_p=0.34, atten_p=0.28,
        p_copy=0.24, p_stay_copy=0.82, adj_bias=0.55, time_off_sd=0.20,
        tag_sd=(0.60, 0.25, 0.70), p_field_nan=0.22, p_block_nan=0.04, p_station_nan=0.02,
    ),
    # 2: delayed_washin (S=10)
    dict(
        name="delayed_washin", S=10, alpha_lo=10.0, alpha_hi=13.0,
        c_str_mu=-0.16, c_str_sd=0.18, delay_max=0.44, pv_mix_max=0.18, base_r1_sd=0.11,
        anat_trend_sd=0.10, gain_sd=0.07, drift_sd=0.08, tilt_sd=0.025,
        tex_sd=0.14, tex_rho_z=0.68, misreg_px=1.1, rician_sd=28.0,
        streak_p=0.10, atten_p=0.10,
        p_copy=0.24, p_stay_copy=0.82, adj_bias=0.55, time_off_sd=0.22,
        tag_sd=(0.60, 0.25, 0.70), p_field_nan=0.22, p_block_nan=0.04, p_station_nan=0.02,
    ),
    # 3: vascular_partial_volume (S=9)
    dict(
        name="vascular_partial_volume", S=9, alpha_lo=11.0, alpha_hi=14.5,
        c_str_mu=-0.10, c_str_sd=0.18, delay_max=0.25, pv_mix_max=0.38, base_r1_sd=0.11,
        anat_trend_sd=0.10, gain_sd=0.07, drift_sd=0.08, tilt_sd=0.025,
        tex_sd=0.14, tex_rho_z=0.68, misreg_px=1.1, rician_sd=28.0,
        streak_p=0.10, atten_p=0.10,
        p_copy=0.24, p_stay_copy=0.82, adj_bias=0.55, time_off_sd=0.20,
        tag_sd=(0.60, 0.25, 0.70), p_field_nan=0.22, p_block_nan=0.04, p_station_nan=0.02,
    ),
    # 4: weak_contrast_cirrhosis_mix (S=10; elevated routing/broken limits)
    dict(
        name="weak_contrast_cirrhosis_mix", S=10, alpha_lo=10.0, alpha_hi=12.8,
        c_str_mu=-0.34, c_str_sd=0.20, delay_max=0.46, pv_mix_max=0.35, base_r1_sd=0.13,
        anat_trend_sd=0.11, gain_sd=0.07, drift_sd=0.08, tilt_sd=0.030,
        tex_sd=0.15, tex_rho_z=0.68, misreg_px=1.2, rician_sd=36.0,
        streak_p=0.12, atten_p=0.12,
        p_copy=0.24, p_stay_copy=0.82, adj_bias=0.58, time_off_sd=0.22,
        tag_sd=(0.60, 0.25, 0.70), p_field_nan=0.22, p_block_nan=0.05, p_station_nan=0.03,
    ),
    # 5: exam_time_offset_drift (S=12)
    dict(
        name="exam_time_offset_drift", S=12, alpha_lo=11.5, alpha_hi=15.0,
        c_str_mu=-0.05, c_str_sd=0.16, delay_max=0.22, pv_mix_max=0.15, base_r1_sd=0.10,
        anat_trend_sd=0.10, gain_sd=0.06, drift_sd=0.07, tilt_sd=0.025,
        tex_sd=0.14, tex_rho_z=0.68, misreg_px=1.1, rician_sd=26.0,
        streak_p=0.10, atten_p=0.10,
        p_copy=0.25, p_stay_copy=0.84, adj_bias=0.60, time_off_sd=0.55,
        tag_sd=(0.62, 0.25, 0.72), p_field_nan=0.24, p_block_nan=0.04, p_station_nan=0.02,
    ),
    # 6: sparse_missing_headers (S=10)
    dict(
        name="sparse_missing_headers", S=10, alpha_lo=11.5, alpha_hi=15.0,
        c_str_mu=-0.05, c_str_sd=0.16, delay_max=0.22, pv_mix_max=0.16, base_r1_sd=0.10,
        anat_trend_sd=0.10, gain_sd=0.07, drift_sd=0.08, tilt_sd=0.025,
        tex_sd=0.14, tex_rho_z=0.68, misreg_px=1.1, rician_sd=28.0,
        streak_p=0.10, atten_p=0.10,
        p_copy=0.24, p_stay_copy=0.84, adj_bias=0.55, time_off_sd=0.20,
        tag_sd=(0.60, 0.25, 0.70), p_field_nan=0.38, p_block_nan=0.12, p_station_nan=0.08,
    ),
    # 7: contiguous_plausible_copies (S=11)
    dict(
        name="contiguous_plausible_copies", S=11, alpha_lo=11.5, alpha_hi=15.0,
        c_str_mu=-0.06, c_str_sd=0.16, delay_max=0.24, pv_mix_max=0.16, base_r1_sd=0.10,
        anat_trend_sd=0.10, gain_sd=0.07, drift_sd=0.08, tilt_sd=0.025,
        tex_sd=0.14, tex_rho_z=0.68, misreg_px=1.1, rician_sd=28.0,
        streak_p=0.10, atten_p=0.10,
        p_copy=0.32, p_stay_copy=0.88, adj_bias=0.85, time_off_sd=0.22,
        tag_sd=(0.62, 0.26, 0.72), p_field_nan=0.26, p_block_nan=0.04, p_station_nan=0.02,
    ),
    # 8: low_snr_rician (S=9)
    dict(
        name="low_snr_rician", S=9, alpha_lo=11.0, alpha_hi=14.5,
        c_str_mu=-0.08, c_str_sd=0.16, delay_max=0.22, pv_mix_max=0.16, base_r1_sd=0.10,
        anat_trend_sd=0.10, gain_sd=0.07, drift_sd=0.08, tilt_sd=0.025,
        tex_sd=0.14, tex_rho_z=0.66, misreg_px=1.1, rician_sd=68.0,
        streak_p=0.10, atten_p=0.10,
        p_copy=0.24, p_stay_copy=0.82, adj_bias=0.55, time_off_sd=0.20,
        tag_sd=(0.60, 0.25, 0.70), p_field_nan=0.22, p_block_nan=0.04, p_station_nan=0.02,
    ),
    # 9: severe_copy_plus_respiratory (S=11; wide combined-stress limits)
    dict(
        name="severe_copy_plus_respiratory", S=11, alpha_lo=10.5, alpha_hi=13.8,
        c_str_mu=-0.20, c_str_sd=0.19, delay_max=0.36, pv_mix_max=0.24, base_r1_sd=0.12,
        anat_trend_sd=0.11, gain_sd=0.07, drift_sd=0.08, tilt_sd=0.030,
        tex_sd=0.15, tex_rho_z=0.68, misreg_px=1.2, rician_sd=36.0,
        streak_p=0.34, atten_p=0.28,
        p_copy=0.33, p_stay_copy=0.86, adj_bias=0.82, time_off_sd=0.26,
        tag_sd=(0.63, 0.26, 0.73), p_field_nan=0.25, p_block_nan=0.06, p_station_nan=0.04,
    ),
    # 10: gain_drift_misreg (S=12)
    dict(
        name="gain_drift_misreg", S=12, alpha_lo=11.5, alpha_hi=15.0,
        c_str_mu=-0.05, c_str_sd=0.15, delay_max=0.22, pv_mix_max=0.15, base_r1_sd=0.10,
        anat_trend_sd=0.12, gain_sd=0.10, drift_sd=0.09, tilt_sd=0.040,
        tex_sd=0.16, tex_rho_z=0.72, misreg_px=1.6, rician_sd=28.0,
        streak_p=0.10, atten_p=0.10,
        p_copy=0.24, p_stay_copy=0.82, adj_bias=0.55, time_off_sd=0.22,
        tag_sd=(0.60, 0.25, 0.70), p_field_nan=0.22, p_block_nan=0.04, p_station_nan=0.02,
    ),
    # 11: compound_low_contrast_drift_copy (S=12; wide combined-stress limits)
    dict(
        name="compound_low_contrast_drift_copy", S=12, alpha_lo=10.2, alpha_hi=13.2,
        c_str_mu=-0.28, c_str_sd=0.20, delay_max=0.42, pv_mix_max=0.26, base_r1_sd=0.12,
        anat_trend_sd=0.11, gain_sd=0.08, drift_sd=0.09, tilt_sd=0.035,
        tex_sd=0.16, tex_rho_z=0.70, misreg_px=1.4, rician_sd=44.0,
        streak_p=0.20, atten_p=0.18,
        p_copy=0.31, p_stay_copy=0.86, adj_bias=0.80, time_off_sd=0.36,
        tag_sd=(0.63, 0.26, 0.73), p_field_nan=0.24, p_block_nan=0.06, p_station_nan=0.04,
    ),
]


def _sample_3d_texture(rng: np.random.Generator, B: int, S: int, tex_sd: float, rho_z: float, misreg_px: float) -> np.ndarray:
    Z, R, C = S + 4, 9, 9
    raw = rng.normal(0.0, 1.0, size=(B, 5, Z, R, C))
    sm = 0.70 * raw + 0.15 * np.roll(raw, 1, axis=-2) + 0.15 * np.roll(raw, -1, axis=-2)
    sm = 0.70 * sm + 0.15 * np.roll(sm, 1, axis=-1) + 0.15 * np.roll(sm, -1, axis=-1)
    vol = np.empty_like(sm)
    vol[:, :, 0] = sm[:, :, 0]
    scale = np.sqrt(max(1e-6, 1.0 - rho_z ** 2))
    for z in range(1, Z):
        vol[:, :, z] = rho_z * vol[:, :, z - 1] + scale * sm[:, :, z]
    vol = vol * (tex_sd / max(1e-6, float(np.std(vol))))
    vol_t = np.transpose(vol, (0, 2, 3, 4, 1))  # (B, Z, R, C, 5)

    out = np.empty((B, S, 4, 5, 5, 5), dtype=np.float64)
    dz = rng.uniform(-0.45, 0.45, size=(B, 4)) * min(1.5, misreg_px)
    dr = rng.uniform(-1.0, 1.0, size=(B, 4)) * misreg_px
    dc = rng.uniform(-1.0, 1.0, size=(B, 4)) * misreg_px

    b_idx = np.arange(B)[:, None]
    b_sr = np.arange(B)[:, None, None]
    s_sr = np.arange(S)[None, :, None]
    b_src = np.arange(B)[:, None, None, None]
    s_src = np.arange(S)[None, :, None, None]
    r_src = np.arange(5)[None, None, :, None]

    z_base = np.arange(S, dtype=np.float64)[None, :] + 2.0
    r_base = np.arange(5, dtype=np.float64)[None, :] + 2.0
    c_base = np.arange(5, dtype=np.float64)[None, :] + 2.0

    for p in range(4):
        zp = np.clip(z_base + dz[:, p:p + 1], 0.0, Z - 1.001)
        rp = np.clip(r_base + dr[:, p:p + 1], 0.0, R - 1.001)
        cp = np.clip(c_base + dc[:, p:p + 1], 0.0, C - 1.001)
        z0 = np.floor(zp).astype(np.int64)
        wz = (zp - z0)[:, :, None, None, None]
        r0 = np.floor(rp).astype(np.int64)
        wr = (rp - r0)[:, None, :, None, None]
        c0 = np.floor(cp).astype(np.int64)
        wc = (cp - c0)[:, None, None, :, None]

        fz = (1.0 - wz) * vol_t[b_idx, z0] + wz * vol_t[b_idx, z0 + 1]
        fr = (1.0 - wr) * fz[b_sr, s_sr, r0[:, None, :]] + wr * fz[b_sr, s_sr, r0[:, None, :] + 1]
        fc = (
            (1.0 - wc) * fr[b_src, s_src, r_src, c0[:, None, None, :]]
            + wc * fr[b_src, s_src, r_src, c0[:, None, None, :] + 1]
        )
        out[:, :, p] = np.transpose(fc, (0, 1, 4, 2, 3))

    # Breath-hold coherent phase-specific fine residual
    res_z = rng.normal(0.0, 1.0, size=(B, S, 4, 5, 5, 5))
    ar = np.empty_like(res_z)
    ar[:, 0] = res_z[:, 0]
    for s in range(1, S):
        ar[:, s] = rho_z * ar[:, s - 1] + scale * res_z[:, s]
    out += 0.35 * tex_sd * ar
    return out


def generate_block(regime_id: int, B: int, seed: int):
    """Generate one deterministic scoring block (pixels, tags, G, copied)."""
    cfg = REGIMES[regime_id]
    rng = np.random.default_rng(seed)
    S = cfg["S"]

    # 1. Patient-level T1-SPGR physics
    alpha = rng.uniform(cfg["alpha_lo"], cfg["alpha_hi"], size=(B, 1, 1))
    base_m = rng.normal(6.0, 0.28, size=(B, 1, 1, 1))
    r1_base = R1_BASE_0[None, None, :] * np.exp(rng.normal(0.0, cfg["base_r1_sd"], size=(B, 1, 5)))
    c_str = np.exp(rng.normal(cfg["c_str_mu"], cfg["c_str_sd"], size=(B, 1, 1)))
    delay = rng.uniform(0.0, cfg["delay_max"], size=(B, 1, 1))

    dr1 = np.broadcast_to(DR1_0[None, :, :], (B, 4, 5)).copy()
    dr1[:, 1, :] = (1.0 - 0.65 * delay[:, 0, :]) * DR1_0[1] + (0.35 * delay[:, 0, :]) * DR1_0[2]
    dr1[:, 2, :] = (1.0 - 0.35 * delay[:, 0, :]) * DR1_0[2] + (0.35 * delay[:, 0, :]) * DR1_0[3]
    dr1[:, 3, :] = (1.0 - 0.20 * delay[:, 0, :]) * DR1_0[3] + (0.20 * delay[:, 0, :]) * DR1_0[2]
    dr1 = dr1 * c_str
    r1 = np.clip(r1_base + dr1, 0.25, 45.0)

    sig_spgr = spgr_signal(r1, alpha, TR_SEC)  # (B, 4, 5)
    pv_aorta = rng.uniform(0.0, cfg["pv_mix_max"], size=(B, 1))
    pv_vein = rng.uniform(0.0, cfg["pv_mix_max"], size=(B, 1))
    sig_spgr[:, :, 1] = (1.0 - pv_aorta) * sig_spgr[:, :, 1] + pv_aorta * sig_spgr[:, :, 3]
    sig_spgr[:, :, 2] = (1.0 - pv_vein) * sig_spgr[:, :, 2] + pv_vein * sig_spgr[:, :, 3]
    log_ratio = np.log(sig_spgr / np.clip(sig_spgr[:, :, :1], 1e-8, None))  # (B, 4, 5)

    # 2. Common anatomic z-trends shared across acquisitions
    z_norm = np.linspace(-1.0, 1.0, S)[None, :, None, None]
    anat_lin = rng.normal(0.0, cfg["anat_trend_sd"], size=(B, 1, 1, 5))
    anat_quad = rng.normal(0.0, 0.5 * cfg["anat_trend_sd"], size=(B, 1, 1, 5))
    anat_z = anat_lin * z_norm + anat_quad * (z_norm ** 2 - 0.33)

    # 3. Acquisition-specific gain, smooth z-drift, and smooth 2D spatial drift
    phase_gain = rng.normal(0.0, cfg["gain_sd"], size=(B, 1, 4, 1))
    drift = np.empty((B, S, 4, 5), dtype=np.float64)
    rho_d = 0.90
    drift[:, 0] = rng.normal(0.0, cfg["drift_sd"], size=(B, 4, 5))
    sc_d = np.sqrt(1.0 - rho_d ** 2)
    for s in range(1, S):
        drift[:, s] = rho_d * drift[:, s - 1] + sc_d * rng.normal(0.0, cfg["drift_sd"], size=(B, 4, 5))

    coords = np.linspace(-1.0, 1.0, 5)
    rr_grid = coords[None, None, None, None, :, None]
    cc_grid = coords[None, None, None, None, None, :]
    tilt_r = rng.normal(0.0, cfg["tilt_sd"], size=(B, 1, 4, 1, 1, 1))
    tilt_c = rng.normal(0.0, cfg["tilt_sd"], size=(B, 1, 4, 1, 1, 1))
    spatial_drift = tilt_r * rr_grid + tilt_c * cc_grid

    # 4. 3D fine spatial texture with breath-hold persistence & residual misregistration
    tex = _sample_3d_texture(rng, B, S, cfg["tex_sd"], cfg["tex_rho_z"], cfg["misreg_px"])

    log_mag = (
        base_m[:, :, :, :, None, None]
        + log_ratio[:, None, :, :, None, None]
        + anat_z[:, :, :, :, None, None]
        + phase_gain[:, :, :, :, None, None]
        + drift[:, :, :, :, None, None]
        + spatial_drift
        + tex
    )
    mag = np.exp(log_mag)

    # 5. Respiratory artifacts: localized attenuation & row streaks
    if cfg["atten_p"] > 0.0:
        has_atten = rng.random((B, S, 4)) < cfg["atten_p"]
        if np.any(has_atten):
            ii, jj, kk = np.nonzero(has_atten)
            rr = np.arange(5)[:, None]
            cc = np.arange(5)[None, :]
            for b_i, s_i, p_i in zip(ii, jj, kk):
                r0 = rng.uniform(0.0, 4.0)
                c0 = rng.uniform(0.0, 4.0)
                depth = rng.uniform(0.55, 1.35)
                blob = np.exp(-0.5 * (((rr - r0) ** 2 + (cc - c0) ** 2) / 1.4))
                t_mask = rng.random(5) < 0.70
                if not np.any(t_mask):
                    t_mask[rng.integers(0, 5)] = True
                mag[b_i, s_i, p_i, t_mask] *= np.exp(-depth * blob)[None, :, :]

    if cfg["streak_p"] > 0.0:
        has_streak = rng.random((B, S, 4)) < cfg["streak_p"]
        if np.any(has_streak):
            ii, jj, kk = np.nonzero(has_streak)
            for b_i, s_i, p_i in zip(ii, jj, kk):
                n_rows = 1 if rng.random() < 0.65 else 2
                rows = rng.choice(5, size=n_rows, replace=False)
                t_mask = rng.random(5) < 0.70
                if not np.any(t_mask):
                    t_mask[rng.integers(0, 5)] = True
                mult = rng.uniform(1.8, 3.2) if rng.random() < 0.55 else rng.uniform(0.25, 0.50)
                for r in rows:
                    mag[b_i, s_i, p_i, t_mask, r, :] *= mult

    # 6. Complex (Rician) noise preceding magnitude formation
    n_re = rng.normal(0.0, cfg["rician_sd"], size=mag.shape)
    n_im = rng.normal(0.0, cfg["rician_sd"], size=mag.shape)
    pix_true = np.clip(np.rint(np.sqrt((mag + n_re) ** 2 + n_im ** 2)), 0.0, 65535.0).astype(np.float32)

    # 7. Contiguous Markov header-copy provenance + exam-wide time offset + missingness
    p_copy = cfg["p_copy"]
    p_sc = cfg["p_stay_copy"]
    p_a2c = float(np.clip(p_copy * (1.0 - p_sc) / max(1e-6, 1.0 - p_copy), 0.01, 0.50))
    copy_probs = np.zeros((4, 4), dtype=np.float64)
    for p in range(4):
        others = [q for q in range(4) if q != p]
        adj = [q for q in others if abs(q - p) == 1]
        non_adj = [q for q in others if abs(q - p) != 1]
        for q in adj:
            copy_probs[p, q] = cfg["adj_bias"] / len(adj)
        if non_adj:
            for q in non_adj:
                copy_probs[p, q] = (1.0 - cfg["adj_bias"]) / len(non_adj)
        else:
            for q in adj:
                copy_probs[p, q] = 1.0 / len(adj)

    src = np.empty((B, S, 4), dtype=np.int64)
    for p in range(4):
        is_c = rng.random(B) < p_copy
        cur = np.full(B, p, dtype=np.int64)
        n_c = int(is_c.sum())
        if n_c > 0:
            cur[is_c] = rng.choice(4, size=n_c, p=copy_probs[p])
        src[:, 0, p] = cur
        for s in range(1, S):
            was_c = cur != p
            stay_c = was_c & (rng.random(B) < p_sc)
            enter_c = (~was_c) & (rng.random(B) < p_a2c)
            nxt = np.full(B, p, dtype=np.int64)
            nxt[stay_c] = cur[stay_c]
            n_ent = int(enter_c.sum())
            if n_ent > 0:
                nxt[enter_c] = rng.choice(4, size=n_ent, p=copy_probs[p])
            cur = nxt
            src[:, s, p] = cur

    copied_true = src != np.arange(4)[None, None, :]
    time_off = rng.normal(0.0, cfg["time_off_sd"], size=(B, 1, 1))
    s0, s1, s2 = cfg["tag_sd"]
    tags_true = np.empty((B, S, 4, 3), dtype=np.float32)
    tags_true[:, :, :, 0] = (src + time_off + rng.normal(0.0, s0, size=(B, S, 4))).astype(np.float32)
    tags_true[:, :, :, 1] = np.rint(src + rng.normal(0.0, s1, size=(B, S, 4))).astype(np.float32)
    tags_true[:, :, :, 2] = (src + rng.normal(0.0, s2, size=(B, S, 4))).astype(np.float32)

    field_nan = rng.random((B, S, 4, 3)) < cfg["p_field_nan"]
    block_nan = rng.random((B, S, 4, 1)) < cfg["p_block_nan"]
    stat_nan = rng.random((B, S, 1, 1)) < cfg["p_station_nan"]
    tags_true[field_nan | block_nan | stat_nan] = np.nan
    # Guarantee at least one all-NaN header block per scoring block
    tags_true[0, 0, 0, :] = np.nan

    # 8. Fresh random candidate permutation at every station
    perm_idx = rng.integers(0, 24, size=(B, S))
    G = PERMS[perm_idx]  # G[b, s, p] = candidate index
    pixels = np.empty_like(pix_true)
    tags = np.empty_like(tags_true)
    copied = np.empty((B, S, 4), dtype=bool)
    b_ix = np.arange(B)[:, None, None]
    s_ix = np.arange(S)[None, :, None]
    p_ix = np.arange(4)[None, None, :]
    pixels[b_ix, s_ix, G] = pix_true[b_ix, s_ix, p_ix]
    tags[b_ix, s_ix, G] = tags_true[b_ix, s_ix, p_ix]
    copied[b_ix, s_ix, G] = copied_true[b_ix, s_ix, p_ix]
    return pixels, tags, G, copied
