"""Independent deterministic generator for 12 adversarial hidden regimes + edge cases."""
import numpy as np
import reference_instrument as ref

MASTER_SEED = 20261230182

# Contact fault distribution specified by CONTRACT.md
FAULT_MEAN = np.array([0.0, 0.0, -0.20, -0.20], dtype=np.float64)
FAULT_STD = np.array([5.0, 10.0, 0.29, 0.32], dtype=np.float64)

# Baseline variation basis & stds specified by CONTRACT.md
_N_SAMPLES = np.arange(600, dtype=np.float64)
_U_BASE = 2.0 * _N_SAMPLES / 599.0 - 1.0
BASELINE_BASIS = np.stack(
    [np.ones(600), _U_BASE, np.cos(np.pi * _U_BASE), np.sin(np.pi * _U_BASE)],
    axis=-1,
)  # (600, 4)
BASELINE_STD = np.array([0.13, 0.07, 0.055, 0.055], dtype=np.float64)

# Broad tracking outlier std specified by CONTRACT.md
TRACK_OUTLIER_STD = 3.8


def _make_spd_cov(elec_sds, res_sd, corr_ee, corr_er):
    """Construct a well-conditioned 5x5 covariance matrix coupling electrical and reserve fields."""
    C = np.eye(5, dtype=np.float64)
    # Electrical cross-correlations
    C[0, 1] = C[1, 0] = corr_ee
    C[2, 3] = C[3, 2] = corr_ee * 1.15
    C[0, 2] = C[2, 0] = -0.15 * corr_ee
    C[1, 3] = C[3, 1] = 0.25 * corr_ee
    # Electrical-reserve coupling
    C[0, 4] = C[4, 0] = -0.55 * corr_er
    C[1, 4] = C[4, 1] = -0.45 * corr_er
    C[2, 4] = C[4, 2] = 0.72 * corr_er
    C[3, 4] = C[4, 3] = 0.78 * corr_er
    s = np.array([elec_sds[0], elec_sds[1], elec_sds[2], elec_sds[3], res_sd], dtype=np.float64)
    C = C * np.outer(s, s)
    # Symmetrize & verify SPD
    C = 0.5 * (C + C.T)
    eig = np.linalg.eigvalsh(C)
    if eig.min() < 0.08:
        C += (0.08 - eig.min() + 1e-3) * np.eye(5)
    return C


def _sample_ar1_noise(rng, shape_prefix, n_samples, sigma, ar):
    """Exact stationary Gaussian AR(1) noise with cov(i,j) = sigma^2 * ar^|i-j|."""
    e = np.empty(shape_prefix + (n_samples,), dtype=np.float64)
    e[..., 0] = rng.normal(0.0, sigma, size=shape_prefix)
    innov_sd = sigma * np.sqrt(max(1.0 - ar * ar, 1e-12))
    z = rng.normal(0.0, innov_sd, size=shape_prefix + (n_samples - 1,))
    for i in range(1, n_samples):
        e[..., i] = ar * e[..., i - 1] + z[..., i - 1]
    return e


def _sample_tracks_geometry(rng, B, mode="balanced"):
    """Generate (vertex, frame, beam) for 8 tissue tracks of 8 samples per beat."""
    vertex = np.empty((B, 64), dtype=np.int64)
    frame = np.empty((B, 64), dtype=np.int64)
    beam = np.empty((B, 64, 3), dtype=np.float64)

    for b in range(B):
        # Spread the 8 tracks across azimuth sectors so the wall is covered each beat
        base_az = rng.permutation(8) * 3 + rng.integers(0, 3, size=8)
        for k in range(8):
            sl = slice(8 * k, 8 * k + 8)
            r0 = int(rng.integers(1, 8))
            a0 = int(base_az[k] % 24)
            if mode == "oblique_sparse":
                # Mix early-onset, mid-systole, and late-relaxation frames
                f_early = rng.choice(np.arange(4, 14), size=2, replace=False)
                f_mid = rng.choice(np.arange(14, 29), size=4, replace=False)
                f_late = rng.choice(np.arange(29, 44), size=2, replace=False)
                fr = np.sort(np.concatenate([f_early, f_mid, f_late]))
                # Tissue track on a single landmark or tiny 2-vertex neighborhood
                if k < 6:
                    vs = np.full(8, r0 * 24 + a0, dtype=np.int64)
                else:
                    vs = np.array(
                        [r0 * 24 + ((a0 + (j // 4)) % 24) for j in range(8)],
                        dtype=np.int64,
                    )
                bd = rng.normal(size=(8, 3))
                bd[:, 2] *= 1.25
                bd /= np.linalg.norm(bd, axis=-1, keepdims=True)
            else:
                # 8 active frames spanning systole & diastole
                fr = np.sort(rng.choice(np.arange(5, 42), size=8, replace=False))
                if k < 5:
                    # Single-landmark tissue track across 8 frames
                    vs = np.full(8, r0 * 24 + a0, dtype=np.int64)
                else:
                    # Short local tissue patch track (2 adjacent vertices)
                    r1 = min(r0 + 1, 7) if r0 < 7 else r0 - 1
                    vs = np.array(
                        [(r0 if j < 4 else r1) * 24 + ((a0 + (j % 2)) % 24) for j in range(8)],
                        dtype=np.int64,
                    )
                # General 3D ultrasound/MRI beam directions with mild inward bias
                az = ref.AZ[vs]
                radial = np.stack([-np.cos(az), -np.sin(az), -0.25 * np.ones(8)], axis=-1)
                bd = 0.45 * radial + rng.normal(0.0, 0.85, size=(8, 3))
                bd /= np.linalg.norm(bd, axis=-1, keepdims=True)

            vertex[b, sl] = vs
            frame[b, sl] = fr
            beam[b, sl] = bd

    return vertex, frame, beam


def _generate_study(rng, enc, cfg, study_idx, B=48):
    """Synthesize one complete study strictly obeying CONTRACT.md."""
    mv = rng.uniform(cfg["mv_lo"], cfg["mv_hi"], size=12).astype(np.float64)
    tp = np.array(float(rng.uniform(cfg["tp_lo"], cfg["tp_hi"])), dtype=np.float64)
    sigma = np.array(float(rng.uniform(cfg["sigma_lo"], cfg["sigma_hi"])), dtype=np.float64)
    ar = np.array(float(rng.uniform(cfg["ar_lo"], cfg["ar_hi"])), dtype=np.float64)
    noise = np.array(float(rng.uniform(cfg["noise_lo"], cfg["noise_hi"])), dtype=np.float64)
    bias = np.array(float(rng.uniform(cfg["bias_lo"], cfg["bias_hi"])), dtype=np.float64)

    radii_choices = cfg.get("radii_list")
    if radii_choices is not None:
        radii = np.array(radii_choices[study_idx % len(radii_choices)], dtype=np.float64)
    else:
        radii = np.array([
            rng.uniform(26.5, 29.5),
            rng.uniform(24.8, 27.8),
            rng.uniform(74.0, 82.0),
        ], dtype=np.float64)

    cov = _make_spd_cov(
        elec_sds=cfg.get("elec_sds", (0.95, 0.95, 0.95, 0.95)),
        res_sd=cfg.get("res_sd", 0.95),
        corr_ee=cfg.get("corr_ee", 0.28),
        corr_er=cfg.get("corr_er", 0.48),
    )
    L_cov = np.linalg.cholesky(cov)

    # Rhythm transition correlations rho (B-1,)
    rho = rng.uniform(cfg["rho_lo"], cfg["rho_hi"], size=B - 1).astype(np.float64)
    n_breaks = min(cfg.get("n_breaks", 2), max(B - 4, 0))
    if n_breaks > 0 and B > 4:
        br_idx = rng.choice(np.arange(2, B - 2), size=n_breaks, replace=False)
        rho[br_idx] = rng.uniform(cfg.get("break_lo", 0.02), cfg.get("break_hi", 0.25), size=n_breaks)

    # Rejection-sample physically valid ground-truth latent trajectory x (B, 5, 5)
    for _attempt in range(64):
        x_true = np.empty((B, 5, 5), dtype=np.float64)
        x_true[0] = L_cov @ rng.normal(size=(5, 5))
        for b in range(B - 1):
            r = float(rho[b])
            x_true[b + 1] = r * x_true[b] + np.sqrt(max(1.0 - r * r, 0.0)) * (L_cov @ rng.normal(size=(5, 5)))

        if np.max(np.abs(x_true)) > 4.8:
            continue
        vertex, frame, beam = _sample_tracks_geometry(rng, B, mode=cfg.get("track_mode", "balanced"))
        study_base = {
            "mv": mv,
            "tp": tp,
            "sigma": sigma,
            "ar": ar,
            "rho": rho,
            "cov": cov,
            "radii": radii,
            "vertex": vertex,
            "frame": frame,
            "beam": beam,
            "noise": noise,
            "bias": bias,
        }
        clean, lag, phase, xyz = ref.render(enc, x_true, study_base)
        ok_phys, pstats = ref.check_physical_limits(x_true, xyz)
        if ok_phys and pstats["max_disp_mm"] <= 21.0 and pstats["max_step_mm"] <= 3.1:
            break
    else:
        raise RuntimeError("Failed to sample physically valid ground truth study")

    # --- Voltage monitor synthesis ---
    f_clean = ref.fields(x_true)  # (B, 12, 5)
    f_contact = f_clean[:, :, :4].copy()

    # 1. Contact faults (independent per beat & lead, perturbs all 4 electrical quantities)
    p_fault = float(rng.uniform(cfg["fault_lo"], cfg["fault_hi"]))
    fault_mask = rng.random((B, 12)) < p_fault
    if np.any(fault_mask):
        n_f = int(np.sum(fault_mask))
        pert = FAULT_MEAN + rng.normal(size=(n_f, 4)) * FAULT_STD
        f_contact[fault_mask] += pert

    trace = ref.voltage(f_contact, study_base).astype(np.float64)

    # 2. Additive baseline variation (independent per beat & lead)
    b_coef = rng.normal(size=(B, 12, 4)) * BASELINE_STD
    trace += np.einsum("bck,tk->bct", b_coef, BASELINE_BASIS)

    # 3. Stationary AR(1) electronics noise (no wraparound)
    trace += _sample_ar1_noise(rng, (B, 12), 600, float(sigma), float(ar))

    # 4. Short contiguous broadband noise bursts (potentially crossing 0 mod 600)
    p_burst = cfg.get("p_burst", 0.05)
    force_wrap = cfg.get("force_wrap_artifacts", False)
    for b in range(B):
        for c in range(12):
            if rng.random() < p_burst:
                length = int(rng.integers(14, 38))
                if force_wrap and rng.random() < 0.65:
                    start = int(rng.integers(600 - length + 2, 600))
                else:
                    start = int(rng.integers(0, 600))
                idx = (start + np.arange(length)) % 600
                burst_sd = float(rng.uniform(cfg.get("burst_lo", 0.28), cfg.get("burst_hi", 0.52)))
                trace[b, c, idx] += rng.normal(0.0, burst_sd, size=length)

    # 5. Short contiguous missing intervals (NaN, potentially crossing 0 mod 600)
    p_miss_int = cfg.get("p_miss_int", 0.04)
    for b in range(B):
        for c in range(12):
            if rng.random() < p_miss_int:
                length = int(rng.integers(16, 44))
                if force_wrap and rng.random() < 0.65:
                    start = int(rng.integers(600 - length + 2, 600))
                else:
                    start = int(rng.integers(0, 600))
                idx = (start + np.arange(length)) % 600
                trace[b, c, idx] = np.nan

    # 6. Whole lead-beat dropouts
    p_drop_lb = cfg.get("p_drop_lb", 0.025)
    if p_drop_lb > 0:
        drop_lb = rng.random((B, 12)) < p_drop_lb
        trace[drop_lb] = np.nan

    # 7. Entire channel outages
    n_miss_ch = cfg.get("n_miss_ch", 0)
    force_ref_ii = cfg.get("force_ref_ii_outage", False) and (study_idx % 2 == 0)
    missing_channels = []
    if force_ref_ii:
        missing_channels.append(1)  # Channel II
    rem = n_miss_ch - len(missing_channels)
    if rem > 0:
        pool = [c for c in range(12) if c not in missing_channels]
        missing_channels.extend(rng.choice(pool, size=rem, replace=False).tolist())
    for ch in missing_channels:
        trace[:, ch, :] = np.nan

    # --- Mechanical monitor synthesis ---
    ideal_tags = ref.tracks(x_true, phase, study_base)  # (B, 64)
    track_offsets = rng.normal(0.0, float(bias), size=(B, 8))
    tags = ideal_tags + np.repeat(track_offsets, 8, axis=1)
    tags += rng.normal(0.0, float(noise), size=(B, 64))

    p_out = float(rng.uniform(cfg["out_lo"], cfg["out_hi"]))
    out_mask = rng.random((B, 64)) < p_out
    if np.any(out_mask):
        tags[out_mask] += rng.normal(0.0, TRACK_OUTLIER_STD, size=int(np.sum(out_mask)))

    cal = {
        "mv": mv.copy(),
        "tp": tp.copy(),
        "sigma": sigma.copy(),
        "ar": ar.copy(),
    }
    study = dict(study_base)
    study["tags"] = tags.astype(np.float64)

    true_bundle = {
        "x": x_true,
        "clean": clean,
        "lag": lag,
        "xyz": xyz,
    }
    return trace, cal, study, true_bundle


REGIME_SPECS = [
    (
        "r01_nominal_coupled",
        dict(
            mv_lo=0.82, mv_hi=1.22, tp_lo=164.0, tp_hi=190.0,
            sigma_lo=0.038, sigma_hi=0.045, ar_lo=0.25, ar_hi=0.38,
            fault_lo=0.18, fault_hi=0.22, p_burst=0.04, p_miss_int=0.03, p_drop_lb=0.02,
            n_miss_ch=0, rho_lo=0.82, rho_hi=0.88, n_breaks=2,
            noise_lo=0.42, noise_hi=0.48, bias_lo=0.24, bias_hi=0.30,
            out_lo=0.04, out_hi=0.06, corr_ee=0.28, corr_er=0.48,
        ),
    ),
    (
        "r02_high_contact_faults",
        dict(
            mv_lo=0.80, mv_hi=1.24, tp_lo=162.0, tp_hi=192.0,
            sigma_lo=0.038, sigma_hi=0.044, ar_lo=0.26, ar_hi=0.38,
            fault_lo=0.28, fault_hi=0.33, p_burst=0.05, p_miss_int=0.03, p_drop_lb=0.02,
            n_miss_ch=0, rho_lo=0.83, rho_hi=0.89, n_breaks=2,
            noise_lo=0.42, noise_hi=0.48, bias_lo=0.24, bias_hi=0.32,
            out_lo=0.05, out_hi=0.07, corr_ee=0.30, corr_er=0.50,
        ),
    ),
    (
        "r03_colored_ar_noise",
        dict(
            mv_lo=0.82, mv_hi=1.24, tp_lo=164.0, tp_hi=190.0,
            sigma_lo=0.044, sigma_hi=0.050, ar_lo=0.54, ar_hi=0.62,
            fault_lo=0.16, fault_hi=0.20, p_burst=0.04, p_miss_int=0.02, p_drop_lb=0.02,
            n_miss_ch=0, rho_lo=0.83, rho_hi=0.89, n_breaks=2,
            noise_lo=0.42, noise_hi=0.48, bias_lo=0.24, bias_hi=0.30,
            out_lo=0.04, out_hi=0.06, corr_ee=0.28, corr_er=0.48,
        ),
    ),
    (
        "r04_wrap_qrs_bursts_nans",
        dict(
            mv_lo=0.80, mv_hi=1.25, tp_lo=162.0, tp_hi=192.0,
            sigma_lo=0.038, sigma_hi=0.044, ar_lo=0.28, ar_hi=0.40,
            fault_lo=0.18, fault_hi=0.22, p_burst=0.15, p_miss_int=0.13,
            force_wrap_artifacts=True, burst_lo=0.35, burst_hi=0.58, p_drop_lb=0.03,
            n_miss_ch=0, rho_lo=0.82, rho_hi=0.88, n_breaks=2,
            noise_lo=0.42, noise_hi=0.48, bias_lo=0.24, bias_hi=0.30,
            out_lo=0.05, out_hi=0.07, corr_ee=0.28, corr_er=0.48,
        ),
    ),
    (
        "r05_channel_outages_ref_ii",
        dict(
            mv_lo=0.82, mv_hi=1.24, tp_lo=164.0, tp_hi=190.0,
            sigma_lo=0.036, sigma_hi=0.042, ar_lo=0.26, ar_hi=0.38,
            fault_lo=0.16, fault_hi=0.20, p_burst=0.04, p_miss_int=0.03, p_drop_lb=0.04,
            n_miss_ch=2, force_ref_ii_outage=True, rho_lo=0.84, rho_hi=0.90, n_breaks=2,
            noise_lo=0.40, noise_hi=0.46, bias_lo=0.22, bias_hi=0.28,
            out_lo=0.04, out_hi=0.06, corr_ee=0.30, corr_er=0.52,
        ),
    ),
    (
        "r06_abrupt_rhythm_breaks",
        dict(
            mv_lo=0.82, mv_hi=1.24, tp_lo=164.0, tp_hi=190.0,
            sigma_lo=0.038, sigma_hi=0.044, ar_lo=0.26, ar_hi=0.38,
            fault_lo=0.18, fault_hi=0.22, p_burst=0.04, p_miss_int=0.03, p_drop_lb=0.02,
            n_miss_ch=0, rho_lo=0.85, rho_hi=0.90, n_breaks=8, break_lo=0.00, break_hi=0.22,
            noise_lo=0.38, noise_hi=0.45, bias_lo=0.22, bias_hi=0.28,
            out_lo=0.04, out_hi=0.06, corr_ee=0.28, corr_er=0.48,
        ),
    ),
    (
        "r07_strong_track_bias_outliers",
        dict(
            mv_lo=0.80, mv_hi=1.24, tp_lo=164.0, tp_hi=190.0,
            sigma_lo=0.038, sigma_hi=0.044, ar_lo=0.28, ar_hi=0.40,
            fault_lo=0.18, fault_hi=0.22, p_burst=0.04, p_miss_int=0.03, p_drop_lb=0.02,
            n_miss_ch=0, rho_lo=0.83, rho_hi=0.89, n_breaks=2,
            noise_lo=0.42, noise_hi=0.48, bias_lo=0.42, bias_hi=0.52,
            out_lo=0.10, out_hi=0.13, corr_ee=0.28, corr_er=0.52,
        ),
    ),
    (
        "r08_strong_cross_modal_cov",
        dict(
            mv_lo=0.80, mv_hi=1.25, tp_lo=162.0, tp_hi=192.0,
            sigma_lo=0.038, sigma_hi=0.044, ar_lo=0.26, ar_hi=0.38,
            fault_lo=0.18, fault_hi=0.22, p_burst=0.04, p_miss_int=0.03, p_drop_lb=0.02,
            n_miss_ch=0, rho_lo=0.83, rho_hi=0.89, n_breaks=2,
            noise_lo=0.48, noise_hi=0.56, bias_lo=0.26, bias_hi=0.34,
            out_lo=0.05, out_hi=0.07, corr_ee=0.38, corr_er=0.72,
        ),
    ),
    (
        "r09_anisotropic_geo_tp_shift",
        dict(
            mv_lo=0.68, mv_hi=1.42, tp_lo=148.0, tp_hi=206.0,
            radii_list=[
                [31.0, 24.0, 84.0],
                [25.0, 30.0, 72.0],
                [30.0, 27.0, 82.0],
                [26.0, 25.0, 74.0],
            ],
            sigma_lo=0.038, sigma_hi=0.044, ar_lo=0.28, ar_hi=0.40,
            fault_lo=0.18, fault_hi=0.22, p_burst=0.04, p_miss_int=0.03, p_drop_lb=0.02,
            n_miss_ch=0, rho_lo=0.82, rho_hi=0.88, n_breaks=2,
            noise_lo=0.42, noise_hi=0.48, bias_lo=0.24, bias_hi=0.32,
            out_lo=0.05, out_hi=0.07, corr_ee=0.28, corr_er=0.48,
        ),
    ),
    (
        "r10_oblique_sparse_tracks",
        dict(
            mv_lo=0.80, mv_hi=1.24, tp_lo=162.0, tp_hi=192.0,
            sigma_lo=0.038, sigma_hi=0.044, ar_lo=0.28, ar_hi=0.40,
            fault_lo=0.18, fault_hi=0.22, p_burst=0.04, p_miss_int=0.03, p_drop_lb=0.02,
            n_miss_ch=0, rho_lo=0.83, rho_hi=0.89, n_breaks=2,
            noise_lo=0.40, noise_hi=0.46, bias_lo=0.26, bias_hi=0.34,
            out_lo=0.06, out_hi=0.08, corr_ee=0.28, corr_er=0.50,
            track_mode="oblique_sparse",
        ),
    ),
    (
        "r11_electrical_compound",
        dict(
            mv_lo=0.78, mv_hi=1.28, tp_lo=158.0, tp_hi=196.0,
            sigma_lo=0.038, sigma_hi=0.044, ar_lo=0.42, ar_hi=0.48,
            fault_lo=0.20, fault_hi=0.24, p_burst=0.08, p_miss_int=0.07,
            force_wrap_artifacts=True, p_drop_lb=0.04,
            n_miss_ch=1, rho_lo=0.84, rho_hi=0.90, n_breaks=3,
            noise_lo=0.42, noise_hi=0.48, bias_lo=0.24, bias_hi=0.30,
            out_lo=0.05, out_hi=0.07, corr_ee=0.30, corr_er=0.52,
        ),
    ),
    (
        "r12_multimodal_compound",
        dict(
            mv_lo=0.78, mv_hi=1.28, tp_lo=158.0, tp_hi=196.0,
            sigma_lo=0.040, sigma_hi=0.046, ar_lo=0.40, ar_hi=0.48,
            fault_lo=0.20, fault_hi=0.24, p_burst=0.07, p_miss_int=0.06,
            force_wrap_artifacts=True, p_drop_lb=0.03,
            n_miss_ch=0, rho_lo=0.83, rho_hi=0.89, n_breaks=5, break_lo=0.05, break_hi=0.25,
            noise_lo=0.42, noise_hi=0.48, bias_lo=0.32, bias_hi=0.40,
            out_lo=0.08, out_hi=0.11, corr_ee=0.32, corr_er=0.56,
        ),
    ),
]


def build_all_regimes(enc):
    """Return list of (regime_name, list_of_4_studies)."""
    regimes = []
    for r_idx, (name, cfg) in enumerate(REGIME_SPECS):
        studies = []
        for s_idx in range(4):
            rng = np.random.default_rng(MASTER_SEED + r_idx * 100 + s_idx)
            studies.append(_generate_study(rng, enc, cfg, s_idx, B=48))
        regimes.append((name, studies))
    return regimes


def build_edge_studies(enc):
    """Build boundary/edge-case studies (B=2 and extreme outages)."""
    # 1. B=2 smoke-sized realistic study (detects hardcoded B=48)
    rng1 = np.random.default_rng(MASTER_SEED + 9001)
    cfg1 = dict(REGIME_SPECS[0][1])
    cfg1["n_breaks"] = 0
    s_b2 = _generate_study(rng1, enc, cfg1, 0, B=2)

    # 2. B=6 study with channel II completely NaN, one beat missing 6 leads, and QRS wrap NaN
    rng2 = np.random.default_rng(MASTER_SEED + 9002)
    cfg2 = dict(REGIME_SPECS[4][1])
    cfg2["n_breaks"] = 1
    trace2, cal2, study2, tb2 = _generate_study(rng2, enc, cfg2, 0, B=6)
    trace2[:, 1, :] = np.nan  # channel II completely absent
    trace2[2, [0, 2, 3, 5, 8, 10], :] = np.nan  # 6 leads absent on beat 2
    wrap_idx = np.concatenate([np.arange(585, 600), np.arange(0, 20)])
    trace2[4, :, wrap_idx] = np.nan  # all leads missing across QRS wrap on beat 4
    s_edge = (trace2, cal2, study2, tb2)

    return [("edge_b2_smoke", s_b2), ("edge_extreme_outage", s_edge)]
