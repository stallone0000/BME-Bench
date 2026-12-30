"""Hidden benchmark regimes and starter integrity constants."""
import numpy as np

STARTER_FILE_SHA256 = {
    "lib/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "lib/lorentz/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "lib/lorentz/LMLR.py": "f10ccf444a1ecec52a927223074fb862247ed1f20102d9a6db9090f8cd81004b",
    "nets/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "smoke.py": "0fac4da90f51e77da249cf184a73d6d1b2bfcee0219048a903c0562c7108090f",
    "CONTRACT.md": "b298714a1bd313ac95e47e22bf57077ccbcece1295e8e9af17f7f262303a4209",
    "LICENSE": "bd6f59af7b111233f32e2859a06a8e1ad1754fae1e895b50a23ea455b1ce2c22",
}

CANONICAL_STRIPPED_AST_SHA256 = {
    "lib/lorentz/manifold.py": (
        {("CustomLorentz", "mid_point")},
        "3bcd29e777964223cec4c87afdabe07ff9f4cdaeaf6e49de72ab02eb46623eb8",
    ),
    "nets/HMultimodalNet.py": (
        {("CurvatureAwareCrossAttention", "similarity"), ("HMultimodalNet", "recover")},
        "b87e1373871a5910f62437a38073208909742fa974618843b8774e703e0b7e36",
    ),
}

CEILINGS = {
    "wave":    (0.205,  0.260),
    "gap":     (0.0336, 0.0452),
    "change":  (0.0185, 0.0240),
    "routing": (0.0485, 0.0662),
    "latent":  (0.0353, 0.0446),
    "readout": (0.0309, 0.0384),
}


def _unit_rms(v):
    return v / np.sqrt(np.mean(v ** 2))


def _make_psg_waves(rng, blend_alpha):
    """Generate physiologically plausible 100 Hz 1-second EEG, EOG, chin EMG motifs (3, 3, 100)."""
    t = np.arange(100, dtype=np.float64) / 100.0
    f_jit = rng.uniform(0.92, 1.08, size=10)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=10)

    waves = np.zeros((3, 3, 100), dtype=np.float64)

    # Lead 0 (EEG): delta/slow-wave, transitional theta+spindle, alpha/beta
    e0 = _unit_rms(
        1.1 * np.sin(2.0 * np.pi * 1.5 * f_jit[0] * t + ph[0])
        + 0.6 * np.sin(2.0 * np.pi * 3.2 * f_jit[1] * t + ph[1])
    )
    e2 = _unit_rms(
        0.9 * np.sin(2.0 * np.pi * 9.5 * f_jit[2] * t + ph[2])
        + 0.6 * np.sin(2.0 * np.pi * 16.0 * f_jit[3] * t + ph[3])
    )
    env_sp = np.exp(-0.5 * ((t - rng.uniform(0.38, 0.62)) / 0.16) ** 2)
    e1_uniq = _unit_rms(env_sp * np.sin(2.0 * np.pi * 13.0 * f_jit[4] * t + ph[4]))
    e1 = _unit_rms(blend_alpha * 0.5 * (e0 + e2) + (1.0 - blend_alpha) * e1_uniq)
    waves[0] = np.stack([e0, e1, e2]) * rng.uniform(0.92, 1.08, size=(3, 1))

    # Lead 1 (EOG): slow drift, rolling eye movement, rapid conjugate saccade
    o0 = _unit_rms(
        np.sin(2.0 * np.pi * 0.6 * f_jit[5] * t + ph[5])
        + 0.35 * np.cos(2.0 * np.pi * 1.5 * t + ph[6])
    )
    c1 = rng.uniform(0.25, 0.42)
    c2 = c1 + rng.uniform(0.20, 0.32)
    o2 = _unit_rms(
        np.exp(-0.5 * ((t - c1) / 0.065) ** 2)
        - 0.9 * np.exp(-0.5 * ((t - c2) / 0.075) ** 2)
    )
    o1_uniq = _unit_rms(np.sin(2.0 * np.pi * 2.2 * f_jit[6] * t + ph[7]))
    o1 = _unit_rms(blend_alpha * 0.5 * (o0 + o2) + (1.0 - blend_alpha) * o1_uniq)
    waves[1] = np.stack([o0, o1, o2]) * rng.uniform(0.92, 1.08, size=(3, 1))

    # Lead 2 (chin EMG): low tonic, mixed submental tone, phasic twitch burst
    m0 = _unit_rms(
        np.sin(2.0 * np.pi * 14.0 * f_jit[7] * t + ph[8])
        + 0.6 * np.sin(2.0 * np.pi * 21.0 * t + ph[9])
    )
    env_tw = np.exp(-0.5 * ((t - rng.uniform(0.32, 0.68)) / 0.14) ** 2)
    m2 = _unit_rms(
        env_tw * (
            np.sin(2.0 * np.pi * 28.0 * f_jit[8] * t + 0.3)
            + 0.8 * np.sin(2.0 * np.pi * 37.0 * f_jit[9] * t + 1.1)
        )
    )
    m1_uniq = _unit_rms(
        np.sin(2.0 * np.pi * 24.0 * t + 0.7)
        + 0.7 * np.cos(2.0 * np.pi * 32.0 * t + 1.9)
    )
    m1 = _unit_rms(blend_alpha * 0.5 * (m0 + m2) + (1.0 - blend_alpha) * m1_uniq)
    waves[2] = np.stack([m0, m1, m2]) * rng.uniform(0.92, 1.08, size=(3, 1))

    for m in range(3):
        waves[m] /= np.sqrt(np.mean(waves[m] ** 2))
    return waves


def _make_structured_cov(rng, base_std, rho_t, cross_corr, hum_amp=0.0):
    """Build SPD 300x300 noise covariance with temporal AR(1), cross-lead correlation, and hum."""
    idx = np.arange(100)
    diff = np.abs(idx[:, None] - idx[None, :])
    cov = np.zeros((300, 300), dtype=np.float64)
    stds = base_std * rng.uniform(0.85, 1.15, size=3)
    C_ch = np.eye(3)
    for i in range(3):
        for j in range(i + 1, 3):
            v = cross_corr * rng.uniform(0.6, 1.0) * rng.choice([-1.0, 1.0])
            C_ch[i, j] = C_ch[j, i] = v
    eigvals = np.linalg.eigvalsh(C_ch)
    if eigvals.min() < 0.15:
        C_ch = C_ch + (0.2 - eigvals.min()) * np.eye(3)
        d = np.sqrt(np.diag(C_ch))
        C_ch = C_ch / np.outer(d, d)

    R_t = rho_t ** diff
    if hum_amp > 0.0:
        t = idx / 100.0
        f_hum = rng.choice([25.0, 40.0])
        cv = np.cos(2.0 * np.pi * f_hum * t)
        sv = np.sin(2.0 * np.pi * f_hum * t)
        R_hum = hum_amp * (np.outer(cv, cv) + np.outer(sv, sv))
    else:
        R_hum = 0.0

    for i in range(3):
        for j in range(3):
            block = stds[i] * stds[j] * C_ch[i, j] * R_t
            if i == j:
                block = block + (stds[i] ** 2) * R_hum + (0.04 * stds[i] ** 2) * np.eye(100)
            cov[100 * i:100 * (i + 1), 100 * j:100 * (j + 1)] = block
    return 0.5 * (cov + cov.T)


def _make_source_transitions(rng, stay_prob, coupling_strength=0.7):
    """Build microstate-conditioned pre-roll init (5,27) and transition source (5,27,27)."""
    prefs = [
        ([0.65, 0.25, 0.10], [0.70, 0.20, 0.10], [0.40, 0.50, 0.10]),
        ([0.25, 0.60, 0.15], [0.65, 0.25, 0.10], [0.25, 0.60, 0.15]),
        ([0.20, 0.45, 0.35], [0.20, 0.60, 0.20], [0.20, 0.55, 0.25]),
        ([0.15, 0.25, 0.60], [0.15, 0.20, 0.65], [0.75, 0.18, 0.07]),
        ([0.10, 0.25, 0.65], [0.15, 0.25, 0.60], [0.08, 0.27, 0.65]),
    ]
    source = np.zeros((5, 27, 27), dtype=np.float64)
    init = np.zeros((5, 27), dtype=np.float64)
    for s in range(5):
        p_lead = [np.array(x, dtype=np.float64) for x in prefs[s]]
        for m in range(3):
            p_lead[m] = p_lead[m] * rng.uniform(0.85, 1.15, size=3)
            p_lead[m] /= p_lead[m].sum()
        for c in range(27):
            i, j, k = c // 9, (c // 3) % 3, c % 3
            init[s, c] = p_lead[0][i] * p_lead[1][j] * p_lead[2][k]
        synergy = rng.uniform(1.0 - 0.3 * coupling_strength, 1.0 + 0.3 * coupling_strength, size=27)
        init[s] = init[s] * synergy
        init[s] /= init[s].sum()

        for cp in range(27):
            ip, jp, kp = cp // 9, (cp // 3) % 3, cp % 3
            t0 = stay_prob * np.eye(3)[ip] + (1.0 - stay_prob) * p_lead[0]
            t1 = stay_prob * np.eye(3)[jp] + (1.0 - stay_prob) * p_lead[1]
            t2 = stay_prob * np.eye(3)[kp] + (1.0 - stay_prob) * p_lead[2]
            for cc in range(27):
                ic, jc, kc = cc // 9, (cc // 3) % 3, cc % 3
                n_chg = int(ic != ip) + int(jc != jp) + int(kc != kp)
                mult = 1.0 + coupling_strength * (0.25 if n_chg in (0, 2) else -0.1)
                source[s, cp, cc] = max(1e-6, t0[ic] * t1[jc] * t2[kc] * mult)
            source[s, cp] /= source[s, cp].sum()
    return init, source


def get_12_regime_specs():
    """Return specifications for 12 distinct hidden regimes grouped into 6 clinical/physical families."""
    renew_std = [
        [0.00, 0.55, 0.20, 0.15, 0.10],
        [0.35, 0.00, 0.25, 0.25, 0.15],
        [0.15, 0.45, 0.00, 0.20, 0.20],
        [0.10, 0.30, 0.25, 0.00, 0.35],
        [0.10, 0.25, 0.45, 0.20, 0.00],
    ]
    renew_frag = [
        [0.00, 0.30, 0.25, 0.20, 0.25],
        [0.25, 0.00, 0.30, 0.20, 0.25],
        [0.20, 0.25, 0.00, 0.25, 0.30],
        [0.15, 0.25, 0.25, 0.00, 0.35],
        [0.20, 0.25, 0.30, 0.25, 0.00],
    ]
    dwell_std = [
        [0.08, 0.22, 0.35, 0.35],
        [0.12, 0.28, 0.35, 0.25],
        [0.25, 0.35, 0.25, 0.15],
        [0.12, 0.23, 0.35, 0.30],
        [0.20, 0.35, 0.28, 0.17],
    ]
    dwell_short = [
        [0.42, 0.35, 0.18, 0.05],
        [0.38, 0.35, 0.17, 0.10],
        [0.46, 0.32, 0.15, 0.07],
        [0.34, 0.38, 0.18, 0.10],
        [0.45, 0.33, 0.15, 0.07],
    ]
    dwell_long = [
        [0.04, 0.08, 0.33, 0.55],
        [0.04, 0.12, 0.34, 0.50],
        [0.08, 0.18, 0.34, 0.40],
        [0.04, 0.12, 0.30, 0.54],
        [0.08, 0.18, 0.34, 0.40],
    ]
    ret_mild = [
        [0.01, 0.01, 0.01, 0.04, 0.01, 0.04, 0.04, 0.84],
        [0.02, 0.02, 0.02, 0.06, 0.02, 0.06, 0.06, 0.74],
        [0.03, 0.03, 0.03, 0.09, 0.03, 0.09, 0.09, 0.61],
        [0.05, 0.05, 0.05, 0.11, 0.05, 0.11, 0.11, 0.47],
    ]
    ret_heavy = [
        [0.02, 0.02, 0.02, 0.08, 0.02, 0.08, 0.08, 0.68],
        [0.03, 0.04, 0.04, 0.11, 0.04, 0.11, 0.11, 0.52],
        [0.06, 0.07, 0.07, 0.13, 0.07, 0.13, 0.12, 0.35],
        [0.10, 0.09, 0.09, 0.13, 0.09, 0.13, 0.12, 0.25],
    ]
    ret_blackout = [
        [0.05, 0.02, 0.02, 0.05, 0.02, 0.05, 0.05, 0.74],
        [0.10, 0.03, 0.03, 0.07, 0.03, 0.07, 0.07, 0.60],
        [0.18, 0.04, 0.04, 0.08, 0.04, 0.08, 0.08, 0.46],
        [0.28, 0.05, 0.05, 0.08, 0.05, 0.08, 0.08, 0.33],
    ]

    return [
        # Family 3: Nocturnal Architecture & Microstate Fragmentation
        dict(idx=0, name="R01_nocturnal_architecture",
             family="F3_nocturnal_architecture_and_fragmentation", seed=31001, B=128, T=32,
             curvature=[0.8, 1.1, 1.5], delay=[[18, 25, 14], [34, 42, 28], [52, 31, 47], [65, 58, 39]],
             mix_offdiag=0.14, mix_diag=(0.88, 1.12), noise_std=4.70, hw_noise_mult=[0.85, 1.0, 1.18, 1.38],
             rho_t=0.45, cross_corr=0.22, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.73, hw_stay=0.70, gain_range=(0.80, 1.25), blend_alpha=0.50),
        dict(idx=1, name="R02_microstate_fragmentation",
             family="F3_nocturnal_architecture_and_fragmentation", seed=31002, B=128, T=32,
             curvature=[0.7, 1.3, 1.8], delay=[[22, 35, 19], [48, 24, 53], [61, 44, 29], [33, 72, 64]],
             mix_offdiag=0.16, mix_diag=(0.85, 1.15), noise_std=3.90, hw_noise_mult=[0.90, 1.0, 1.15, 1.30],
             rho_t=0.40, cross_corr=0.25, retain=ret_mild, renew=renew_frag, dwell=dwell_short,
             stay_prob=0.66, hw_stay=0.62, gain_range=(0.75, 1.30), blend_alpha=0.50),

        # Family 4: Severe Lead Dropout & Complete Telemetry Blackout
        dict(idx=2, name="R03_asymmetric_lead_dropout",
             family="F4_dropout_and_telemetry_blackout", seed=31003, B=144, T=32,
             curvature=[0.9, 1.4, 1.2], delay=[[27, 41, 33], [55, 19, 62], [38, 67, 25], [71, 49, 58]],
             mix_offdiag=0.18, mix_diag=(0.85, 1.15), noise_std=4.05, hw_noise_mult=[0.85, 1.0, 1.20, 1.35],
             rho_t=0.38, cross_corr=0.22, retain=ret_heavy, renew=renew_std, dwell=dwell_std,
             stay_prob=0.74, hw_stay=0.68, gain_range=(0.80, 1.25), blend_alpha=0.50),
        dict(idx=3, name="R04_telemetry_blackout",
             family="F4_dropout_and_telemetry_blackout", seed=31004, B=144, T=36,
             curvature=[1.1, 0.7, 2.0], delay=[[15, 30, 45], [40, 55, 20], [60, 25, 70], [35, 65, 50]],
             mix_offdiag=0.15, mix_diag=(0.88, 1.12), noise_std=4.15, hw_noise_mult=[0.85, 1.0, 1.22, 1.40],
             rho_t=0.42, cross_corr=0.20, retain=ret_blackout, renew=renew_std, dwell=dwell_long,
             stay_prob=0.76, hw_stay=0.74, gain_range=(0.80, 1.25), blend_alpha=0.50),

        # Family 5: Sensor Cross-Talk & Impedance/Polarity Shift
        dict(idx=4, name="R05_ocular_myogenic_crosstalk",
             family="F5_crosstalk_and_impedance_shift", seed=31005, B=128, T=32,
             curvature=[0.6, 1.5, 2.2], delay=[[24, 38, 16], [51, 29, 44], [63, 47, 32], [39, 69, 54]],
             mix_offdiag=0.26, mix_diag=(0.82, 1.18), heavy_xtalk=True,
             noise_std=4.55, hw_noise_mult=[0.88, 1.0, 1.15, 1.30],
             rho_t=0.45, cross_corr=0.35, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.73, hw_stay=0.68, gain_range=(0.75, 1.30), blend_alpha=0.50),
        dict(idx=5, name="R06_impedance_polarity_shift",
             family="F5_crosstalk_and_impedance_shift", seed=31006, B=128, T=36,
             curvature=[1.3, 0.8, 1.7], delay=[[19, 46, 28], [43, 21, 59], [68, 37, 24], [31, 64, 73]],
             mix_offdiag=0.22, mix_diag=(0.75, 1.25), invert_h3=True,
             noise_std=4.45, hw_noise_mult=[0.85, 1.0, 1.20, 1.38],
             rho_t=0.38, cross_corr=0.30, retain=ret_mild, renew=renew_frag, dwell=dwell_std,
             stay_prob=0.71, hw_stay=0.65, gain_range=(0.65, 1.45), blend_alpha=0.50),

        # Family 6: Extreme Asynchronous Delays & Multi-Rate Skew
        dict(idx=6, name="R07_extreme_boundary_delays",
             family="F6_extreme_delay_and_multirate_skew", seed=31007, B=128, T=32,
             curvature=[0.85, 1.25, 1.9], delay=[[1, 99, 50], [98, 2, 12], [7, 88, 99], [95, 11, 3]],
             mix_offdiag=0.16, mix_diag=(0.88, 1.12), noise_std=4.15, hw_noise_mult=[0.90, 1.0, 1.15, 1.30],
             rho_t=0.40, cross_corr=0.22, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.71, hw_stay=0.66, gain_range=(0.80, 1.25), blend_alpha=0.50),
        dict(idx=7, name="R08_staggered_multirate_skew",
             family="F6_extreme_delay_and_multirate_skew", seed=31008, B=144, T=36,
             curvature=[1.0, 1.6, 0.75], delay=[[14, 78, 42], [82, 19, 65], [28, 86, 15], [74, 33, 89]],
             mix_offdiag=0.18, mix_diag=(0.85, 1.15), noise_std=4.05, hw_noise_mult=[0.88, 1.0, 1.18, 1.32],
             rho_t=0.48, cross_corr=0.25, retain=ret_mild, renew=renew_std, dwell=dwell_short,
             stay_prob=0.68, hw_stay=0.60, gain_range=(0.75, 1.35), blend_alpha=0.50),

        # Family 7: Correlated Colored/Hum Covariance & Dynamic Gain Drift
        dict(idx=8, name="R09_colored_hum_crosscorr",
             family="F7_colored_covariance_and_gain_drift", seed=31009, B=128, T=32,
             curvature=[0.75, 1.15, 2.4], delay=[[30, 45, 22], [58, 32, 48], [26, 64, 39], [70, 29, 55]],
             mix_offdiag=0.15, mix_diag=(0.88, 1.12), noise_std=4.75, hw_noise_mult=[0.85, 1.0, 1.15, 1.32],
             rho_t=0.82, cross_corr=0.55, hum_amp=0.60, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.73, hw_stay=0.68, gain_range=(0.80, 1.25), blend_alpha=0.50),
        dict(idx=9, name="R10_low_snr_gain_drift",
             family="F7_colored_covariance_and_gain_drift", seed=31010, B=144, T=36,
             curvature=[1.2, 0.9, 1.6], delay=[[21, 36, 49], [44, 27, 61], [66, 52, 18], [38, 75, 43]],
             mix_offdiag=0.15, mix_diag=(0.85, 1.15), noise_std=4.65, hw_noise_mult=[0.85, 1.0, 1.18, 1.35],
             rho_t=0.50, cross_corr=0.28, retain=ret_mild, renew=renew_std, dwell=dwell_long,
             stay_prob=0.74, hw_stay=0.70, gain_range=(0.55, 1.65), blend_alpha=0.50),

        # Family 8: Hyperbolic Curvature Heterogeneity & Full-Envelope Stress
        dict(idx=10, name="R11_anisotropic_curvature",
             family="F8_curvature_heterogeneity_and_full_envelope", seed=31011, B=160, T=40,
             curvature=[0.28, 1.35, 4.20], delay=[[16, 48, 31], [53, 22, 67], [37, 73, 19], [69, 41, 56]],
             mix_offdiag=0.17, mix_diag=(0.85, 1.15), noise_std=4.45, hw_noise_mult=[0.88, 1.0, 1.16, 1.32],
             rho_t=0.45, cross_corr=0.25, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.73, hw_stay=0.68, gain_range=(0.75, 1.30), blend_alpha=0.50),
        dict(idx=11, name="R12_high_curvature_full_envelope",
             family="F8_curvature_heterogeneity_and_full_envelope", seed=31012, B=192, T=48,
             curvature=[2.1, 3.6, 5.2], delay=[[23, 57, 17], [62, 28, 49], [41, 76, 33], [79, 39, 64]],
             mix_offdiag=0.19, mix_diag=(0.82, 1.18), noise_std=3.60, hw_noise_mult=[0.88, 1.0, 1.18, 1.34],
             rho_t=0.52, cross_corr=0.30, retain=ret_heavy, renew=renew_frag, dwell=dwell_std,
             stay_prob=0.73, hw_stay=0.66, gain_range=(0.70, 1.35), blend_alpha=0.50),
    ]


def sample_regime(cfg):
    """Deterministically sample one regime case dict and latent ground-truth C (B, T+1)."""
    rng = np.random.default_rng(cfg["seed"])
    B = int(cfg["B"])
    T = int(cfg["T"])
    waves = _make_psg_waves(rng, blend_alpha=cfg["blend_alpha"])
    curvature = np.array(cfg["curvature"], dtype=np.float64)
    delay = np.array(cfg["delay"], dtype=np.int64)

    mix = np.zeros((4, 3, 3), dtype=np.float64)
    for h in range(4):
        M = np.eye(3) + rng.normal(0.0, cfg["mix_offdiag"], size=(3, 3))
        np.fill_diagonal(M, rng.uniform(cfg["mix_diag"][0], cfg["mix_diag"][1], size=3))
        if cfg.get("invert_h3") and h == 3:
            M[0] *= -1.0
            M[1, 0] += 0.45
        if cfg.get("heavy_xtalk") and h >= 2:
            M[0, 1] += 0.55
            M[0, 2] -= 0.40
            M[1, 2] += 0.35
        mix[h] = M

    cov = np.empty((4, 300, 300), dtype=np.float64)
    for h in range(4):
        std_h = cfg["noise_std"] * cfg["hw_noise_mult"][h]
        cov[h] = _make_structured_cov(rng, std_h, cfg["rho_t"], cfg["cross_corr"], cfg.get("hum_amp", 0.0))

    retain = np.array(cfg["retain"], dtype=np.float64)
    retain = retain / retain.sum(axis=1, keepdims=True)
    p0 = rng.dirichlet(np.full(5, 3.0))
    renew = np.array(cfg["renew"], dtype=np.float64)
    renew = renew / renew.sum(axis=1, keepdims=True)
    dwell = np.array(cfg["dwell"], dtype=np.float64)
    dwell = dwell / dwell.sum(axis=1, keepdims=True)

    init, source = _make_source_transitions(rng, cfg["stay_prob"], cfg.get("coupling", 0.7))

    h0 = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    contact = np.zeros((5, 4, 4), dtype=np.float64)
    for s in range(5):
        base = np.full((4, 4), (1.0 - cfg["hw_stay"]) / 3.0)
        np.fill_diagonal(base, cfg["hw_stay"])
        bias = np.array([0.7, 0.9, 1.3, 1.5]) if s >= 3 else np.array([1.4, 1.1, 0.8, 0.6])
        base = base * bias[None, :]
        base /= base.sum(axis=1, keepdims=True)
        contact[s] = base

    gain = rng.uniform(cfg["gain_range"][0], cfg["gain_range"][1], size=(B, T, 3))

    C = np.empty((B, T + 1), dtype=np.int64)
    mask = np.empty((B, T), dtype=np.int64)
    y = np.zeros((B, T, 3, 100), dtype=np.float64)
    chol = [np.linalg.cholesky(cov[h]) for h in range(4)]

    for b in range(B):
        s = int(rng.choice(5, p=p0))
        rem = int(rng.choice(4, p=dwell[s])) + 1
        c_prev = int(rng.choice(27, p=init[s]))
        h_prev = int(rng.choice(4, p=h0))
        C[b, 0] = c_prev
        for t in range(T):
            h = int(rng.choice(4, p=contact[s, h_prev]))
            c_curr = int(rng.choice(27, p=source[s, c_prev]))
            mv = int(rng.choice(8, p=retain[h]))
            C[b, t + 1] = c_curr
            mask[b, t] = mv
            src = np.empty((3, 100), dtype=np.float64)
            u_prev = (c_prev // 9, (c_prev // 3) % 3, c_prev % 3)
            u_curr = (c_curr // 9, (c_curr // 3) % 3, c_curr % 3)
            for m in range(3):
                d = int(delay[h, m])
                src[m, :d] = waves[m, u_prev[m], 100 - d:]
                src[m, d:] = waves[m, u_curr[m], :100 - d]
                src[m] *= gain[b, t, m]
            mu = mix[h] @ src
            eps = chol[h] @ rng.standard_normal(300)
            obs = mu + eps.reshape(3, 100)
            for o in range(3):
                y[b, t, o] = obs[o] if ((mv >> o) & 1) else 0.0
            c_prev = c_curr
            h_prev = h
            rem -= 1
            if rem == 0:
                s = int(rng.choice(5, p=renew[s]))
                rem = int(rng.choice(4, p=dwell[s])) + 1

    case = dict(
        waves=waves, curvature=curvature, y=y, gain=gain, mask=mask,
        delay=delay, mix=mix, cov=cov, retain=retain,
        p0=p0, renew=renew, dwell=dwell, init=init, source=source,
        h0=h0, contact=contact,
    )
    return case, C


def sample_edge_case_regime():
    """Adversarial boundary mini-regime: full blackout record (mask=0) + extreme delays 1 & 99."""
    cfg = dict(
        idx=99, name="E01_boundary_blackout_delays", family="F2_behavioral_invariance_and_edge_cases",
        seed=99001, B=8, T=6,
        curvature=[0.4, 1.0, 3.5], delay=[[1, 99, 1], [99, 1, 99], [1, 50, 99], [99, 50, 1]],
        mix_offdiag=0.20, mix_diag=(0.85, 1.15), noise_std=3.0, hw_noise_mult=[0.9, 1.0, 1.1, 1.2],
        rho_t=0.4, cross_corr=0.2,
        retain=[
            [0.25, 0.05, 0.05, 0.10, 0.05, 0.10, 0.10, 0.30],
            [0.35, 0.05, 0.05, 0.10, 0.05, 0.10, 0.10, 0.20],
            [0.45, 0.05, 0.05, 0.08, 0.05, 0.08, 0.08, 0.16],
            [0.55, 0.05, 0.05, 0.07, 0.05, 0.07, 0.07, 0.09],
        ],
        renew=[
            [0.0, 0.25, 0.25, 0.25, 0.25],
            [0.25, 0.0, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.0, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.0, 0.25],
            [0.25, 0.25, 0.25, 0.25, 0.0],
        ],
        dwell=[[0.25, 0.25, 0.25, 0.25]] * 5,
        stay_prob=0.65, hw_stay=0.65, gain_range=(0.5, 2.0), blend_alpha=0.50,
    )
    case, C = sample_regime(cfg)
    # Force record 0 to be an entire zero-mask telemetry blackout (valid under retain > 0)
    case["mask"][0, :] = 0
    case["y"][0, :, :, :] = 0.0
    # Force record 1 to alternate 0 and 7
    case["mask"][1, 0::2] = 0
    case["y"][1, 0::2, :, :] = 0.0
    return case, C
