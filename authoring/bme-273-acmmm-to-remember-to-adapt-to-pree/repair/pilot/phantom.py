"""Independent 12-regime adversarial optical rPPG phantom generator strictly from CONTRACT.md."""

import math
import numpy as np

FS = 30.0
N_FRAMES = 300
N_REGIONS = 10
N_CHANNELS = 30
N_STREAMS_PER_REGIME = 16
N_PAIRS_PER_STREAM = 12

POOLED_CEILINGS = {
    "gain": 0.015,
    "light": 0.093,
    "motion": 0.066,
    "noise": 0.305,
    "spectrum": 0.0355,
}

REGIME_CEILINGS = {
    "gain_adj": 0.073,
    "light": 0.1195,
    "motion": 0.0775,
    "noise": 0.478,
    "spectrum": 0.0515,
}

REGIME_SPECS = [
    {
        "id": "R01_nominal_persistent",
        "family": "persistent_baseline",
        "schedule": [0] * 12,
        "noise_scale": 0.50,
        "noise_aniso": 2.4,
        "drift_step": 0.015,
        "drift_pair": 0.032,
        "dormant": None,
        "inband": 0.35,
        "bursty": False,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R02_dormant_light_return",
        "family": "dormant_source_memory",
        "schedule": [0] * 12,
        "noise_scale": 0.52,
        "noise_aniso": 2.4,
        "drift_step": 0.015,
        "drift_pair": 0.032,
        "dormant": "light",
        "inband": 0.40,
        "bursty": False,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R03_dormant_motion_return",
        "family": "dormant_source_memory",
        "schedule": [0] * 12,
        "noise_scale": 0.52,
        "noise_aniso": 2.4,
        "drift_step": 0.015,
        "drift_pair": 0.032,
        "dormant": "motion",
        "inband": 0.40,
        "bursty": True,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R04_abrupt_aba_revisit",
        "family": "multi_setup_revisit",
        "schedule": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
        "noise_scale": 0.52,
        "noise_aniso": 2.5,
        "drift_step": 0.015,
        "drift_pair": 0.032,
        "dormant": "revisit_both",
        "inband": 0.40,
        "bursty": False,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R05_multi_abc_revisit",
        "family": "multi_setup_revisit",
        "schedule": [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2],
        "noise_scale": 0.52,
        "noise_aniso": 2.5,
        "drift_step": 0.015,
        "drift_pair": 0.030,
        "dormant": "revisit_both",
        "inband": 0.38,
        "bursty": False,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R06_inband_harmonic_jamming",
        "family": "spectral_jamming",
        "schedule": [0] * 6 + [1] * 6,
        "noise_scale": 0.52,
        "noise_aniso": 2.4,
        "drift_step": 0.015,
        "drift_pair": 0.030,
        "dormant": None,
        "inband": 0.70,
        "bursty": False,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R07_high_heteroscedastic_noise",
        "family": "heteroscedastic_noise",
        "schedule": [0] * 6 + [1] * 6,
        "noise_scale": 0.92,
        "noise_aniso": 5.2,
        "drift_step": 0.015,
        "drift_pair": 0.030,
        "dormant": None,
        "inband": 0.35,
        "bursty": False,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R08_strong_bursty_motion",
        "family": "bursty_motion_artifacts",
        "schedule": [0] * 6 + [1] * 6,
        "noise_scale": 0.52,
        "noise_aniso": 2.6,
        "drift_step": 0.015,
        "drift_pair": 0.032,
        "dormant": None,
        "inband": 0.45,
        "bursty": True,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R09_chromatic_camera_shift",
        "family": "optical_chromatic_shift",
        "schedule": [0] * 4 + [1] * 4 + [0] * 4,
        "noise_scale": 0.54,
        "noise_aniso": 2.6,
        "drift_step": 0.015,
        "drift_pair": 0.032,
        "dormant": "revisit_light",
        "inband": 0.40,
        "bursty": False,
        "color_wide": True,
        "extreme_hr": False,
    },
    {
        "id": "R10_drifting_transfer_patterns",
        "family": "nonstationary_drift",
        "schedule": [0] * 12,
        "noise_scale": 0.52,
        "noise_aniso": 2.4,
        "drift_step": 0.048,
        "drift_pair": 0.034,
        "dormant": None,
        "inband": 0.35,
        "bursty": False,
        "color_wide": False,
        "extreme_hr": False,
    },
    {
        "id": "R11_extreme_hr_rapid_drift",
        "family": "physiological_boundary_hr",
        "schedule": [0] * 6 + [1] * 6,
        "noise_scale": 0.52,
        "noise_aniso": 2.4,
        "drift_step": 0.015,
        "drift_pair": 0.032,
        "dormant": None,
        "inband": 0.45,
        "bursty": False,
        "color_wide": False,
        "extreme_hr": True,
    },
    {
        "id": "R12_combined_adversarial_stress",
        "family": "combined_coupled_stress",
        "schedule": [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1],
        "noise_scale": 0.62,
        "noise_aniso": 3.5,
        "drift_step": 0.025,
        "drift_pair": 0.032,
        "dormant": "revisit_both",
        "inband": 0.58,
        "bursty": True,
        "color_wide": True,
        "extreme_hr": False,
    },
]


def sd(z):
    """Population standard deviation with divisor N=300 as defined in CONTRACT.md."""
    z = np.asarray(z, dtype=np.float64)
    z = z - np.mean(z)
    return float(np.sqrt(np.mean(z * z)))


def _gls_check_norm(a, U, sigma2):
    inv_s = 1.0 / np.sqrt(np.maximum(sigma2, 1e-8))
    aw = a * inv_s
    Uw = U * inv_s[:, None]
    Q, _ = np.linalg.qr(Uw)
    aw_perp = aw - Q @ (Q.T @ aw)
    denom = float(np.dot(aw_perp, aw_perp))
    if denom < 1e-10:
        return 1e9
    v = (aw_perp / denom) * inv_s
    return float(np.linalg.norm(v))


def gen_pulse(rng, bpm_lo=52.0, bpm_hi=135.0, max_drift=8.0, resp_max=0.16, extreme=False):
    t = np.arange(N_FRAMES, dtype=np.float64) / FS
    if extreme:
        if rng.random() < 0.5:
            f0 = rng.uniform(43.0, 56.0) / 60.0
        else:
            f0 = rng.uniform(130.0, 155.0) / 60.0
    else:
        f0 = rng.uniform(bpm_lo, bpm_hi) / 60.0
    drift_lin = rng.uniform(-max_drift, max_drift) / 60.0 * (t / 10.0 - 0.5)
    drift_sin = rng.uniform(0.0, max_drift * 0.4) / 60.0 * np.sin(
        2.0 * math.pi * rng.uniform(0.08, 0.25) * t + rng.uniform(0.0, 2.0 * math.pi)
    )
    f_t = np.clip(f0 + drift_lin + drift_sin, 40.5 / 60.0, 159.5 / 60.0)
    phi = rng.uniform(0.0, 2.0 * math.pi) + 2.0 * math.pi * np.cumsum(f_t) / FS
    h2 = rng.uniform(0.18, 0.35)
    h3 = rng.uniform(0.05, 0.14)
    psi2 = rng.uniform(-0.8, 0.8)
    psi3 = rng.uniform(-1.0, 1.0)
    w = np.cos(phi) + h2 * np.cos(2.0 * phi + psi2) + h3 * np.cos(3.0 * phi + psi3)
    resp = 1.0 + rng.uniform(0.06, resp_max) * np.sin(
        2.0 * math.pi * rng.uniform(0.14, 0.34) * t + rng.uniform(0.0, 2.0 * math.pi)
    )
    p = resp * w
    p -= np.mean(p)
    p /= sd(p)
    return p, float(np.mean(f_t))


def gen_disturbance_wave(rng, rms, inband_frac=0.35, bursty=False, hr_hint_hz=None):
    t = np.arange(N_FRAMES, dtype=np.float64) / FS
    w_slow = np.zeros(N_FRAMES, dtype=np.float64)
    for _ in range(2):
        w_slow += rng.uniform(0.3, 1.0) * np.sin(
            2.0 * math.pi * rng.uniform(0.04, 0.45) * t + rng.uniform(0.0, 2.0 * math.pi)
        )
    if hr_hint_hz is not None and rng.random() < 0.70:
        sign = -1.0 if rng.random() < 0.5 else 1.0
        f_ib = float(np.clip(hr_hint_hz + sign * rng.uniform(0.14, 0.42), 0.70, 2.85))
    else:
        f_ib = float(rng.uniform(0.70, 2.85))
    ph = rng.uniform(0.0, 2.0 * math.pi) + 2.0 * math.pi * np.cumsum(
        f_ib + rng.uniform(-0.07, 0.07) * (t / 10.0 - 0.5)
    ) / FS
    w_ib = np.cos(ph) + rng.uniform(0.12, 0.35) * np.cos(2.0 * ph + rng.uniform(0.0, 2.0 * math.pi))
    raw = rng.normal(0.0, 1.0, N_FRAMES)
    kernel = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float64)
    w_bb = np.convolve(raw, kernel, mode="same")
    for arr in (w_slow, w_ib, w_bb):
        arr -= np.mean(arr)
        s = sd(arr)
        if s > 1e-12:
            arr /= s
    c_ib = math.sqrt(inband_frac)
    c_rest = math.sqrt(max(1.0 - inband_frac, 0.05))
    r_slow = rng.uniform(0.45, 0.80)
    z = c_ib * w_ib + c_rest * (math.sqrt(r_slow) * w_slow + math.sqrt(1.0 - r_slow) * w_bb)
    if bursty:
        env = np.full(N_FRAMES, 0.07, dtype=np.float64)
        n_bursts = int(rng.integers(1, 3))
        for _ in range(n_bursts):
            center = rng.uniform(1.0, 9.0)
            width = rng.uniform(0.45, 1.05)
            env += np.exp(-0.5 * ((t - center) / width) ** 2)
        z = z * env
    z -= np.mean(z)
    s = sd(z)
    if s > 1e-12:
        z = z / s * rms
    return z


def gen_setup(rng, noise_scale=0.52, noise_aniso=2.4, color_wide=False):
    angles = 2.0 * math.pi * np.arange(8, dtype=np.float64) / 8.0
    for _ in range(80):
        a = np.zeros((10, 3), dtype=np.float64)
        phi_p = rng.uniform(0.0, 2.0 * math.pi)
        perf = 1.0 + rng.uniform(0.18, 0.42) * np.cos(angles + phi_p) + rng.normal(0.0, 0.14, 8)
        perf = np.clip(perf, 0.25, 2.2)
        perf /= np.mean(perf)

        if color_wide:
            r_ratio = rng.uniform(0.24, 0.58)
            b_ratio = rng.uniform(0.14, 0.42)
            reg_jit = 0.06
        else:
            r_ratio = rng.uniform(0.32, 0.49)
            b_ratio = rng.uniform(0.19, 0.34)
            reg_jit = 0.04

        a[:8, 1] = perf
        a[:8, 0] = perf * np.clip(r_ratio + rng.normal(0.0, reg_jit, 8), 0.08, 0.85)
        a[:8, 2] = perf * np.clip(b_ratio + rng.normal(0.0, reg_jit, 8), 0.06, 0.72)
        a[:8, 1] /= np.mean(a[:8, 1])

        u_L1 = np.zeros((10, 3), dtype=np.float64)
        sh1 = 1.0 + rng.uniform(0.12, 0.35) * np.cos(angles + rng.uniform(0.0, 2.0 * math.pi)) + rng.normal(0.0, 0.08, 8)
        sh1 = np.clip(sh1, 0.4, 1.8)
        rgb1 = np.array([rng.uniform(0.82, 1.18), rng.uniform(0.88, 1.12), rng.uniform(0.80, 1.18)])
        u_L1[:8] = sh1[:, None] * rgb1[None, :] + rng.normal(0.0, 0.05, (8, 3))
        u_L1[8:] = rng.uniform(0.75, 1.35, (2, 1)) * rgb1[None, :] + rng.normal(0.0, 0.05, (2, 3))

        u_L2 = np.zeros((10, 3), dtype=np.float64)
        sh2 = 0.65 + 0.55 * np.cos(angles + rng.uniform(0.0, 2.0 * math.pi)) + rng.normal(0.0, 0.10, 8)
        rgb2 = np.array([rng.uniform(0.55, 0.95), rng.uniform(-0.25, 0.25), -rng.uniform(0.55, 0.95)])
        if rng.random() < 0.5:
            rgb2 = -rgb2
        u_L2[:8] = sh2[:, None] * rgb2[None, :] + rng.normal(0.0, 0.08, (8, 3))
        u_L2[8:] = rng.uniform(0.55, 1.25, (2, 1)) * rgb2[None, :] + rng.normal(0.0, 0.08, (2, 3))

        u_M1 = np.zeros((10, 3), dtype=np.float64)
        phi_m = rng.uniform(0.0, 2.0 * math.pi)
        sm1 = np.cos(angles + phi_m) + rng.normal(0.0, 0.18, 8)
        rgb_m1 = np.array([rng.uniform(0.7, 1.15), rng.uniform(0.6, 1.05), rng.uniform(0.45, 0.95)])
        u_M1[:8] = sm1[:, None] * rgb_m1[None, :] + rng.normal(0.0, 0.10, (8, 3))
        u_M1[8:] = rng.normal(0.0, 0.14, (2, 3))

        u_M2 = np.zeros((10, 3), dtype=np.float64)
        sm2 = np.sin(angles + phi_m) + 0.35 * np.cos(2.0 * angles + rng.uniform(0.0, 2.0 * math.pi)) + rng.normal(0.0, 0.18, 8)
        rgb_m2 = np.array([rng.uniform(0.55, 1.1), rng.uniform(0.55, 1.1), rng.uniform(0.5, 1.0)])
        u_M2[:8] = sm2[:, None] * rgb_m2[None, :] + rng.normal(0.0, 0.10, (8, 3))
        u_M2[8:] = rng.normal(0.0, 0.14, (2, 3))

        U = np.stack([u_L1.ravel(), u_L2.ravel(), u_M1.ravel(), u_M2.ravel()], axis=1)
        for k in range(4):
            U[:, k] = U[:, k] / np.linalg.norm(U[:, k]) * 3.5

        log_s = rng.uniform(-math.log(noise_aniso) / 2.0, math.log(noise_aniso) / 2.0, (10, 3))
        ch_mult = np.array([1.05, 0.85, 1.15])[None, :]
        sigma = noise_scale * np.exp(log_s) * ch_mult

        svals = np.linalg.svd(U, compute_uv=False)
        v_norm = _gls_check_norm(a.ravel(), U, sigma.ravel() ** 2)
        if svals[-1] / svals[0] > 0.25 and 0.10 < v_norm < 1.45:
            return {"a": a.ravel(), "U": U, "sigma": sigma.ravel()}
    raise RuntimeError("Failed to sample well-conditioned setup")


def generate_stream(rng, spec):
    n_setups = max(spec["schedule"]) + 1
    setups = [
        gen_setup(
            rng,
            noise_scale=spec["noise_scale"],
            noise_aniso=spec["noise_aniso"],
            color_wide=spec["color_wide"],
        )
        for _ in range(n_setups)
    ]
    drift_state = [np.zeros((30, 4), dtype=np.float64) for _ in range(n_setups)]
    seen_counts = [0] * n_setups
    pairs = []

    for step, sid in enumerate(spec["schedule"]):
        st = setups[sid]
        a = st["a"]
        U0 = st["U"]
        sig = st["sigma"]
        seen = seen_counts[sid]
        seen_counts[sid] += 1

        col_scale = np.linalg.norm(U0, axis=0, keepdims=True) / math.sqrt(30.0)
        innov = rng.normal(0.0, spec["drift_step"], U0.shape) * col_scale
        drift_state[sid] = 0.85 * drift_state[sid] + innov
        U_cal = U0 + drift_state[sid]
        d_pair = rng.normal(0.0, spec["drift_pair"], U0.shape) * col_scale
        U_meas = U_cal + d_pair

        amp_L_cal = rng.uniform(2.2, 3.6, 2)
        amp_M_cal = rng.uniform(1.8, 3.0, 2)
        amp_L_meas = rng.uniform(2.2, 3.6, 2)
        amp_M_meas = rng.uniform(1.8, 3.0, 2)

        dorm = spec["dormant"]
        is_revisit = (step > 0 and seen >= 2 and spec["schedule"][step - 1] != sid) or (
            step >= 4 and sid in spec["schedule"][: step - 2] and seen >= 2
        )
        if dorm == "light" and seen >= 2:
            idx = step % 2
            amp_L_cal[idx] = rng.uniform(0.03, 0.08)
            if step % 3 == 0:
                amp_L_cal[1 - idx] = rng.uniform(0.03, 0.08)
        elif dorm == "motion" and seen >= 2:
            idx = step % 2
            amp_M_cal[idx] = rng.uniform(0.03, 0.08)
            if step % 3 == 0:
                amp_M_cal[1 - idx] = rng.uniform(0.03, 0.08)
        elif dorm == "revisit_light" and is_revisit:
            amp_L_cal *= rng.uniform(0.02, 0.07, 2)
        elif dorm == "revisit_both" and is_revisit:
            amp_L_cal[step % 2] = rng.uniform(0.02, 0.07)
            amp_M_cal[(step + 1) % 2] = rng.uniform(0.02, 0.07)
            if step % 2 == 0:
                amp_L_cal[(step + 1) % 2] = rng.uniform(0.03, 0.09)
                amp_M_cal[step % 2] = rng.uniform(0.03, 0.09)

        max_d = 14.0 if spec["extreme_hr"] else 8.0
        resp_m = 0.22 if spec["extreme_hr"] else 0.16
        p_cal, f_cal = gen_pulse(rng, max_drift=max_d, resp_max=resp_m, extreme=spec["extreme_hr"])
        p_meas, f_meas = gen_pulse(rng, max_drift=max_d, resp_max=resp_m, extreme=spec["extreme_hr"])

        hr_hint_c = f_cal if spec["inband"] > 0.55 else None
        hr_hint_m = f_meas if spec["inband"] > 0.55 else None

        sL_cal = np.column_stack(
            [gen_disturbance_wave(rng, amp_L_cal[k], spec["inband"], False, hr_hint_c) for k in range(2)]
        )
        sM_cal = np.column_stack(
            [gen_disturbance_wave(rng, amp_M_cal[k], spec["inband"], spec["bursty"], hr_hint_c) for k in range(2)]
        )
        sL_meas = np.column_stack(
            [gen_disturbance_wave(rng, amp_L_meas[k], spec["inband"], False, hr_hint_m) for k in range(2)]
        )
        sM_meas = np.column_stack(
            [gen_disturbance_wave(rng, amp_M_meas[k], spec["inband"], spec["bursty"], hr_hint_m) for k in range(2)]
        )

        E_cal = rng.normal(0.0, 1.0, (N_FRAMES, N_CHANNELS)) * sig[None, :]
        E_cal -= np.mean(E_cal, axis=0, keepdims=True)
        E_meas = rng.normal(0.0, 1.0, (N_FRAMES, N_CHANNELS)) * sig[None, :]
        E_meas -= np.mean(E_meas, axis=0, keepdims=True)

        L_cal = sL_cal @ U_cal[:, :2].T
        M_cal = sM_cal @ U_cal[:, 2:].T
        X_cal = np.outer(p_cal, a) + L_cal + M_cal + E_cal
        X_cal -= np.mean(X_cal, axis=0, keepdims=True)

        L_meas = sL_meas @ U_meas[:, :2].T
        M_meas = sM_meas @ U_meas[:, 2:].T
        pairs.append(
            {
                "X_cal": np.ascontiguousarray(X_cal.reshape(N_FRAMES, N_REGIONS, 3), dtype=np.float64),
                "p_meas": np.ascontiguousarray(p_meas, dtype=np.float64),
                "a": np.ascontiguousarray(a, dtype=np.float64),
                "L_meas": np.ascontiguousarray(L_meas, dtype=np.float64),
                "M_meas": np.ascontiguousarray(M_meas, dtype=np.float64),
                "E_meas": np.ascontiguousarray(E_meas, dtype=np.float64),
            }
        )
    return pairs


def generate_suite(base_seed=1060008503460643504, n_streams=N_STREAMS_PER_REGIME):
    suite = []
    for r_idx, spec in enumerate(REGIME_SPECS):
        rng = np.random.default_rng(base_seed + r_idx * 1009)
        streams = [generate_stream(rng, spec) for _ in range(n_streams)]
        suite.append((spec, streams))
    return suite


def generate_probe_streams(base_seed=155620491540504373):
    rng_a = np.random.default_rng(base_seed)
    rng_b = np.random.default_rng(base_seed + 17)
    return generate_stream(rng_a, REGIME_SPECS[3]), generate_stream(rng_b, REGIME_SPECS[6])
