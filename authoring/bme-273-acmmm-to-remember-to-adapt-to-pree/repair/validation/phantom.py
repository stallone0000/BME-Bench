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
    "gain": 0.0116,
    "light": 0.077,
    "motion": 0.0635,
    "noise": 0.295,
    "spectrum": 0.0295,
}

REGIME_CEILINGS = {
    "gain_adj": 0.069,
    "light": 0.097,
    "motion": 0.0805,
    "noise": 0.45,
    "spectrum": 0.045,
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


def generate_suite(base_seed=1020445637613782252, n_streams=N_STREAMS_PER_REGIME):
    suite = []
    for r_idx, spec in enumerate(REGIME_SPECS):
        rng = np.random.default_rng(base_seed + r_idx * 1009)
        streams = [generate_stream(rng, spec) for _ in range(n_streams)]
        suite.append((spec, streams))
    return suite


def generate_probe_streams(base_seed=820101423209800275):
    rng_a = np.random.default_rng(base_seed)
    rng_b = np.random.default_rng(base_seed + 17)
    return generate_stream(rng_a, REGIME_SPECS[3]), generate_stream(rng_b, REGIME_SPECS[6])

# Private stress suite. Sample new cameras independently in strata of
# ideal optical noise. Phase, motion, spectra and drift all remain fresh.
from strata import ideal_noise
_draw_setup = gen_setup


def _matched_setup(rng, *args, **kwargs):
    if _targets is None:
        return _draw_setup(rng, *args, **kwargs)
    target = next(_targets)
    best = None
    distance = math.inf
    for _ in range(128):
        camera = _draw_setup(rng, *args, **kwargs)
        error = abs(ideal_noise(camera) / target - 1)
        if error < distance:
            distance, best = error, camera
        if distance <= .04:
            break
    return best


gen_setup = _matched_setup
_unmatched_suite = generate_suite
_targets = None


def generate_suite(base_seed=1020445637613782252, n_streams=N_STREAMS_PER_REGIME):
    global _targets
    _targets = iter([0.21492958671464613, 0.18461947064909867, 0.23328431562365975, 0.21360236762694965, 0.2423421821646608, 0.2132994172777422, 0.18580645806665858, 0.20711498397376657, 0.18926890259957604, 0.1956118712174935, 0.23242425539323358, 0.19881368125032475, 0.2145248995536859, 0.22985632860670685, 0.23856632252428014, 0.19732701623422236, 0.21251785299419504, 0.27537235492096646, 0.25079700456980003, 0.20486369610443722, 0.22665607109302063, 0.20929892481692086, 0.21774964553304416, 0.1995961368438935, 0.19800230324060641, 0.22501784350673512, 0.20243719767733084, 0.24419793386705194, 0.22642863479158126, 0.2528579346880063, 0.1930217806675559, 0.22988373966585204, 0.23064814672774733, 0.21348191153386206, 0.21783201611891392, 0.22522581044616563, 0.24978565978163297, 0.2444823897310992, 0.24142012250214115, 0.25308341262254624, 0.20921019147466202, 0.2157841944772191, 0.22280321025464905, 0.19563299308342974, 0.2547222573474029, 0.260721299630863, 0.1867972254934564, 0.2170932299254395, 0.22285512636636576, 0.21993743101823487, 0.2490160204608939, 0.28238542334634026, 0.22193086469313156, 0.24005087974152078, 0.23964919785268665, 0.22028700762466188, 0.21925090036915773, 0.19777825968655277, 0.22698455745067853, 0.18872566296494986, 0.2847166629512877, 0.20511020185752268, 0.1873050178125005, 0.205508586879926, 0.21765747876522454, 0.23181485847327774, 0.27293248888667615, 0.22768246000544343, 0.18816492170939336, 0.2254614356477084, 0.2518021716687302, 0.2087372440967682, 0.2406034949464508, 0.20067566598611258, 0.2338221427498084, 0.2047130562070283, 0.19498882412926594, 0.23626736139229806, 0.2223695770272077, 0.24329979801422918, 0.20485672820349193, 0.22188776923031936, 0.19852380807867567, 0.1931028677222526, 0.23270713062373027, 0.22395891113298788, 0.20101930814512545, 0.20684879069320328, 0.20592102641916762, 0.22198337145072386, 0.20208210849260205, 0.22781208625869456, 0.23987064283360326, 0.19608071856172096, 0.2247031720504233, 0.19462600024178098, 0.23607974160494227, 0.22751627706893054, 0.21349500681641867, 0.18181920533229814, 0.23481693614047755, 0.20791463764638723, 0.2643436796402168, 0.2231353407104029, 0.21313917583759637, 0.2494010847259557, 0.2666841735772203, 0.1995550175762116, 0.1699062146746426, 0.2192692843131705, 0.22984419163641603, 0.17097918029986175, 0.22165603840268505, 0.22760047298187533, 0.23747696167448842, 0.2676197853621108, 0.2552903306287967, 0.2660846367579755, 0.21855545206841331, 0.23786415964793553, 0.20155872353767737, 0.20454516645034462, 0.227532967867396, 0.2217077463198031, 0.1988853522892295, 0.2090744338083821, 0.20175569640040406, 0.21369784342007517, 0.26049356523783357, 0.20074381665279473, 0.21539129373705238, 0.19093288239017694, 0.22329510486964133, 0.2075009911433641, 0.2350997942345447, 0.17596256629239004, 0.24195948093070863, 0.2096946792629753, 0.21828275652665866, 0.2633666159524892, 0.2814579854434013, 0.20128211928628173, 0.20617248863689122, 0.1997920272870731, 0.21574692411656027, 0.2501273462680306, 0.26137452592129895, 0.264718933949257, 0.22873802905230314, 0.21001938837536305, 0.24349259906869544, 0.2469764471205893, 0.2407659324682222, 0.2265505632721262, 0.20902011333950046, 0.2261134705794183, 0.21945982915529366, 0.20122845538909603, 0.24851192226572338, 0.240579052123487, 0.3259936684340611, 0.37160756587522, 0.4032105584739893, 0.4137329777804702, 0.3909672148906959, 0.356110759833918, 0.5425772849220584, 0.2878116543737919, 0.3375475666675105, 0.2935885940657238, 0.3867595095768057, 0.3773004018199353, 0.37356293131877155, 0.3497065394945079, 0.38833295051846917, 0.3754500371094351, 0.459831733987435, 0.48176222834105825, 0.33801723772368236, 0.3735971088905576, 0.29015420384264434, 0.3201303974526258, 0.3376163384135645, 0.3349385513529061, 0.3491094407784863, 0.2987332756940699, 0.5504397609410434, 0.44846335449990377, 0.4078302898102378, 0.36139356674109785, 0.3194522453346202, 0.3040081135797964, 0.2074037964415962, 0.21767841986391803, 0.20992886841897093, 0.18561983496131354, 0.20954257372597365, 0.19194647327841466, 0.1871538482632161, 0.2496089739820395, 0.1930071785849318, 0.17513792429380082, 0.21526893270579245, 0.2126228384892015, 0.2091924676295843, 0.23855774492301454, 0.22006332789144056, 0.2819756505457055, 0.21695457667046417, 0.24863259137768323, 0.2428189114100631, 0.2088444019863132, 0.18255287723256647, 0.19657819775503008, 0.23260901133679202, 0.21114273007018622, 0.24976871627275374, 0.22998991435788269, 0.22593144167081958, 0.21093550774483763, 0.23666778775031405, 0.22712689428688504, 0.22218034241523651, 0.2860122103001556, 0.24285539638400083, 0.22097206172705416, 0.21152161784308013, 0.25061114330371786, 0.22533976331031494, 0.22844588830853985, 0.20372492176985102, 0.24019990029845698, 0.2710976583143396, 0.21672971690133871, 0.2294854580467933, 0.20002831142683208, 0.19361693606905503, 0.23204950209925712, 0.2645640261553677, 0.2173822866882221, 0.20324463481324676, 0.20705645237610426, 0.23385126305801066, 0.21716635360257902, 0.22734957931485428, 0.21818265137209714, 0.19429576721898725, 0.21190617965600062, 0.2747724150912608, 0.2204248829615668, 0.2429040297210384, 0.22057946652821495, 0.23527550242046052, 0.23364749145873226, 0.2684635968768204, 0.23227962249549694, 0.23339178578744707, 0.22605394959856573, 0.22967775193553705, 0.2161138093593912, 0.24398925934278556, 0.22939096462760267, 0.22046603395076717, 0.17605915487279547, 0.2054369254084517, 0.1961475450084139, 0.2925477024538699, 0.24328759414507767, 0.2085185114731428, 0.22448301782421123, 0.19022793233928417, 0.2004664809112866, 0.26618303102719976, 0.22249000712929629, 0.20800840624584024, 0.19690986184221887, 0.2083002079852097, 0.22457869600183186, 0.18139172385373684, 0.24939480200191555, 0.21502510682894047, 0.23600601797106108, 0.21147923394343965, 0.23335559784182638, 0.2201912777458329, 0.21370906621793012, 0.25346587190814035, 0.23077394061475673, 0.19029012946387655, 0.2026511607919276, 0.24004581210536574, 0.22918487117282785, 0.21157172655496012, 0.22704116583027542, 0.19871154200370625, 0.21815727811204047, 0.24311184598760088, 0.19613071433563578, 0.21112209439585425, 0.20874021721102098, 0.26641877892637444, 0.21910389418094872, 0.23776657209646546, 0.2333341129043148, 0.3439430446794712, 0.2203209525500153, 0.2315923572559332, 0.2675006012339803, 0.28196397934758927, 0.2348254784962387, 0.28852559873986505, 0.26118480286274803, 0.3008028095784224, 0.25758371343796765, 0.31537989090723983, 0.26464093873618305, 0.21381466374209146, 0.32964645405679044, 0.2713548420026593, 0.2351241290480751, 0.2537219925991186, 0.29717212445911595, 0.21317489814638624, 0.2834165110899154, 0.26922792768039316, 0.25703621533841386, 0.2752737016920471, 0.2303295554522469, 0.3171521687893031, 0.2688130191916755, 0.2150717984733063, 0.260302085827569, 0.24383787720336675, 0.25326991377102204, 0.24883969871562045, 0.2054542577758488])
    try:
        suite = _unmatched_suite(base_seed, n_streams)
        assert next(_targets, None) is None
        return suite
    finally:
        _targets = None
