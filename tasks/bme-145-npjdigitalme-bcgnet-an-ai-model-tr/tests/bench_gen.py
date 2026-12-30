"""Independent synthetic biomedical bench generator for Role-B hidden evaluation.

Generates 12 adversarial physical/clinical regimes (18 records each, T=300 s)
strictly following CONTRACT.md sensor physics, sampling conventions, and reference targets.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

MASTER_SEED = 20261230

REGIME_SPECS = [
    {
        "id": "R01_baseline_apnea",
        "desc": "Baseline sleep with hypopnea/apnea episodes, moderate preload drift, sparse affine vibration",
        "f_resp": (0.17, 0.27), "h2": (0.07, 0.14), "n_ep": (2, 3), "ep_depth": (0.15, 0.40),
        "hr_base": (58.0, 78.0), "hr_rsa": (2.5, 5.0), "hr_surge": (6.0, 14.0), "hr_jitter": (0.006, 0.014),
        "j_sigma": (0.014, 0.020), "j_amp": (0.48, 0.72), "morph_mod": 0.18,
        "snore_rms": (0.030, 0.055), "snore_prob": 0.70,
        "p_range": (0.72, 1.32), "p_steps": 2, "p_saturate": False,
        "n_taps": (4, 5), "tap_delay_hi": 16, "tap_norm": (0.55, 0.85), "slope_frac": (0.35, 0.55),
        "drive_slow": (0.30, 0.55), "drive_tone": (0.10, 0.20), "drive_broad": (0.09, 0.16), "drive_trans": (0.45, 0.85),
        "drift_amp": (0.20, 0.45), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R02_strong_preload_slope_vibration",
        "desc": "Large preload swings coupled with strong preload-slope vibration transmission",
        "f_resp": (0.16, 0.28), "h2": (0.07, 0.15), "n_ep": (2, 3), "ep_depth": (0.15, 0.38),
        "hr_base": (58.0, 82.0), "hr_rsa": (2.5, 5.0), "hr_surge": (8.0, 16.0), "hr_jitter": (0.006, 0.015),
        "j_sigma": (0.014, 0.020), "j_amp": (0.48, 0.72), "morph_mod": 0.18,
        "snore_rms": (0.030, 0.055), "snore_prob": 0.75,
        "p_range": (0.52, 1.48), "p_steps": 4, "p_saturate": False,
        "n_taps": (4, 6), "tap_delay_hi": 20, "tap_norm": (0.80, 1.15), "slope_frac": (0.72, 0.92),
        "drive_slow": (0.55, 0.95), "drive_tone": (0.18, 0.34), "drive_broad": (0.16, 0.26), "drive_trans": (0.65, 1.25),
        "drift_amp": (0.25, 0.55), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R03_preload_saturation_steps",
        "desc": "Preload settling and saturation plateaus against [0.5, 1.5] with strong pad drift",
        "f_resp": (0.15, 0.28), "h2": (0.07, 0.15), "n_ep": (2, 3), "ep_depth": (0.12, 0.36),
        "hr_base": (56.0, 80.0), "hr_rsa": (2.5, 5.5), "hr_surge": (7.0, 15.0), "hr_jitter": (0.006, 0.015),
        "j_sigma": (0.014, 0.020), "j_amp": (0.48, 0.72), "morph_mod": 0.20,
        "snore_rms": (0.028, 0.052), "snore_prob": 0.65,
        "p_range": (0.50, 1.50), "p_steps": 5, "p_saturate": True,
        "n_taps": (4, 6), "tap_delay_hi": 18, "tap_norm": (0.60, 0.95), "slope_frac": (0.45, 0.70),
        "drive_slow": (0.40, 0.75), "drive_tone": (0.12, 0.24), "drive_broad": (0.10, 0.19), "drive_trans": (0.50, 1.00),
        "drift_amp": (0.75, 1.35), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R04_low_preload_weak_signal",
        "desc": "Sustained low preload [0.50, 0.78] with elevated electronic noise floor",
        "f_resp": (0.17, 0.27), "h2": (0.07, 0.14), "n_ep": (2, 3), "ep_depth": (0.15, 0.38),
        "hr_base": (58.0, 80.0), "hr_rsa": (2.5, 5.0), "hr_surge": (7.0, 14.0), "hr_jitter": (0.006, 0.014),
        "j_sigma": (0.014, 0.020), "j_amp": (0.46, 0.68), "morph_mod": 0.16,
        "snore_rms": (0.032, 0.055), "snore_prob": 0.70,
        "p_range": (0.52, 0.78), "p_steps": 3, "p_saturate": False,
        "n_taps": (3, 5), "tap_delay_hi": 16, "tap_norm": (0.45, 0.72), "slope_frac": (0.35, 0.55),
        "drive_slow": (0.30, 0.55), "drive_tone": (0.10, 0.20), "drive_broad": (0.09, 0.16), "drive_trans": (0.45, 0.85),
        "drift_amp": (0.25, 0.50), "sigma_p": (0.018, 0.022), "sigma_w": (0.0045, 0.0065),
    },
    {
        "id": "R05_heavy_drift_slow_drive",
        "desc": "Severe <0.06 Hz pad drift combined with strong slow bed drive overlapping respiration",
        "f_resp": (0.15, 0.27), "h2": (0.07, 0.15), "n_ep": (2, 4), "ep_depth": (0.12, 0.35),
        "hr_base": (56.0, 78.0), "hr_rsa": (2.5, 5.0), "hr_surge": (7.0, 15.0), "hr_jitter": (0.006, 0.014),
        "j_sigma": (0.014, 0.020), "j_amp": (0.48, 0.72), "morph_mod": 0.18,
        "snore_rms": (0.028, 0.050), "snore_prob": 0.65,
        "p_range": (0.60, 1.40), "p_steps": 4, "p_saturate": False,
        "n_taps": (4, 6), "tap_delay_hi": 18, "tap_norm": (0.65, 1.00), "slope_frac": (0.45, 0.70),
        "drive_slow": (0.80, 1.35), "drive_tone": (0.12, 0.22), "drive_broad": (0.10, 0.18), "drive_trans": (0.50, 0.90),
        "drift_amp": (1.00, 1.65), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R06_tachypnea_second_harmonic",
        "desc": "Fast breathing (0.28-0.345 Hz) with prominent second harmonic near cardiac band",
        "f_resp": (0.28, 0.342), "h2": (0.14, 0.22), "n_ep": (2, 3), "ep_depth": (0.15, 0.38),
        "hr_base": (58.0, 82.0), "hr_rsa": (2.5, 5.0), "hr_surge": (7.0, 14.0), "hr_jitter": (0.006, 0.014),
        "j_sigma": (0.014, 0.019), "j_amp": (0.48, 0.72), "morph_mod": 0.18,
        "snore_rms": (0.030, 0.055), "snore_prob": 0.70,
        "p_range": (0.68, 1.35), "p_steps": 3, "p_saturate": False,
        "n_taps": (4, 6), "tap_delay_hi": 18, "tap_norm": (0.55, 0.90), "slope_frac": (0.40, 0.65),
        "drive_slow": (0.40, 0.75), "drive_tone": (0.12, 0.22), "drive_broad": (0.10, 0.18), "drive_trans": (0.45, 0.90),
        "drift_amp": (0.30, 0.65), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R07_bradypnea_long_apnea",
        "desc": "Slow breathing (0.115-0.155 Hz) near drift boundary with prolonged deep apnea and recovery",
        "f_resp": (0.120, 0.160), "h2": (0.06, 0.13), "n_ep": (2, 3), "ep_depth": (0.08, 0.24),
        "hr_base": (54.0, 76.0), "hr_rsa": (2.5, 5.5), "hr_surge": (10.0, 20.0), "hr_jitter": (0.006, 0.015),
        "j_sigma": (0.014, 0.020), "j_amp": (0.48, 0.72), "morph_mod": 0.20,
        "snore_rms": (0.028, 0.052), "snore_prob": 0.65,
        "p_range": (0.65, 1.35), "p_steps": 3, "p_saturate": False,
        "n_taps": (4, 6), "tap_delay_hi": 18, "tap_norm": (0.55, 0.90), "slope_frac": (0.40, 0.65),
        "drive_slow": (0.45, 0.85), "drive_tone": (0.12, 0.22), "drive_broad": (0.10, 0.18), "drive_trans": (0.45, 0.90),
        "drift_amp": (0.50, 0.95), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R08_tachycardia_hrv_transients",
        "desc": "Elevated HR (86-122 bpm) with narrow J lobes (12.5-15 ms), strong RSA, jitter, and surges",
        "f_resp": (0.17, 0.28), "h2": (0.07, 0.14), "n_ep": (2, 3), "ep_depth": (0.15, 0.38),
        "hr_base": (86.0, 114.0), "hr_rsa": (3.5, 6.5), "hr_surge": (10.0, 20.0), "hr_jitter": (0.006, 0.014),
        "j_sigma": (0.0126, 0.0155), "j_amp": (0.52, 0.78), "morph_mod": 0.20,
        "snore_rms": (0.028, 0.050), "snore_prob": 0.65,
        "p_range": (0.68, 1.36), "p_steps": 3, "p_saturate": False,
        "n_taps": (4, 6), "tap_delay_hi": 18, "tap_norm": (0.55, 0.90), "slope_frac": (0.40, 0.65),
        "drive_slow": (0.35, 0.65), "drive_tone": (0.14, 0.26), "drive_broad": (0.10, 0.18), "drive_trans": (0.50, 0.95),
        "drift_amp": (0.25, 0.55), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R09_bradycardia_morph_shift",
        "desc": "Slow HR (44-58 bpm), wide J lobes (18-21.5 ms), strong respiration-coupled morphology shift",
        "f_resp": (0.16, 0.26), "h2": (0.07, 0.14), "n_ep": (2, 3), "ep_depth": (0.15, 0.38),
        "hr_base": (44.0, 56.0), "hr_rsa": (2.0, 4.5), "hr_surge": (6.0, 14.0), "hr_jitter": (0.008, 0.020),
        "j_sigma": (0.0180, 0.0214), "j_amp": (0.46, 0.72), "morph_mod": 0.30,
        "snore_rms": (0.028, 0.050), "snore_prob": 0.65,
        "p_range": (0.65, 1.35), "p_steps": 3, "p_saturate": False,
        "n_taps": (4, 6), "tap_delay_hi": 18, "tap_norm": (0.55, 0.90), "slope_frac": (0.40, 0.65),
        "drive_slow": (0.35, 0.65), "drive_tone": (0.12, 0.24), "drive_broad": (0.10, 0.18), "drive_trans": (0.50, 0.95),
        "drift_amp": (0.25, 0.55), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R10_tonal_transient_vibration",
        "desc": "Full 0..20 delay span with strong mechanical tones in cardiac/snore bands and burst transients",
        "f_resp": (0.16, 0.28), "h2": (0.07, 0.15), "n_ep": (2, 3), "ep_depth": (0.14, 0.36),
        "hr_base": (58.0, 82.0), "hr_rsa": (2.5, 5.0), "hr_surge": (7.0, 15.0), "hr_jitter": (0.006, 0.014),
        "j_sigma": (0.014, 0.020), "j_amp": (0.48, 0.72), "morph_mod": 0.18,
        "snore_rms": (0.032, 0.058), "snore_prob": 0.75,
        "p_range": (0.60, 1.42), "p_steps": 4, "p_saturate": False,
        "n_taps": (5, 7), "tap_delay_hi": 20, "tap_norm": (0.75, 1.10), "slope_frac": (0.50, 0.75),
        "drive_slow": (0.45, 0.80), "drive_tone": (0.24, 0.42), "drive_broad": (0.16, 0.26), "drive_trans": (0.95, 1.65),
        "drift_amp": (0.30, 0.60), "sigma_p": (0.014, 0.017), "sigma_w": (0.0035, 0.0050),
    },
    {
        "id": "R11_intense_complex_snore",
        "desc": "Rich inspiratory snore (carrier, overtones, broadband turbulence, crisp quiet intervals) under broadband drive",
        "f_resp": (0.16, 0.28), "h2": (0.07, 0.15), "n_ep": (2, 4), "ep_depth": (0.10, 0.35),
        "hr_base": (58.0, 82.0), "hr_rsa": (2.5, 5.0), "hr_surge": (8.0, 16.0), "hr_jitter": (0.006, 0.014),
        "j_sigma": (0.014, 0.020), "j_amp": (0.48, 0.72), "morph_mod": 0.18,
        "snore_rms": (0.055, 0.095), "snore_prob": 0.85,
        "p_range": (0.60, 1.42), "p_steps": 4, "p_saturate": False,
        "n_taps": (4, 6), "tap_delay_hi": 20, "tap_norm": (0.65, 1.00), "slope_frac": (0.45, 0.72),
        "drive_slow": (0.35, 0.65), "drive_tone": (0.18, 0.32), "drive_broad": (0.18, 0.28), "drive_trans": (0.60, 1.15),
        "drift_amp": (0.25, 0.55), "sigma_p": (0.015, 0.019), "sigma_w": (0.0038, 0.0055),
    },
    {
        "id": "R12_combined_compound_stress",
        "desc": "Compound clinical stress combining preload saturation, strong affine 0..20 vibration, heavy drift, variable breathing/HR, and snore",
        "f_resp": (0.14, 0.31), "h2": (0.09, 0.18), "n_ep": (3, 4), "ep_depth": (0.09, 0.32),
        "hr_base": (54.0, 96.0), "hr_rsa": (3.0, 6.0), "hr_surge": (9.0, 18.0), "hr_jitter": (0.006, 0.016),
        "j_sigma": (0.0132, 0.0205), "j_amp": (0.46, 0.74), "morph_mod": 0.24,
        "snore_rms": (0.038, 0.068), "snore_prob": 0.75,
        "p_range": (0.50, 1.48), "p_steps": 5, "p_saturate": True,
        "n_taps": (5, 7), "tap_delay_hi": 20, "tap_norm": (0.75, 1.10), "slope_frac": (0.55, 0.80),
        "drive_slow": (0.65, 1.10), "drive_tone": (0.20, 0.34), "drive_broad": (0.14, 0.24), "drive_trans": (0.75, 1.35),
        "drift_amp": (0.70, 1.25), "sigma_p": (0.015, 0.019), "sigma_w": (0.0038, 0.0055),
    },
]


def _smooth_band_noise(rng: np.random.Generator, n: int, fs: float, lo: float, hi: float) -> np.ndarray:
    w = rng.standard_normal(n)
    sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, w)
    s = np.std(y)
    return y / s if s > 1e-12 else y


def _make_preload(rng: np.random.Generator, t500: np.ndarray, T: int, spec: dict) -> np.ndarray:
    lo, hi = spec["p_range"]
    mid = 0.5 * (lo + hi)
    span = 0.5 * (hi - lo)
    p = np.full_like(t500, mid)

    # Smooth baseline wander
    n_harm = 3
    for k in range(n_harm):
        f = rng.uniform(0.003, 0.025)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        p += (0.22 * span / n_harm) * np.sin(2.0 * np.pi * f * t500 + ph)

    # Smooth posture transitions (tanh ramps)
    n_steps = min(int(spec["p_steps"]), max(1, T // 30))
    if n_steps > 0:
        margin_p = min(18.0, 0.18 * T)
        centers = np.sort(rng.uniform(margin_p, T - margin_p, size=n_steps))
        # Ensure steps aren't piled on top of each other
        min_gap = min(14.0, (T - 2 * margin_p) / max(n_steps, 1) * 0.5)
        for i in range(1, n_steps):
            if centers[i] - centers[i - 1] < min_gap:
                centers[i] = min(T - margin_p * 0.7, centers[i - 1] + min_gap)
        levels = rng.uniform(lo, hi, size=n_steps + 1)
        if spec["p_saturate"]:
            # Push several plateaus slightly past [lo, hi] then saturate cleanly onto [0.5, 1.5]
            for i in range(len(levels)):
                if i % 2 == 0:
                    levels[i] = lo - rng.uniform(0.04, 0.14)
                else:
                    levels[i] = hi + rng.uniform(0.04, 0.14)
            if rng.random() < 0.5:
                levels = levels[::-1]
        step_traj = np.full_like(t500, levels[0])
        for i, c in enumerate(centers):
            tau = rng.uniform(0.75, 2.2) if spec["p_saturate"] else rng.uniform(1.0, 2.8)
            w = 0.5 * (1.0 + np.tanh((t500 - c) / tau))
            step_traj += (levels[i + 1] - levels[i]) * w
        p = 0.85 * step_traj + 0.15 * p

    if spec["p_saturate"]:
        # Genuine settling / saturation onto [0.5, 1.5] between 4 Hz observations
        p = np.clip(p, 0.5, 1.5)
    else:
        p = np.clip(p, max(0.5, lo), min(1.5, hi))
    return p


def _make_respiration(rng: np.random.Generator, t50: np.ndarray, t500: np.ndarray, t4: np.ndarray, T: int, spec: dict):
    f_lo, f_hi = spec["f_resp"]
    f0 = rng.uniform(f_lo + 0.005, f_hi - 0.005)
    f_mod_amp = min(0.025, 0.4 * (f_hi - f_lo))
    f_inst = f0 + f_mod_amp * (
        0.65 * np.sin(2.0 * np.pi * rng.uniform(0.004, 0.014) * t50 + rng.uniform(0, 2 * np.pi))
        + 0.35 * np.sin(2.0 * np.pi * rng.uniform(0.014, 0.030) * t50 + rng.uniform(0, 2 * np.pi))
    )
    f_inst = np.clip(f_inst, 0.112, 0.348)
    phase = rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(f_inst) / 50.0

    # Smooth baseline amplitude envelope + attenuation episodes + recovery overshoot
    env = 1.0 + 0.10 * np.sin(2.0 * np.pi * rng.uniform(0.004, 0.012) * t50 + rng.uniform(0, 2 * np.pi))
    n_ep = int(rng.integers(spec["n_ep"][0], spec["n_ep"][1] + 1))
    if T < 150:
        n_ep = min(n_ep, max(1, T // 60))
    ep_centers = []
    ep_ends = []
    if n_ep > 0:
        margin = min(28.0, 0.2 * T)
        usable = max(12.0, T - 2 * margin)
        slot = usable / n_ep
        for i in range(n_ep):
            c = margin + (i + 0.5) * slot + rng.uniform(-0.18 * slot, 0.18 * slot)
            dur_hi = min(32.0, 0.55 * slot)
            dur_lo = min(14.0, 0.55 * dur_hi)
            dur = rng.uniform(dur_lo, max(dur_lo + 0.5, dur_hi))
            depth = rng.uniform(spec["ep_depth"][0], spec["ep_depth"][1])
            rise = rng.uniform(4.2, 6.2) if f_lo < 0.14 else rng.uniform(2.8, 4.6)
            s0 = c - 0.5 * dur
            s1 = c + 0.5 * dur
            gate = 0.5 * (1.0 + np.tanh((t50 - s0) / rise)) * 0.5 * (1.0 - np.tanh((t50 - s1) / rise))
            env = env * (1.0 - (1.0 - depth) * gate)
            # Recovery hyperpnea after episode
            rec_gain = rng.uniform(0.18, 0.36)
            rec_c = s1 + rng.uniform(5.0, 8.5)
            rec_w = rng.uniform(5.5, 8.5) if f_lo < 0.14 else rng.uniform(4.0, 6.8)
            env = env + rec_gain * np.exp(-0.5 * ((t50 - rec_c) / rec_w) ** 2)
            ep_centers.append(c)
            ep_ends.append(s1)

    h2_base = rng.uniform(spec["h2"][0], spec["h2"][1])
    h2 = h2_base * (1.0 + 0.18 * np.sin(2.0 * np.pi * rng.uniform(0.005, 0.018) * t50 + rng.uniform(0, 2 * np.pi)))
    psi2 = rng.uniform(-np.pi, np.pi)

    vol_raw = env * (np.sin(phase) + h2 * np.sin(2.0 * phase + psi2))

    # Scale volume so peak flow is physically realistic (~0.7-1.2 FU)
    d_tmp = np.empty_like(vol_raw)
    d_tmp[1:-1] = (vol_raw[2:] - vol_raw[:-2]) * 25.0
    d_tmp[0] = (vol_raw[1] - vol_raw[0]) * 50.0
    d_tmp[-1] = (vol_raw[-1] - vol_raw[-2]) * 50.0
    flow_tmp = d_tmp / 1.5
    rms_target = rng.uniform(0.42, 0.68)
    scale = rms_target / max(np.std(flow_tmp), 1e-6)
    vol50 = vol_raw * scale

    # Exact CONTRACT.md centered 2-pt difference with 1st-order one-sided endpoints
    dvol50 = np.empty_like(vol50)
    dvol50[1:-1] = (vol50[2:] - vol50[:-2]) * 25.0
    dvol50[0] = (vol50[1] - vol50[0]) * 50.0
    dvol50[-1] = (vol50[-1] - vol50[-2]) * 50.0
    flow50 = dvol50 / 1.5

    ref_flow = flow50[::25].copy()
    flow500 = np.interp(t500, t50, flow50)  # linear interp with final-value hold

    vol4 = np.interp(t4, t50, vol50)
    ref_vol = (vol4 - np.mean(vol4)) / np.std(vol4, ddof=0)

    return vol50, flow50, flow500, ref_flow, ref_vol, phase, ep_ends


def _make_cardiac(
    rng: np.random.Generator,
    t50: np.ndarray,
    t500: np.ndarray,
    t4: np.ndarray,
    T: int,
    vol50: np.ndarray,
    resp_phase50: np.ndarray,
    ep_ends: list[float],
    spec: dict,
):
    hr0 = rng.uniform(spec["hr_base"][0], spec["hr_base"][1])
    rsa = rng.uniform(spec["hr_rsa"][0], spec["hr_rsa"][1])
    hr_drift = (
        rng.uniform(1.5, 4.5) * np.sin(2.0 * np.pi * rng.uniform(0.003, 0.011) * t50 + rng.uniform(0, 2 * np.pi))
        + rng.uniform(0.8, 2.5) * np.sin(2.0 * np.pi * rng.uniform(0.011, 0.025) * t50 + rng.uniform(0, 2 * np.pi))
    )
    hr_prof = hr0 + hr_drift + rsa * np.sin(resp_phase50 + rng.uniform(-0.5, 0.5))

    # Post-apnea / transient HR acceleration surges
    for s1 in ep_ends:
        surge_amp = rng.uniform(spec["hr_surge"][0], spec["hr_surge"][1])
        surge_c = s1 + rng.uniform(2.5, 7.0)
        surge_w = rng.uniform(3.0, 6.5)
        hr_prof += surge_amp * np.exp(-0.5 * ((t50 - surge_c) / surge_w) ** 2)
    # Optional extra spontaneous arousal acceleration
    if rng.random() < 0.5:
        sc = rng.uniform(0.2 * T, 0.8 * T)
        hr_prof += rng.uniform(5.0, 12.0) * np.exp(-0.5 * ((t50 - sc) / rng.uniform(2.5, 5.0)) ** 2)
    hr_prof = np.clip(hr_prof, 38.0, 148.0)

    # Generate continuous J-center timestamps strictly in (0, T)
    jitter_sd = rng.uniform(spec["hr_jitter"][0], spec["hr_jitter"][1])
    j_times = []
    t_cur = rng.uniform(0.28, 0.85)
    while t_cur < T - 0.20:
        j_times.append(t_cur)
        hr_now = float(np.interp(t_cur, t50, hr_prof))
        rr = 60.0 / hr_now + rng.normal(0.0, jitter_sd)
        rr = float(np.clip(rr, 60.0 / 160.0, 60.0 / 35.0))
        t_cur += rr
    j_times = np.asarray(j_times, dtype=np.float64)

    # Reference HR at 4 Hz: exact CONTRACT.md rule
    knots_t = j_times[1:]
    knots_rr = np.diff(j_times)
    rr4 = np.interp(t4, knots_t, knots_rr)
    ref_hr = 60.0 / rr4

    # Construct beat-by-beat BCG complexes (I, J, K, delayed reflection) on t500
    cardiac500 = np.zeros_like(t500)
    vol_norm50 = vol50 / max(np.std(vol50), 1e-6)

    aj_base = rng.uniform(spec["j_amp"][0], spec["j_amp"][1])
    sj_base = rng.uniform(spec["j_sigma"][0], spec["j_sigma"][1])
    ai_rat = rng.uniform(0.28, 0.48)
    ak_rat = rng.uniform(0.32, 0.56)
    ar_rat = rng.uniform(0.14, 0.26)
    di_base = rng.uniform(0.050, 0.064)
    dk_base = rng.uniform(0.058, 0.076)
    dr_base = rng.uniform(0.130, 0.175)
    si_base = rng.uniform(0.015, 0.022)
    sk_base = rng.uniform(0.017, 0.024)
    sr_base = rng.uniform(0.024, 0.034)
    mmod = float(spec["morph_mod"])

    f_slow1 = rng.uniform(0.004, 0.014)
    ph_slow1 = rng.uniform(0, 2 * np.pi)
    f_slow2 = rng.uniform(0.005, 0.016)
    ph_slow2 = rng.uniform(0, 2 * np.pi)

    n500 = len(t500)
    for tj in j_times:
        v_at = float(np.clip(np.interp(tj, t50, vol_norm50), -2.5, 2.5))
        s1 = np.sin(2.0 * np.pi * f_slow1 * tj + ph_slow1)
        s2 = np.sin(2.0 * np.pi * f_slow2 * tj + ph_slow2)

        aj = aj_base * (1.0 + 0.45 * mmod * v_at + 0.35 * mmod * s1)
        aj = max(0.28, aj)
        sj = float(np.clip(sj_base * (1.0 + 0.08 * mmod * s2), 0.0122, 0.0218))

        ai = aj * ai_rat * (1.0 + 0.25 * mmod * s2 - 0.12 * mmod * v_at)
        ak = aj * ak_rat * (1.0 - 0.20 * mmod * s2 + 0.15 * mmod * v_at)
        ar = aj * ar_rat * (1.0 + 0.25 * mmod * s1)

        di = di_base * (1.0 + 0.05 * mmod * s1)
        dk = dk_base * (1.0 - 0.05 * mmod * s2)
        dr = dr_base * (1.0 + 0.06 * mmod * s2)

        i0 = max(0, int((tj - 0.20) * 500))
        i1 = min(n500, int((tj + 0.34) * 500) + 1)
        dt = t500[i0:i1] - tj
        beat = (
            aj * np.exp(-0.5 * (dt / sj) ** 2)
            - ai * np.exp(-0.5 * ((dt + di) / si_base) ** 2)
            - ak * np.exp(-0.5 * ((dt - dk) / sk_base) ** 2)
            + ar * np.exp(-0.5 * ((dt - dr) / sr_base) ** 2)
        )
        cardiac500[i0:i1] += beat

    ref_cardiac = resample_poly(cardiac500, 1, 10, padtype="constant", cval=0.0)
    return cardiac500, ref_cardiac, ref_hr, j_times


def _make_snore(rng: np.random.Generator, t500: np.ndarray, flow500: np.ndarray, spec: dict):
    # Strictly inspiratory gate (flow500 > threshold -> smooth positive gate, 0 during expiration & apnea)
    f_std = max(np.std(flow500), 1e-6)
    thresh = rng.uniform(0.20, 0.38) * f_std
    raw_gate = np.maximum(0.0, flow500 - thresh)
    if np.max(raw_gate) > 1e-6:
        raw_gate = raw_gate / np.max(raw_gate)
    # Smooth power shaping preserves exact zeros on quiet intervals
    gate = np.power(raw_gate, rng.uniform(1.15, 1.65))

    # Breath-group modulation so some breaths are quiet and others snore strongly
    mod_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * rng.uniform(0.006, 0.022) * t500 + rng.uniform(0, 2 * np.pi))
    mod_env *= 0.5 + 0.5 * np.sin(2.0 * np.pi * rng.uniform(0.015, 0.040) * t500 + rng.uniform(0, 2 * np.pi))
    cut = 1.0 - float(spec["snore_prob"])
    mod_gate = np.maximum(0.0, (mod_env - cut) / max(1.0 - cut, 0.1))
    gate = gate * np.sqrt(mod_gate)

    # Carrier + overtones (35-190 Hz) + broadband turbulent component (35-190 Hz)
    f_c0 = rng.uniform(42.0, 82.0)
    f_c = f_c0 * (1.0 + 0.10 * np.sin(2.0 * np.pi * rng.uniform(0.04, 0.18) * t500 + rng.uniform(0, 2 * np.pi)))
    ph_c = rng.uniform(0, 2 * np.pi) + 2.0 * np.pi * np.cumsum(f_c) / 500.0

    sig = np.sin(ph_c)
    if 2.0 * np.max(f_c) < 192.0:
        sig += rng.uniform(0.30, 0.65) * np.sin(2.0 * ph_c + rng.uniform(0, 2 * np.pi))
    if 3.0 * np.max(f_c) < 194.0:
        sig += rng.uniform(0.12, 0.35) * np.sin(3.0 * ph_c + rng.uniform(0, 2 * np.pi))

    broad = _smooth_band_noise(rng, len(t500), 500.0, 36.0, 188.0)
    sig = sig + rng.uniform(0.35, 0.85) * broad

    snore500 = gate * sig
    cur_rms = float(np.sqrt(np.mean(snore500 ** 2)))
    target_rms = rng.uniform(spec["snore_rms"][0], spec["snore_rms"][1])
    if cur_rms > 1e-8:
        snore500 = snore500 * (target_rms / cur_rms)

    # Guarantee peak strictly inside [-2.5, 2.5]
    pk = float(np.max(np.abs(snore500)))
    if pk > 2.2:
        snore500 = snore500 * (2.2 / pk)

    ref_snore = resample_poly(snore500, 4, 5, padtype="constant", cval=0.0)
    return snore500, ref_snore


def _make_bed_drive_and_transmission(
    rng: np.random.Generator, t500: np.ndarray, T: int, p500: np.ndarray, spec: dict
):
    n = len(t500)
    d = np.zeros(n, dtype=np.float64)

    # 1. Slow movement overlapping respiration (0.07 - 0.42 Hz)
    slow_amp = rng.uniform(spec["drive_slow"][0], spec["drive_slow"][1])
    n_slow = 4
    slow = np.zeros(n, dtype=np.float64)
    for _ in range(n_slow):
        f = rng.uniform(0.07, 0.42)
        ph = rng.uniform(0, 2 * np.pi)
        env = 0.6 + 0.4 * np.sin(2.0 * np.pi * rng.uniform(0.005, 0.025) * t500 + rng.uniform(0, 2 * np.pi))
        slow += env * np.sin(2.0 * np.pi * f * t500 + ph)
    slow *= slow_amp / max(np.std(slow), 1e-6)
    d += slow

    # 2. Mechanical tones in cardiac (2-22 Hz) and snore (38-180 Hz) bands
    tone_amp = rng.uniform(spec["drive_tone"][0], spec["drive_tone"][1])
    tones = np.zeros(n, dtype=np.float64)
    for f_band in [(2.0, 10.0), (10.0, 22.0), (40.0, 105.0), (110.0, 180.0)]:
        f0 = rng.uniform(f_band[0], f_band[1])
        fm = 0.015 * f0 * np.sin(2.0 * np.pi * rng.uniform(0.01, 0.06) * t500 + rng.uniform(0, 2 * np.pi))
        ph = rng.uniform(0, 2 * np.pi) + 2.0 * np.pi * np.cumsum(f0 + fm) / 500.0
        amp_mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.008, 0.03) * t500 + rng.uniform(0, 2 * np.pi))
        tones += amp_mod * np.sin(ph)
    tones *= tone_amp / max(np.std(tones), 1e-6)
    d += tones

    # 3. Broad excitation (0.3 - 215 Hz)
    broad_amp = rng.uniform(spec["drive_broad"][0], spec["drive_broad"][1])
    broad = _smooth_band_noise(rng, n, 500.0, 0.3, 215.0) * broad_amp
    d += broad

    # 4. Intermittent transients (damped bursts)
    trans_amp = rng.uniform(spec["drive_trans"][0], spec["drive_trans"][1])
    n_trans = int(rng.integers(5, 14))
    for _ in range(n_trans):
        tc = rng.uniform(6.0, T - 6.0)
        decay = rng.uniform(0.04, 0.24)
        f_ring = rng.uniform(3.0, 140.0)
        amp = trans_amp * rng.uniform(0.45, 1.0) * rng.choice([-1.0, 1.0])
        i0 = max(0, int(tc * 500))
        i1 = min(n, int((tc + 6.0 * decay) * 500))
        dt = t500[i0:i1] - tc
        d[i0:i1] += amp * np.exp(-dt / decay) * np.sin(2.0 * np.pi * f_ring * dt + rng.uniform(0, 2 * np.pi))

    # Sparse causal affine transmission: delays in 0..20 inclusive
    n_taps = int(rng.integers(spec["n_taps"][0], spec["n_taps"][1] + 1))
    delay_hi = int(spec["tap_delay_hi"])
    if delay_hi >= 18 and n_taps >= 4:
        # Ensure coverage of low (0..2), mid, and high (14..20) delays
        low_d = int(rng.integers(0, 3))
        hi_d = int(rng.integers(14, delay_hi + 1))
        pool = [k for k in range(0, delay_hi + 1) if k not in (low_d, hi_d)]
        rest = rng.choice(pool, size=n_taps - 2, replace=False).tolist()
        delays = sorted([low_d, hi_d] + rest)
    else:
        delays = sorted(rng.choice(np.arange(0, delay_hi + 1), size=n_taps, replace=False).tolist())

    # Random mixed-sign intercepts and slopes
    slope_frac = rng.uniform(spec["slope_frac"][0], spec["slope_frac"][1])
    a_raw = rng.standard_normal(n_taps)
    b_raw = rng.standard_normal(n_taps)
    # Normalize relative intercept vs slope contribution at p=1
    a_raw /= max(np.linalg.norm(a_raw), 1e-6)
    b_raw /= max(np.linalg.norm(b_raw), 1e-6)
    a_vec = np.sqrt(1.0 - slope_frac ** 2) * a_raw
    b_vec = slope_frac * b_raw
    # Scale so RMS effective tap norm over record p500 matches target tap_norm
    p_mean = float(np.mean(p500))
    p_var = float(np.var(p500))
    eff_norm = float(np.sqrt(np.sum((a_vec + b_vec * p_mean) ** 2 + (b_vec ** 2) * p_var)))
    target_norm = rng.uniform(spec["tap_norm"][0], spec["tap_norm"][1])
    scale = target_norm / max(eff_norm, 1e-6)
    a_vec *= scale
    b_vec *= scale

    v = np.zeros(n, dtype=np.float64)
    for tau, a_t, b_t in zip(delays, a_vec, b_vec):
        d_shift = d if tau == 0 else np.concatenate([np.zeros(tau, dtype=np.float64), d[:-tau]])
        v += (a_t + b_t * p500) * d_shift

    sigma_w = rng.uniform(spec["sigma_w"][0], spec["sigma_w"][1])
    witness = (d + rng.normal(0.0, sigma_w, size=n)).astype(np.float32)
    return v, witness, sigma_w, delays


def _make_drift(rng: np.random.Generator, t500: np.ndarray, spec: dict) -> np.ndarray:
    amp = rng.uniform(spec["drift_amp"][0], spec["drift_amp"][1])
    drift = np.full_like(t500, rng.uniform(-0.35, 0.35) * amp)
    n_comp = 5
    # Strictly below 0.06 Hz (use [0.002, 0.052] Hz)
    freqs = np.linspace(0.003, 0.048, n_comp) + rng.uniform(-0.001, 0.004, size=n_comp)
    freqs = np.clip(freqs, 0.002, 0.053)
    comp = np.zeros_like(t500)
    for f in freqs:
        comp += rng.uniform(0.4, 1.0) * np.sin(2.0 * np.pi * f * t500 + rng.uniform(0, 2 * np.pi))
    comp *= amp / max(np.std(comp), 1e-6)
    return drift + comp


def generate_record(regime_idx: int, rec_idx: int, T: int = 300, seed_offset: int = 0) -> dict:
    """Deterministically generate one synthetic bench record adhering strictly to CONTRACT.md."""
    spec = REGIME_SPECS[regime_idx]
    seed = MASTER_SEED + seed_offset + regime_idx * 10007 + rec_idx * 101
    rng = np.random.Generator(np.random.PCG64(seed))

    t500 = np.arange(500 * T, dtype=np.float64) / 500.0
    t50 = np.arange(50 * T, dtype=np.float64) / 50.0
    t4 = np.arange(4 * T, dtype=np.float64) / 4.0

    p500 = _make_preload(rng, t500, T, spec)
    preload = p500[::125].astype(np.float32)

    vol50, flow50, flow500, ref_flow, ref_vol, resp_phase50, ep_ends = _make_respiration(
        rng, t50, t500, t4, T, spec
    )
    cardiac500, ref_cardiac, ref_hr, j_times = _make_cardiac(
        rng, t50, t500, t4, T, vol50, resp_phase50, ep_ends, spec
    )
    snore500, ref_snore = _make_snore(rng, t500, flow500, spec)

    v, witness, sigma_w, delays = _make_bed_drive_and_transmission(rng, t500, T, p500, spec)
    drift = _make_drift(rng, t500, spec)
    sigma_p = rng.uniform(spec["sigma_p"][0], spec["sigma_p"][1])
    e_p = rng.normal(0.0, sigma_p, size=len(t500))

    pad = (p500 * (flow500 + cardiac500 + snore500) + v + drift + e_p).astype(np.float32)

    return {
        "regime_id": spec["id"],
        "regime_idx": regime_idx,
        "rec_idx": rec_idx,
        "T": T,
        "pad": pad,
        "witness": witness,
        "preload": preload,
        "ref_flow": ref_flow,        # float64, 2*T
        "ref_cardiac": ref_cardiac,  # float64, 50*T
        "ref_snore": ref_snore,      # float64, 400*T
        "ref_hr": ref_hr,            # float64, 4*T
        "ref_vol": ref_vol,          # float64, 4*T
        "meta": {
            "sigma_p": float(sigma_p),
            "sigma_w": float(sigma_w),
            "p_min": float(p500.min()),
            "p_max": float(p500.max()),
            "n_beats": int(len(j_times)),
            "delays": delays,
        },
    }
