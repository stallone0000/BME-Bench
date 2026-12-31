"""Deterministic hidden 12-regime adversarial surgical-kinematics workload generator."""
import numpy as np
import ref_ops

REGIME_NAMES = [
    "R01_nominal_manipulation",
    "R02_rapid_transport",
    "R03_fine_jaw_closure",
    "R04_jaw_label_swaps",
    "R05_single_cam_displacement",
    "R06_isolated_burst_outliers",
    "R07_complete_optical_outage",
    "R08_monocular_partial_views",
    "R09_occluded_jaws_and_shaft",
    "R10_encoder_persistent_jumps",
    "R11_high_drift_and_large_lag",
    "R12_combined_adversarial_stress",
]

CLIPS_PER_REGIME = 48
CLIP_LEN = 76
MASTER_SEED = 2026123109

# Calibrated scales strictly consistent with CONTRACT.md guidance
_SIG_SCALE = 1.50
_DRIFT_SCALE = 0.72
_READ_SCALE = 0.62


def _smooth_signal(rng, n_full, base_amp, n_modes=4, freq_range=(0.25, 1.3), n_bumps=2, bump_amp=0.28):
    t = np.linspace(0.0, 1.0, n_full)
    y = np.zeros(n_full, dtype=np.float64)
    y += rng.uniform(-0.35, 0.35) * base_amp * (t - 0.5)
    y += rng.uniform(-0.25, 0.25) * base_amp * ((t - 0.5) ** 2 - 1.0 / 12.0)
    for _ in range(n_modes):
        freq = rng.uniform(freq_range[0], freq_range[1])
        phase = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.uniform(0.18, 0.55) * base_amp / np.sqrt(n_modes)
        tc = rng.uniform(0.1, 0.9)
        w = rng.uniform(0.22, 0.65)
        env = 0.45 + 0.55 * np.exp(-0.5 * ((t - tc) / w) ** 2)
        y += amp * env * np.sin(2.0 * np.pi * freq * t + phase)
    for _ in range(n_bumps):
        tc = rng.uniform(0.12, 0.88)
        w = rng.uniform(0.045, 0.11)
        amp = rng.uniform(-1.0, 1.0) * bump_amp * base_amp
        if rng.random() < 0.5:
            y += amp * np.exp(-0.5 * ((t - tc) / w) ** 2)
        else:
            y += amp * np.tanh((t - tc) / w)
    return y


def _generate_trajectory(rng, T, regime):
    """Generate smooth nonstationary trajectory on [-6, T+5] (length T+12)."""
    n_full = T + 12
    rapid = regime in ("R02_rapid_transport", "R12_combined_adversarial_stress")
    fine_jaw = regime in ("R03_fine_jaw_closure", "R04_jaw_label_swaps", "R09_occluded_jaws_and_shaft")

    speed_mult = 1.45 if rapid else 1.0
    freq_hi = 1.8 if rapid else 1.15
    n_bumps = 3 if rapid else 2

    q = np.zeros((n_full, 9), dtype=np.float64)
    cx = rng.uniform(-10.0, 10.0)
    cy = rng.uniform(-8.0, 8.0)
    cz = rng.uniform(78.0, 104.0)

    ax = rng.uniform(9.0, 17.0) * speed_mult
    ay = rng.uniform(7.0, 14.0) * speed_mult
    az = rng.uniform(8.0, 15.0) * speed_mult

    q[:, 0] = cx + _smooth_signal(rng, n_full, ax, 4, (0.25, freq_hi), n_bumps, 0.28)
    q[:, 1] = cy + _smooth_signal(rng, n_full, ay, 4, (0.25, freq_hi), n_bumps, 0.28)
    q[:, 2] = cz + _smooth_signal(rng, n_full, az, 4, (0.20, freq_hi * 0.9), n_bumps, 0.25)

    q[:, 0] = 33.0 * np.tanh(q[:, 0] / 36.0)
    q[:, 1] = 27.0 * np.tanh(q[:, 1] / 30.0)
    q[:, 2] = 90.0 + 27.0 * np.tanh((q[:, 2] - 90.0) / 29.0)

    r0 = rng.normal(0.0, 0.55, size=3)
    if np.linalg.norm(r0) > 1.2:
        r0 *= 1.2 / np.linalg.norm(r0)
    ramp = rng.uniform(0.35, 0.65) * (1.2 if rapid else 1.0)
    for k in range(3):
        q[:, 3 + k] = r0[k] + _smooth_signal(rng, n_full, ramp, 3, (0.20, freq_hi * 0.85), n_bumps, 0.22)
    rnorm = np.linalg.norm(q[:, 3:6], axis=1, keepdims=True)
    scale = np.where(rnorm > 1e-9, (2.15 * np.tanh(rnorm / 2.25)) / np.maximum(rnorm, 1e-9), 1.0)
    q[:, 3:6] *= scale

    a0 = rng.uniform(-0.45, 0.45)
    q[:, 6] = a0 + _smooth_signal(rng, n_full, rng.uniform(0.35, 0.65), 3, (0.22, 1.15), 2, 0.25)
    q[:, 6] = 1.05 * np.tanh(q[:, 6] / 1.1)

    jaw_freq = (0.35, 1.7) if fine_jaw else (0.25, 1.15)
    common = _smooth_signal(rng, n_full, rng.uniform(0.24, 0.40), 3, jaw_freq, 3 if fine_jaw else 2, 0.32)
    tc_close = rng.uniform(0.2, 0.8)
    w_close = rng.uniform(0.05, 0.12)
    common -= rng.uniform(0.12, 0.30) * np.exp(-0.5 * ((np.linspace(0, 1, n_full) - tc_close) / w_close) ** 2)
    diff_l = _smooth_signal(rng, n_full, rng.uniform(0.08, 0.20), 3, jaw_freq, 2, 0.25)
    diff_r = _smooth_signal(rng, n_full, rng.uniform(0.08, 0.20), 3, jaw_freq, 2, 0.25)
    base_l = rng.uniform(0.22, 0.48)
    base_r = rng.uniform(0.22, 0.48)
    raw_l = base_l + common + diff_l
    raw_r = base_r + common + diff_r
    q[:, 7] = 0.015 + 0.76 * (0.5 * (1.0 + np.tanh((raw_l - 0.38) / 0.35)))
    q[:, 8] = 0.015 + 0.76 * (0.5 * (1.0 + np.tanh((raw_r - 0.38) / 0.35)))
    return q


def _choose_intervals(rng, T, count, min_len, max_len, margin=0):
    intervals = []
    for _ in range(count):
        length = int(rng.integers(min_len, max_len + 1))
        lo = margin
        hi = max(lo + 1, T - margin - length + 1)
        start = int(rng.integers(lo, hi))
        intervals.append((start, min(T, start + length)))
    return intervals


def generate_clip(rng, regime, T=CLIP_LEN):
    """Generate one independent clip (Q, pixels, enc, f, baseline, sigma, meta)."""
    for _ in range(30):
        q_full = _generate_trajectory(rng, T, regime)
        Q = q_full[6 : 6 + T].copy()
        ok_b, _ = ref_ops.check_state_array(Q, T)
        if not ok_b:
            continue
        if regime == "R11_high_drift_and_large_lag":
            f = float(rng.uniform(505.0, 585.0))
            baseline = float(rng.uniform(5.3, 6.3))
            sigma = float(rng.uniform(0.62, 0.82) * _SIG_SCALE)
        elif regime == "R12_combined_adversarial_stress":
            f = float(rng.uniform(510.0, 610.0))
            baseline = float(rng.uniform(5.5, 6.6))
            sigma = float(rng.uniform(0.55, 0.74) * _SIG_SCALE)
        else:
            f = float(rng.uniform(510.0, 630.0))
            baseline = float(rng.uniform(5.5, 7.0))
            sigma = float(rng.uniform(0.50, 0.74) * _SIG_SCALE)

        ok_fg = True
        for _, sem, _ in ref_ops.fields(Q, f):
            if not np.any(sem > 0):
                ok_fg = False
                break
        if ok_fg:
            break
    else:
        raise RuntimeError(f"Failed to synthesize visible trajectory for {regime}")

    uv_clean = ref_ops.stereo(Q, f, baseline)
    pixels = uv_clean + rng.normal(0.0, sigma, size=uv_clean.shape)

    # 1. Base random dropouts
    base_drop = 0.03 if regime == "R01_nominal_manipulation" else 0.05
    if regime == "R06_isolated_burst_outliers":
        base_drop = 0.08
    drop_mask = rng.random((T, 2, 9)) < base_drop

    # 2. Isolated false detections
    outlier_rate = 0.015
    if regime == "R06_isolated_burst_outliers":
        outlier_rate = 0.09
    elif regime == "R12_combined_adversarial_stress":
        outlier_rate = 0.04
    elif regime in ("R02_rapid_transport", "R03_fine_jaw_closure", "R11_high_drift_and_large_lag"):
        outlier_rate = 0.02
    out_mask = (rng.random((T, 2, 9)) < outlier_rate) & (~drop_mask)
    if np.any(out_mask):
        n_out = int(out_mask.sum())
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_out)
        rad = rng.uniform(10.0, 55.0, size=n_out)
        pixels[out_mask, 0] += rad * np.cos(ang)
        pixels[out_mask, 1] += rad * np.sin(ang)

    # 3. Sustained displacement of a marker in ONE camera
    if regime in ("R05_single_cam_displacement", "R12_combined_adversarial_stress"):
        n_disp = int(rng.integers(2, 4)) if regime == "R05_single_cam_displacement" else 1
        for (s, e) in _choose_intervals(rng, T, n_disp, 10, 24):
            cam = int(rng.integers(0, 2))
            mk = int(rng.integers(0, 9))
            if rng.random() < 0.5:
                du = rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 20.0)
                dv = rng.uniform(-2.0, 2.0)
            else:
                ang = rng.uniform(0.0, 2.0 * np.pi)
                rad = rng.uniform(7.0, 22.0)
                du, dv = rad * np.cos(ang), rad * np.sin(ang)
            pixels[s:e, cam, mk, 0] += du
            pixels[s:e, cam, mk, 1] += dv

    # 4. Complete optical outages
    if regime == "R07_complete_optical_outage":
        n_outage = int(rng.integers(1, 3))
        for (s, e) in _choose_intervals(rng, T, n_outage, 6, 12, margin=2):
            drop_mask[s:e, :, :] = True
    elif regime == "R12_combined_adversarial_stress":
        for (s, e) in _choose_intervals(rng, T, 1, 5, 9, margin=2):
            drop_mask[s:e, :, :] = True

    # 5. Monocular / partial views
    if regime == "R08_monocular_partial_views":
        for (s, e) in _choose_intervals(rng, T, int(rng.integers(1, 3)), 10, 22):
            cam = int(rng.integers(0, 2))
            drop_mask[s:e, cam, :] = True
        drop_mask |= rng.random((T, 2, 9)) < 0.14
    elif regime == "R12_combined_adversarial_stress":
        for (s, e) in _choose_intervals(rng, T, 1, 6, 12):
            cam = int(rng.integers(0, 2))
            drop_mask[s:e, cam, :] = True

    # 6. Occluded jaws (and shaft)
    if regime == "R09_occluded_jaws_and_shaft":
        for (s, e) in _choose_intervals(rng, T, int(rng.integers(1, 3)), 12, 24):
            drop_mask[s:e, :, 3] = True
            drop_mask[s:e, :, 4] = True
        if rng.random() < 0.7:
            for (s, e) in _choose_intervals(rng, T, 1, 10, 20):
                drop_mask[s:e, :, 0] = True
    elif regime == "R12_combined_adversarial_stress":
        for (s, e) in _choose_intervals(rng, T, 1, 8, 15):
            drop_mask[s:e, :, 3] = True
            drop_mask[s:e, :, 4] = True

    pixels[drop_mask, :] = np.nan

    # 7. Label swaps between markers 3 and 4 in BOTH views (including visibility)
    if regime == "R04_jaw_label_swaps":
        # Sustained swap covering most of the clip so mere outlier-rejection cannot bridge jaw calibration
        for (s, e) in _choose_intervals(rng, T, 1, 50, 66):
            tmp = pixels[s:e, :, 3, :].copy()
            pixels[s:e, :, 3, :] = pixels[s:e, :, 4, :]
            pixels[s:e, :, 4, :] = tmp
    elif regime == "R12_combined_adversarial_stress":
        for (s, e) in _choose_intervals(rng, T, 1, 18, 34):
            tmp = pixels[s:e, :, 3, :].copy()
            pixels[s:e, :, 3, :] = pixels[s:e, :, 4, :]
            pixels[s:e, :, 4, :] = tmp
    elif regime == "R03_fine_jaw_closure" and rng.random() < 0.35:
        for (s, e) in _choose_intervals(rng, T, 1, 8, 18):
            tmp = pixels[s:e, :, 3, :].copy()
            pixels[s:e, :, 3, :] = pixels[s:e, :, 4, :]
            pixels[s:e, :, 4, :] = tmp

    # Encoder telemetry with constant integer lag L in [-3, 3]
    if regime == "R11_high_drift_and_large_lag":
        L = int(rng.choice([-3, -2, 2, 3]))
    elif regime in ("R02_rapid_transport", "R12_combined_adversarial_stress"):
        L = int(rng.choice([-3, -2, -1, 1, 2, 3]))
    else:
        L = int(rng.integers(-3, 4))

    start_idx = 3 - L
    enc_true = q_full[start_idx : start_idx + T + 6].copy()

    drift_mult = 1.25 if regime == "R11_high_drift_and_large_lag" else (1.10 if regime == "R12_combined_adversarial_stress" else 1.0)
    bias_mult = 1.5 if regime == "R11_high_drift_and_large_lag" else 1.0

    bias = np.zeros(9, dtype=np.float64)
    bias[:3] = rng.normal(0.0, 1.5 * bias_mult, size=3)
    bias[3:6] = rng.normal(0.0, 0.032 * bias_mult, size=3)
    bias[6:] = rng.normal(0.0, 0.028 * bias_mult, size=3)

    drift_std = np.array(
        [0.022, 0.022, 0.026, 0.0015, 0.0015, 0.0015, 0.0020, 0.0018, 0.0018],
        dtype=np.float64,
    ) * drift_mult * _DRIFT_SCALE
    drift_steps = rng.normal(0.0, drift_std, size=(T + 6, 9))
    drift_steps[0] = 0.0
    drift = np.cumsum(drift_steps, axis=0)

    read_std = np.array(
        [0.005, 0.005, 0.006, 0.00035, 0.00035, 0.00035, 0.00045, 0.0004, 0.0004],
        dtype=np.float64,
    ) * _READ_SCALE
    read_noise = rng.normal(0.0, read_std, size=(T + 6, 9))

    jumps = np.zeros((T + 6, 9), dtype=np.float64)
    if regime == "R10_encoder_persistent_jumps":
        n_jumps = int(rng.integers(2, 5))
    elif regime in ("R04_jaw_label_swaps", "R12_combined_adversarial_stress"):
        n_jumps = int(rng.integers(1, 3))
    elif regime in ("R01_nominal_manipulation", "R02_rapid_transport", "R03_fine_jaw_closure"):
        n_jumps = int(rng.integers(0, 2))
    else:
        n_jumps = 1 if rng.random() < 0.45 else 0

    if n_jumps > 0:
        cand = np.arange(8, T - 2)
        jump_times = sorted(rng.choice(cand, size=min(n_jumps, len(cand)), replace=False))
        for jt in jump_times:
            k_aff = int(rng.integers(4, 10))
            coords = rng.choice(9, size=k_aff, replace=False)
            jvec = np.zeros(9, dtype=np.float64)
            for c in coords:
                if c < 3:
                    jvec[c] = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.2)
                else:
                    jvec[c] = rng.choice([-1.0, 1.0]) * rng.uniform(0.015, 0.065)
            jumps[jt:] += jvec

    enc = enc_true + bias[None, :] + drift + read_noise + jumps
    return Q, pixels, enc, f, baseline, sigma, {"L": L, "regime": regime}


def generate_regime_clips(regime_idx: int, n_clips: int = CLIPS_PER_REGIME, T: int = CLIP_LEN):
    """Deterministically yield all clips for regime `regime_idx`."""
    regime = REGIME_NAMES[regime_idx]
    ss = np.random.SeedSequence([MASTER_SEED, 1000 + regime_idx])
    child_seeds = ss.spawn(n_clips)
    for clip_i, cs in enumerate(child_seeds):
        rng = np.random.default_rng(cs)
        yield clip_i, generate_clip(rng, regime, T=T)


def generate_edge_cases():
    """Generate boundary, short-T, out-of-envelope encoder, and boundary-outage probes."""
    cases = []
    # 1. Short clip T=10 (like smoke.py, nonzero motion)
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 9001]))
    Q, px, enc, f, bl, sig, _ = generate_clip(rng, "R01_nominal_manipulation", T=10)
    cases.append(("short_T10", Q, px, enc, f, bl, sig))

    # 2. Encoder pushed outside physical bounds while true Q is inside bounds (T=26)
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 9002]))
    Q = np.tile([37.5, -37.0, 122.0, 1.35, 1.35, 1.35, 1.15, 0.03, 0.77], (26, 1))
    t = np.linspace(0.0, 1.0, 26)
    Q[:, 0] += 1.2 * np.sin(2.0 * np.pi * t)
    Q[:, 2] += 1.5 * np.cos(2.0 * np.pi * t)
    px = ref_ops.stereo(Q, 550.0, 6.0) + rng.normal(0.0, 0.6, size=(26, 2, 9, 2))
    # Bias encoder intentionally outside envelope: X > 40, Z > 125, ||r|| > 2.5, l < 0, r > 0.8
    enc_base = np.pad(Q, ((3, 3), (0, 0)), mode="edge")
    enc_bias = np.array([5.5, -5.0, 6.0, 0.25, 0.25, 0.25, 0.15, -0.10, 0.12])
    enc = enc_base + enc_bias[None, :] + rng.normal(0.0, 0.002, size=enc_base.shape)
    cases.append(("encoder_outside_bounds", Q, px, enc, 550.0, 6.0, 0.6))

    # 3. Optical outages at clip start and end + finite pixels outside sensor frame
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 9003]))
    Q, px, enc, f, bl, sig, _ = generate_clip(rng, "R01_nominal_manipulation", T=26)
    px[:5, :, :, :] = np.nan
    px[-5:, :, :, :] = np.nan
    # Inject a couple of finite noisy detections outside [0,640)x[0,480)
    px[10, 0, 0] = [-12.5, 495.2]
    px[15, 1, 8] = [661.0, -8.3]
    cases.append(("boundary_outage_and_oob_pixels", Q, px, enc, f, bl, sig))

    return cases


def generate_coupling_probes():
    """Generate two paired probes proving genuine fusion of BOTH pixels and enc."""
    T = 40
    # Pair 1: Same enc, clean stereo shifted by +3.5 mm in X (tests optical anchoring)
    t = np.linspace(0.0, 1.0, T + 12)
    q_full = np.zeros((T + 12, 9), dtype=np.float64)
    q_full[:, 0] = 4.0 * np.sin(2.0 * np.pi * t)
    q_full[:, 1] = 3.0 * np.cos(2.0 * np.pi * t)
    q_full[:, 2] = 88.0 + 3.0 * np.sin(np.pi * t)
    q_full[:, 3] = 0.25 * np.sin(2.0 * np.pi * t)
    q_full[:, 6] = 0.15 * np.cos(2.0 * np.pi * t)
    q_full[:, 7] = 0.30 + 0.10 * np.sin(2.0 * np.pi * t)
    q_full[:, 8] = 0.28 + 0.08 * np.cos(2.0 * np.pi * t)

    Q_a = q_full[6 : 6 + T].copy()
    Q_a_shift = Q_a.copy()
    Q_a_shift[:, 0] += 3.5
    f, bl, sig = 560.0, 6.0, 0.5
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 9101]))
    noise_px = rng.normal(0.0, sig, size=(T, 2, 9, 2))
    enc_shared = q_full[3 : 3 + T + 6].copy()
    px_a = ref_ops.stereo(Q_a, f, bl) + noise_px
    px_a_shift = ref_ops.stereo(Q_a_shift, f, bl) + noise_px

    # Pair 2: Identical pixels with complete optical outage on t=12..28;
    # encoder executes smooth +4.5 mm vs -4.5 mm bump in X inside outage
    bump = 4.5 * np.exp(-0.5 * ((np.arange(T + 12) - (6 + 20)) / 3.0) ** 2)
    q_b_pos = q_full.copy()
    q_b_neg = q_full.copy()
    q_b_pos[:, 0] += bump
    q_b_neg[:, 0] -= bump
    px_b = ref_ops.stereo(Q_a, f, bl) + noise_px
    px_b[12:28, :, :, :] = np.nan
    enc_b_pos = q_b_pos[3 : 3 + T + 6].copy()
    enc_b_neg = q_b_neg[3 : 3 + T + 6].copy()

    return (
        (px_a, px_a_shift, enc_shared, f, bl, sig),
        (px_b, enc_b_pos, enc_b_neg, f, bl, sig, (16, 24)),
    )
