"""Independent blind synthetic contactless rPPG hidden test generator.

Strictly implements the acquisition model and conventions in CONTRACT.md:
- 12 hidden recording conditions x 40 records apiece = 480 records.
- 40 s at 30 Hz (N = 1200, float64, finite, real, time last).
- regions: (8, 1200) positive unequal slowly varying patch gains, randomly permuted.
- context: (3, 1200) horizontal motion, vertical motion, illumination fluctuation,
  centered, ~unit RMS, noisy measurements with no pulse reference, drifting and
  lagged optical coupling across patches.
- target y: (1200,) continuous phase in [46, 162] bpm, dominant fundamental +
  phase-locked 2nd & 3rd harmonics, slowly varying reflected component,
  respiratory rate & amplitude modulation preserved, centered & unit population std.
- reference r: (69,) exact 1-second mean latent rate over c-14..c+15 inclusive
  for c = 90 + 15*j (j = 0..68), identical to 60 * (phi[c+15] - phi[c-15]).
"""

import numpy as np
import scipy.signal as sig

FS = 30.0
N = 1200
K_REGIONS = 8
M_CONTEXT = 3
T_AXIS = np.arange(N, dtype=np.float64) / FS
C_IDX = np.arange(90, 1111, 15, dtype=np.int64)  # 69 report centers: 90, 105, ..., 1110

CONDITIONS = [
    "C01_resting_baseline",
    "C02_bradycardia_rsa_am",
    "C03_tachycardia_harmonics",
    "C04_rapid_hr_transitions",
    "C05_cardiac_band_motion",
    "C06_flickering_illumination",
    "C07_lagged_optical_response",
    "C08_drifting_coupling_polarity",
    "C09_multi_site_dropout_transients",
    "C10_shared_glitches_heavy_drift",
    "C11_low_snr_heterogeneous_patches",
    "C12_combined_compound_stress",
]

RECORDS_PER_CONDITION = 40
BASE_SEED = 739100


def _smooth_curve(rng, n=N, cutoff_hz=0.10):
    raw = rng.standard_normal(n + 200)
    b, a = sig.butter(3, cutoff_hz / (FS / 2.0), btype="low")
    sm = sig.filtfilt(b, a, raw)[100:-100]
    sm = sm - sm.mean()
    return sm / max(float(np.std(sm, ddof=0)), 1e-12)


def _band_noise(rng, low_hz, high_hz, n=N):
    pad = min(120, max(30, n))
    raw = rng.standard_normal(n + 2 * pad)
    b, a = sig.butter(3, [low_hz / (FS / 2.0), high_hz / (FS / 2.0)], btype="band")
    y = sig.filtfilt(b, a, raw)[pad:-pad]
    y = y - y.mean()
    return y / max(float(np.std(y, ddof=0)), 1e-12)


def _make_hr_and_pulse(rng, cond):
    t = T_AXIS
    f_resp = rng.uniform(0.17, 0.28)
    resp_phase = 2.0 * np.pi * (f_resp * t + rng.uniform(0.0, 1.0)) + 0.30 * _smooth_curve(rng, cutoff_hz=0.06)

    if cond == "C02_bradycardia_rsa_am":
        base_hr = rng.uniform(51.0, 62.0)
        f_resp = rng.uniform(0.16, 0.24)
        resp_phase = 2.0 * np.pi * (f_resp * t + rng.uniform(0.0, 1.0)) + 0.20 * _smooth_curve(rng, cutoff_hz=0.05)
        hr = base_hr + 4.5 * _smooth_curve(rng, cutoff_hz=0.06) + rng.uniform(4.0, 6.5) * np.sin(resp_phase)
        hr = np.clip(hr, 46.5, 74.0)
        am_depth = rng.uniform(0.18, 0.25)
        c2_base, c3_base = rng.uniform(0.26, 0.40), rng.uniform(0.08, 0.14)
    elif cond == "C03_tachycardia_harmonics":
        base_hr = rng.uniform(122.0, 148.0)
        hr = base_hr + 8.0 * _smooth_curve(rng, cutoff_hz=0.07) + rng.uniform(2.0, 4.0) * np.sin(resp_phase)
        hr = np.clip(hr, 108.0, 161.0)
        am_depth = rng.uniform(0.12, 0.20)
        c2_base, c3_base = rng.uniform(0.32, 0.46), rng.uniform(0.11, 0.18)
    elif cond == "C04_rapid_hr_transitions":
        mode = int(rng.integers(0, 3))
        if mode == 0:
            t1, t2 = rng.uniform(9.0, 15.0), rng.uniform(24.0, 31.0)
            hr0 = rng.uniform(62.0, 82.0)
            jump = rng.uniform(42.0, 65.0)
            hr = hr0 + jump / (1.0 + np.exp(-(t - t1) / 1.3)) - 0.7 * jump / (1.0 + np.exp(-(t - t2) / 1.5))
        elif mode == 1:
            hr0 = rng.uniform(92.0, 114.0)
            amp = rng.uniform(26.0, 38.0)
            hr = hr0 + amp * np.sin(2.0 * np.pi * (t / rng.uniform(13.0, 19.0)) + rng.uniform(0.0, 2.0 * np.pi))
        else:
            t1, t2 = rng.uniform(10.0, 17.0), rng.uniform(24.0, 31.0)
            hr0 = rng.uniform(126.0, 148.0)
            drop = rng.uniform(48.0, 68.0)
            hr = hr0 - drop / (1.0 + np.exp(-(t - t1) / 1.4)) + 0.55 * drop / (1.0 + np.exp(-(t - t2) / 1.5))
        hr = hr + 3.0 * _smooth_curve(rng, cutoff_hz=0.10) + rng.uniform(2.5, 4.5) * np.sin(resp_phase)
        hr = np.clip(hr, 48.0, 160.5)
        am_depth = rng.uniform(0.12, 0.22)
        c2_base, c3_base = rng.uniform(0.24, 0.40), rng.uniform(0.08, 0.15)
    elif cond == "C12_combined_compound_stress":
        base_hr = rng.uniform(62.0, 128.0)
        hr = (
            base_hr
            + rng.uniform(10.0, 20.0) * _smooth_curve(rng, cutoff_hz=0.09)
            + rng.uniform(3.0, 5.5) * np.sin(resp_phase)
        )
        hr = np.clip(hr, 48.0, 158.0)
        am_depth = rng.uniform(0.15, 0.23)
        c2_base, c3_base = rng.uniform(0.28, 0.42), rng.uniform(0.09, 0.15)
    else:
        base_hr = rng.uniform(58.0, 118.0)
        hr = (
            base_hr
            + rng.uniform(5.0, 13.0) * _smooth_curve(rng, cutoff_hz=0.08)
            + rng.uniform(2.5, 5.0) * np.sin(resp_phase)
        )
        hr = np.clip(hr, 48.0, 158.0)
        am_depth = rng.uniform(0.12, 0.22)
        c2_base, c3_base = rng.uniform(0.24, 0.42), rng.uniform(0.07, 0.15)

    # Continuous phase integration: rate at i describes interval ending at i
    phi = np.empty(N, dtype=np.float64)
    phi[0] = rng.uniform(0.0, 1.0)
    phi[1:] = phi[0] + np.cumsum(hr[1:] / 1800.0)

    # Exact reference r[j] = mean(hr[c-14:c+16]) == 60 * (phi[c+15] - phi[c-15])
    r = np.array([np.mean(hr[c - 14 : c + 16]) for c in C_IDX], dtype=np.float64)

    # Slowly varying reflected 2nd & 3rd harmonics and respiratory amplitude modulation
    c2 = np.clip(c2_base + 0.04 * _smooth_curve(rng, cutoff_hz=0.04), 0.15, 0.50)
    c3 = np.clip(c3_base + 0.015 * _smooth_curve(rng, cutoff_hz=0.04), 0.04, 0.20)
    psi2 = rng.uniform(-np.pi, np.pi) + rng.uniform(0.10, 0.18) * _smooth_curve(rng, cutoff_hz=0.04)
    psi3 = rng.uniform(-np.pi, np.pi) + rng.uniform(0.05, 0.10) * _smooth_curve(rng, cutoff_hz=0.04)

    am_phase_off = rng.uniform(0.0, 2.0 * np.pi)
    env = 1.0 + am_depth * np.sin(resp_phase + am_phase_off) + 0.06 * _smooth_curve(rng, cutoff_hz=0.04)
    env = np.clip(env, 0.45, 1.65)

    theta = 2.0 * np.pi * phi
    p_raw = env * (np.cos(theta) + c2 * np.cos(2.0 * theta + psi2) + c3 * np.cos(3.0 * theta + psi3))
    y = (p_raw - np.mean(p_raw)) / np.std(p_raw, ddof=0)
    return hr, r, y, resp_phase


def _make_context_sources(rng, cond, hr):
    t = T_AXIS
    f_hr_mean = float(np.mean(hr)) / 60.0
    s = np.zeros((M_CONTEXT, N), dtype=np.float64)

    for m in range(M_CONTEXT):
        s[m] = 0.65 * _band_noise(rng, 0.20, 4.5) + 0.35 * _smooth_curve(rng, cutoff_hz=0.35)

    if cond == "C05_cardiac_band_motion":
        m_dom = int(rng.integers(0, 2))
        f_m0 = np.clip(f_hr_mean + rng.uniform(-0.30, 0.30), 0.78, 2.60)
        f_m = f_m0 + rng.uniform(-0.22, 0.22) * np.sin(2.0 * np.pi * t / rng.uniform(14.0, 26.0) + rng.uniform(0.0, 2.0 * np.pi))
        ph_m = 2.0 * np.pi * np.cumsum(f_m) / FS + rng.uniform(0.0, 2.0 * np.pi)
        mod = 0.75 + 0.40 * np.sin(2.0 * np.pi * rng.uniform(0.06, 0.15) * t + rng.uniform(0.0, 2.0 * np.pi))
        s[m_dom] = mod * (np.cos(ph_m) + 0.25 * np.cos(2.0 * ph_m + rng.uniform(0.0, 2.0 * np.pi))) + 0.55 * _band_noise(rng, 0.35, 5.0)
        s[1 - m_dom] = 0.75 * _band_noise(rng, 0.5, 4.5) + 0.45 * np.cos(2.0 * np.pi * rng.uniform(0.6, 2.8) * t + rng.uniform(0.0, 2.0 * np.pi))
    elif cond == "C06_flickering_illumination":
        f_l0 = np.clip(f_hr_mean * rng.choice([0.9, 1.15, 1.5, 2.0]) + rng.uniform(-0.20, 0.20), 0.75, 4.5)
        f_l = f_l0 + rng.uniform(-0.18, 0.18) * _smooth_curve(rng, cutoff_hz=0.06)
        ph_l = 2.0 * np.pi * np.cumsum(f_l) / FS + rng.uniform(0.0, 2.0 * np.pi)
        mod = 0.75 + 0.35 * _smooth_curve(rng, cutoff_hz=0.08)
        s[2] = mod * (np.cos(ph_l) + 0.25 * np.cos(2.0 * ph_l + rng.uniform(0.0, 2.0 * np.pi))) + 0.50 * _band_noise(rng, 0.3, 5.5)
    elif cond in ("C07_lagged_optical_response", "C08_drifting_coupling_polarity", "C12_combined_compound_stress"):
        f_m0 = np.clip(f_hr_mean + rng.uniform(-0.35, 0.35), 0.78, 2.60)
        f_m = f_m0 + rng.uniform(-0.22, 0.22) * _smooth_curve(rng, cutoff_hz=0.07)
        ph_m = 2.0 * np.pi * np.cumsum(f_m) / FS + rng.uniform(0.0, 2.0 * np.pi)
        s[0] = 0.75 * np.cos(ph_m) + 0.70 * _band_noise(rng, 0.30, 5.0)
        s[1] = 0.80 * _band_noise(rng, 0.35, 4.8) + 0.35 * _smooth_curve(rng, cutoff_hz=0.4)
        f_l = rng.uniform(0.85, 3.6)
        s[2] = 0.65 * np.cos(2.0 * np.pi * f_l * t + rng.uniform(0.0, 2.0 * np.pi)) + 0.70 * _band_noise(rng, 0.25, 5.2)

    for m in range(M_CONTEXT):
        s[m] = s[m] - np.mean(s[m])
        s[m] = s[m] / max(float(np.std(s[m], ddof=0)), 1e-12)

    ctx_noise_std = 0.012
    context = np.empty_like(s)
    for m in range(M_CONTEXT):
        raw_c = s[m] + ctx_noise_std * rng.standard_normal(N)
        raw_c -= np.mean(raw_c)
        scale = rng.uniform(0.92, 1.08)
        context[m] = scale * raw_c / max(float(np.std(raw_c, ddof=0)), 1e-12)
    return s, context


def generate_record(cond, rec_idx, base_seed=BASE_SEED):
    """Generate one deterministic (regions, context, y, r) tuple."""
    c_idx = CONDITIONS.index(cond)
    seed = base_seed + c_idx * 1000 + rec_idx
    rng = np.random.default_rng(seed)

    hr, r, y, resp_phase = _make_hr_and_pulse(rng, cond)
    s, context = _make_context_sources(rng, cond, hr)

    K = K_REGIONS
    g0 = rng.uniform(0.65, 1.55, size=K)
    drifts = np.array([_smooth_curve(rng, cutoff_hz=0.04) for _ in range(K)])
    drifts = drifts - np.mean(drifts, axis=0, keepdims=True)
    drift_amp = 0.14 if cond in ("C10_shared_glitches_heavy_drift", "C12_combined_compound_stress") else 0.08
    g = g0[:, None] * np.clip(1.0 + drift_amp * drifts, 0.55, 1.55)

    alpha = np.ones((K, N), dtype=np.float64)
    trans = np.zeros((K, N), dtype=np.float64)

    if cond == "C09_multi_site_dropout_transients":
        n_events = int(rng.integers(3, 5))
        starts = np.linspace(100, 920, n_events) + rng.uniform(-45, 45, size=n_events)
        for st in starts:
            st = int(np.clip(st, 40, N - 180))
            dur = int(rng.integers(75, 165))
            end = min(N, st + dur)
            n_bad = int(rng.integers(3, 5))
            bad_sites = rng.choice(K, size=n_bad, replace=False)
            win = np.clip(np.hanning(end - st) * 1.4, 0.0, 1.0)
            shared_burst = _band_noise(rng, 0.5, 4.5, n=end - st)
            for k in bad_sites:
                alpha[k, st:end] *= 1.0 - rng.uniform(0.65, 0.95) * win
                amp = rng.uniform(1.8, 3.8) * rng.choice([-1.0, 1.0])
                trans[k, st:end] += amp * win * (0.75 * shared_burst + 0.25 * rng.standard_normal(end - st))
    elif cond == "C10_shared_glitches_heavy_drift":
        n_events = int(rng.integers(4, 7))
        starts = np.linspace(110, 1020, n_events) + rng.uniform(-40, 40, size=n_events)
        for st in starts:
            st = int(np.clip(st, 50, N - 60))
            dur = int(rng.integers(8, 19))
            end = min(N, st + dur)
            n_bad = int(rng.integers(3, 5))
            bad_sites = rng.choice(K, size=n_bad, replace=False)
            win = np.sin(np.pi * np.arange(end - st) / max(1, end - st - 1))
            shared_pulse = rng.choice([-1.0, 1.0]) * (1.0 + 0.4 * np.cos(2.0 * np.pi * np.linspace(0.0, 1.5, end - st)))
            for k in bad_sites:
                alpha[k, st:end] *= 1.0 - 0.75 * win
                trans[k, st:end] += rng.uniform(3.0, 6.0) * win * shared_pulse
    elif cond == "C12_combined_compound_stress":
        n_events = int(rng.integers(2, 4))
        starts = np.linspace(140, 940, n_events) + rng.uniform(-60, 60, size=n_events)
        for st in starts:
            st = int(np.clip(st, 50, N - 150))
            dur = int(rng.integers(55, 115))
            end = min(N, st + dur)
            n_bad = int(rng.integers(2, 4))
            bad_sites = rng.choice(K, size=n_bad, replace=False)
            win = np.clip(np.hanning(end - st) * 1.4, 0.0, 1.0)
            shared_burst = _band_noise(rng, 0.5, 4.0, n=end - st)
            for k in bad_sites:
                alpha[k, st:end] *= 1.0 - rng.uniform(0.6, 0.9) * win
                trans[k, st:end] += rng.uniform(1.6, 3.0) * rng.choice([-1.0, 1.0]) * win * shared_burst
    elif cond != "C01_resting_baseline":
        if rng.random() < 0.6:
            st = int(rng.integers(100, N - 120))
            dur = int(rng.integers(30, 80))
            k = int(rng.integers(0, K))
            win = np.hanning(dur)
            alpha[k, st : st + dur] *= 1.0 - 0.7 * win
            trans[k, st : st + dur] += rng.uniform(1.2, 2.5) * rng.choice([-1.0, 1.0]) * win * _band_noise(rng, 0.6, 3.5, n=dur)

    if cond == "C07_lagged_optical_response":
        L = 4
        ctx_strength = np.array([1.25, 1.15, 0.90])
        drift_factor = 0.15
    elif cond == "C08_drifting_coupling_polarity":
        L = 3
        ctx_strength = np.array([1.45, 1.25, 1.00])
        drift_factor = 1.15
    elif cond == "C05_cardiac_band_motion":
        L = 3
        ctx_strength = np.array([1.55, 1.25, 0.55])
        drift_factor = 0.20
    elif cond == "C06_flickering_illumination":
        L = 3
        ctx_strength = np.array([0.50, 0.50, 1.75])
        drift_factor = 0.22
    elif cond == "C02_bradycardia_rsa_am":
        L = 3
        ctx_strength = np.array([0.45, 0.45, 0.35])
        drift_factor = 0.15
    elif cond == "C12_combined_compound_stress":
        L = 3
        ctx_strength = np.array([0.80, 0.72, 0.65])
        drift_factor = 0.38
    else:
        L = 3
        ctx_strength = np.array([0.65, 0.65, 0.50])
        drift_factor = 0.18

    s_lag = np.zeros((M_CONTEXT, L, N), dtype=np.float64)
    for m in range(M_CONTEXT):
        for ell in range(L):
            if ell == 0:
                s_lag[m, ell] = s[m]
            else:
                s_lag[m, ell, ell:] = s[m, :-ell]

    ctx_interf = np.zeros((K, N), dtype=np.float64)
    for k in range(K):
        patch_scale = rng.uniform(0.35, 1.45)
        for m in range(M_CONTEXT):
            base_sign = rng.choice([-1.0, 1.0])
            if cond == "C07_lagged_optical_response":
                a0 = base_sign * rng.uniform(0.3, 0.9)
                avel = rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 2.4)
                alag = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.2)
                taps = np.array([
                    a0 + avel,
                    0.5 * alag,
                    -avel + 0.35 * alag,
                    0.15 * alag,
                ])[:L]
                filt_test = sum(taps[ell] * s_lag[m, ell] for ell in range(L))
                taps /= max(float(np.std(filt_test, ddof=0)), 1e-6)
            else:
                decay = np.exp(-0.7 * np.arange(L))
                taps = rng.standard_normal(L) * decay
                taps[0] = base_sign * abs(taps[0]) + 0.5 * base_sign
                filt_test = sum(taps[ell] * s_lag[m, ell] for ell in range(L))
                taps /= max(float(np.std(filt_test, ddof=0)), 1e-6)

            if cond == "C08_drifting_coupling_polarity":
                t_flip = rng.uniform(13.0, 27.0)
                w_time = np.tanh((T_AXIS - t_flip) / rng.uniform(6.5, 10.5)) * base_sign + 0.20 * _smooth_curve(rng, cutoff_hz=0.04)
            else:
                w_time = 1.0 + drift_factor * _smooth_curve(rng, cutoff_hz=0.04)

            mag = patch_scale * ctx_strength[m] * rng.uniform(0.5, 1.3)
            for ell in range(L):
                if cond == "C08_drifting_coupling_polarity" and ell > 0:
                    ctx_interf[k] += (mag * taps[ell] * (0.45 * w_time + 0.55 * base_sign)) * s_lag[m, ell]
                else:
                    ctx_interf[k] += (mag * taps[ell] * w_time) * s_lag[m, ell]

    baseline = np.zeros((K, N), dtype=np.float64)
    resp_interf = np.zeros((K, N), dtype=np.float64)
    base_amp = 3.5 if cond == "C10_shared_glitches_heavy_drift" else 1.2
    resp_amp = 0.85 if cond == "C02_bradycardia_rsa_am" else 0.45
    for k in range(K):
        baseline[k] = base_amp * rng.uniform(0.4, 1.5) * _smooth_curve(rng, cutoff_hz=0.09)
        resp_interf[k] = resp_amp * rng.uniform(0.3, 1.4) * rng.choice([-1.0, 1.0]) * np.sin(resp_phase + rng.uniform(-0.5, 0.5))

    if cond == "C11_low_snr_heterogeneous_patches":
        sigmas = np.concatenate([rng.uniform(0.11, 0.20, size=4), rng.uniform(0.75, 1.60, size=4)])
        rng.shuffle(sigmas)
    elif cond == "C02_bradycardia_rsa_am":
        sigmas = rng.uniform(0.07, 0.17, size=K)
    elif cond == "C12_combined_compound_stress":
        sigmas = rng.uniform(0.09, 0.22, size=K)
    else:
        sigmas = rng.uniform(0.09, 0.25, size=K)

    noise = sigmas[:, None] * rng.standard_normal((K, N))
    regions = g * alpha * y[None, :] + ctx_interf + baseline + resp_interf + trans + noise

    # Randomly permute site order so no fixed site ranking exists
    perm = rng.permutation(K)
    regions = np.ascontiguousarray(regions[perm], dtype=np.float64)
    context = np.ascontiguousarray(context, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    r = np.ascontiguousarray(r, dtype=np.float64)
    return regions, context, y, r


def generate_boundary_probes():
    """Generate valid boundary/numerical-stability probes strictly within CONTRACT.md."""
    probes = []
    rng = np.random.default_rng(918273)

    # Probe 1: Zero context, clean pulse near lower HR bound (46.2 bpm)
    hr1 = np.full(N, 46.2, dtype=np.float64)
    phi1 = np.concatenate([[0.1], 0.1 + np.cumsum(hr1[1:] / 1800.0)])
    y1 = np.cos(2.0 * np.pi * phi1) + 0.30 * np.cos(4.0 * np.pi * phi1 + 0.5)
    y1 = (y1 - y1.mean()) / np.std(y1, ddof=0)
    r1 = np.full(len(C_IDX), 46.2, dtype=np.float64)
    reg1 = np.tile(y1, (K_REGIONS, 1)) * np.linspace(0.5, 1.5, K_REGIONS)[:, None]
    ctx1 = np.zeros((M_CONTEXT, N), dtype=np.float64)
    probes.append(("probe_zero_ctx_low_hr", reg1, ctx1, y1, r1))

    # Probe 2: High HR near upper bound (161.5 bpm) with large patch gain scale (5x)
    hr2 = np.full(N, 161.5, dtype=np.float64)
    phi2 = np.concatenate([[0.3], 0.3 + np.cumsum(hr2[1:] / 1800.0)])
    y2 = np.cos(2.0 * np.pi * phi2) + 0.35 * np.cos(4.0 * np.pi * phi2 - 0.6) + 0.12 * np.cos(6.0 * np.pi * phi2 + 0.2)
    y2 = (y2 - y2.mean()) / np.std(y2, ddof=0)
    r2 = np.full(len(C_IDX), 161.5, dtype=np.float64)
    ctx2 = rng.standard_normal((M_CONTEXT, N))
    ctx2 = (ctx2 - ctx2.mean(axis=1, keepdims=True)) / np.std(ctx2, axis=1, ddof=0, keepdims=True)
    reg2 = np.tile(y2, (K_REGIONS, 1)) * (5.0 * np.linspace(0.6, 1.4, K_REGIONS)[:, None]) + 0.05 * rng.standard_normal((K_REGIONS, N))
    probes.append(("probe_high_hr_large_gain", reg2, ctx2, y2, r2))

    # Probe 3: Small patch gain scale (0.1x) + huge isolated transient spike on 2 sites
    hr3 = 78.0 + 18.0 * np.sin(2.0 * np.pi * T_AXIS / 20.0)
    phi3 = np.concatenate([[0.2], 0.2 + np.cumsum(hr3[1:] / 1800.0)])
    y3 = np.cos(2.0 * np.pi * phi3) + 0.28 * np.cos(4.0 * np.pi * phi3 + 0.4)
    y3 = (y3 - y3.mean()) / np.std(y3, ddof=0)
    r3 = np.array([np.mean(hr3[c - 14 : c + 16]) for c in C_IDX], dtype=np.float64)
    ctx3 = rng.standard_normal((M_CONTEXT, N))
    ctx3 = (ctx3 - ctx3.mean(axis=1, keepdims=True)) / np.std(ctx3, axis=1, ddof=0, keepdims=True)
    reg3 = np.tile(y3, (K_REGIONS, 1)) * (0.1 * np.linspace(0.7, 1.3, K_REGIONS)[:, None]) + 0.005 * rng.standard_normal((K_REGIONS, N))
    reg3[0, 500:506] += 25.0
    reg3[3, 800:805] -= 20.0
    probes.append(("probe_small_gain_spike", reg3, ctx3, y3, r3))

    return probes


def generate_stage2_independence_probes(n_probes=24):
    """Clean verifier-generated waveforms to test track(z) without ever calling recover()."""
    rng = np.random.default_rng(551234)
    ys, rs = [], []
    for i in range(n_probes):
        cond = CONDITIONS[i % len(CONDITIONS)]
        _, r, y, _ = _make_hr_and_pulse(rng, cond)
        ys.append(y)
        rs.append(r)
    return np.stack(ys, axis=0), np.stack(rs, axis=0)
