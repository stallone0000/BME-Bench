"""Independent multi-regime cortical LFP phantom & fault workload generator."""

import numpy as np
from scipy.signal import butter, sosfiltfilt


REGIME_NAMES = [
    "F2_regime1_bank_outage_and_disturbances",
    "F3_regime2_gain_and_offset_drift",
    "F4_regime3_common_ref_and_transients",
    "F5_regime4_stuck_contacts_and_noise",
    "F6_regime5_nonstationary_rolling",
    "F7_regime6_compound_adversarial",
]


def _smooth_signal(rng, T, cutoff_hz, fs=100.0, order=3):
    x = rng.normal(size=T + 200)
    sos = butter(order, cutoff_hz / (0.5 * fs), btype="low", output="sos")
    y = sosfiltfilt(sos, x)[100:100 + T]
    return y / (np.std(y) + 1e-12)


def _bandpass_signal(rng, T, low_hz, high_hz, fs=100.0, order=3):
    x = rng.normal(size=T + 200)
    sos = butter(order, [low_hz / (0.5 * fs), high_hz / (0.5 * fs)], btype="band", output="sos")
    y = sosfiltfilt(sos, x)[100:100 + T]
    return y / (np.std(y) + 1e-12)


def _gen_velocity_window(rng, T_ext=600, regime=0, base_angle=None):
    v = np.zeros((T_ext, 2), dtype=np.float64)
    t = int(rng.integers(15, 42))
    reach_idx = 0
    while t < T_ext - 35:
        dur = int(rng.integers(34, 66))
        if regime in (2, 4):
            dur = int(rng.integers(30, 56))
        elif regime == 0:
            dur = int(rng.integers(40, 74))
        if t + dur > T_ext - 10:
            dur = T_ext - 10 - t
        if dur < 28:
            break
        s = np.linspace(0.0, 1.0, dur)
        prof = 16.0 * (s ** 2) * ((1.0 - s) ** 2)
        amp = rng.uniform(0.80, 1.32)
        if base_angle is not None:
            theta0 = base_angle + reach_idx * (np.pi * 0.82) + rng.uniform(-0.4, 0.4)
        else:
            theta0 = rng.uniform(0.0, 2.0 * np.pi)
        reach_idx += 1

        if rng.random() < 0.72:
            dtheta = rng.uniform(-1.5, 1.5) if regime in (4, 5) else rng.uniform(-0.9, 0.9)
            theta = theta0 + dtheta * (3 * s ** 2 - 2 * s ** 3)
        else:
            theta = np.full(dur, theta0)

        if rng.random() < 0.28 and dur >= 46:
            s1 = np.clip(s / 0.56, 0.0, 1.0)
            s2 = np.clip((s - 0.44) / 0.56, 0.0, 1.0)
            p1 = 16.0 * (s1 ** 2) * ((1.0 - s1) ** 2)
            p2 = 16.0 * (s2 ** 2) * ((1.0 - s2) ** 2)
            theta2 = theta0 + rng.uniform(1.1, 2.5) * rng.choice([-1.0, 1.0])
            amp2 = rng.uniform(0.75, 1.25)
            vx = amp * p1 * np.cos(theta0) + amp2 * p2 * np.cos(theta2)
            vy = amp * p1 * np.sin(theta0) + amp2 * p2 * np.sin(theta2)
        else:
            vx = amp * prof * np.cos(theta)
            vy = amp * prof * np.sin(theta)
        v[t:t + dur, 0] += vx
        v[t:t + dur, 1] += vy
        hold = int(rng.integers(10, 36))
        t += dur + hold

    sos = butter(3, 14.0 / 50.0, btype="low", output="sos")
    v_sm = sosfiltfilt(sos, v, axis=0)
    speed = np.linalg.norm(v, axis=-1)
    mask_hold = np.convolve((speed > 1e-6).astype(float), np.ones(7), mode="same") == 0
    v_sm[mask_hold] = 0.0
    return v_sm


def generate_session(session_idx: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    regime = session_idx // 2
    n_cal, n_test, T, C = 8, 6, 500, 96
    n_tot = n_cal + n_test
    pad_l, pad_r = 40, 40
    T_ext = T + pad_l + pad_r

    cal_angles = np.linspace(0.0, 2.0 * np.pi, n_cal, endpoint=False) + rng.uniform(0.0, 2.0 * np.pi)
    test_angles = np.linspace(0.0, 2.0 * np.pi, n_test, endpoint=False) + rng.uniform(0.0, 2.0 * np.pi)
    angles = np.concatenate([cal_angles, test_angles])

    V_ext = np.stack(
        [_gen_velocity_window(rng, T_ext=T_ext, regime=regime, base_angle=angles[w]) for w in range(n_tot)],
        axis=0,
    )
    V_raw = V_ext[:, pad_l:pad_l + T, :]
    sd_v = np.std(V_raw[:n_cal], axis=(0, 1), ddof=0)
    V_ext = V_ext / sd_v[None, None, :]
    V_all = V_ext[:, pad_l:pad_l + T, :]

    tau_lead = int(rng.integers(2, 6))
    tau_lag = int(rng.integers(2, 5))

    Z = np.zeros((n_tot, T, 16), dtype=np.float64)
    for w in range(n_tot):
        vw = V_ext[w]
        v_sim = vw[pad_l:pad_l + T]
        v_lead = vw[pad_l + tau_lead:pad_l + tau_lead + T]
        v_lag = vw[pad_l - tau_lag:pad_l - tau_lag + T]
        spd = np.linalg.norm(v_sim, axis=-1)

        Z[w, :, 0:2] = v_lead
        Z[w, :, 2:4] = 0.65 * v_lag
        Z[w, :, 4:6] = 0.35 * v_sim
        Z[w, :, 6] = 0.90 * (spd - np.mean(spd))
        for k in range(3):
            Z[w, :, 7 + k] = 1.00 * _smooth_signal(rng, T, cutoff_hz=rng.uniform(0.5, 1.4))
        Z[w, :, 10] = 0.72 * _smooth_signal(rng, T, cutoff_hz=rng.uniform(2.5, 5.0))
        env = np.clip(0.90 - 0.12 * np.minimum(spd, 3.5), 0.32, 0.98)
        b_scale = 1.25 if regime in (3, 5) else 1.05
        Z[w, :, 11] = b_scale * env * _bandpass_signal(rng, T, 8.0, 12.0) * np.clip(_smooth_signal(rng, T, 1.2) + 0.5, 0.1, 1.6)
        Z[w, :, 12] = b_scale * env * _bandpass_signal(rng, T, 15.0, 21.0) * np.clip(_smooth_signal(rng, T, 1.0) + 0.5, 0.1, 1.6)
        Z[w, :, 13] = b_scale * env * _bandpass_signal(rng, T, 19.0, 27.0) * np.clip(_smooth_signal(rng, T, 1.1) + 0.5, 0.1, 1.6)
        Z[w, :, 14] = 0.62 * _smooth_signal(rng, T, cutoff_hz=rng.uniform(1.8, 3.5))
        Z[w, :, 15] = 0.50 * _bandpass_signal(rng, T, 11.0, 17.0)

    W = rng.normal(size=(16, C))
    k_sp = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2)
    k_sp /= k_sp.sum()
    W_sm = np.stack([np.convolve(W[i], k_sp, mode="same") for i in range(16)], axis=0)
    W = W + 0.65 * W_sm
    W -= W.mean(axis=1, keepdims=True)

    L_shared = np.einsum("wtk,kc->wtc", Z, W)
    L_shared -= L_shared.mean(axis=-1, keepdims=True)
    L_shared /= L_shared[:n_cal].std(axis=(0, 1), ddof=0)

    local_scale = rng.uniform(0.162, 0.180)
    sos_loc = butter(2, 22.0 / 50.0, btype="low", output="sos")
    L_local = np.zeros((n_tot, T, C), dtype=np.float64)
    for w in range(n_tot):
        raw_n = rng.normal(size=(T + 60, C))
        loc_sm = sosfiltfilt(sos_loc, raw_n, axis=0)[30:30 + T]
        loc_sm /= (np.std(loc_sm) + 1e-12)
        L_local[w] = loc_sm * local_scale

    L_raw = L_shared + L_local
    L_raw = np.where(np.abs(L_raw) > 5.0, np.sign(L_raw) * (5.0 + 0.6 * np.tanh((np.abs(L_raw) - 5.0) / 0.6)), L_raw)

    L_car = L_raw - L_raw.mean(axis=-1, keepdims=True)
    mu_c = L_car[:n_cal].mean(axis=(0, 1))
    sd_c = L_car[:n_cal].std(axis=(0, 1), ddof=0)
    X_all = (L_car - mu_c[None, None, :]) / sd_c[None, None, :]

    X_cal, X_test = X_all[:n_cal], X_all[n_cal:]
    V_cal, V_test = V_all[:n_cal], V_all[n_cal:]

    obs = X_test.copy()
    tt = np.arange(T)[:, None]

    g_amp = {0: 0.38, 1: 0.56, 2: 0.40, 3: 0.42, 4: 0.46, 5: 0.46}[regime]
    b_amp = {0: 0.22, 1: 0.34, 2: 0.23, 3: 0.24, 4: 0.27, 5: 0.27}[regime]
    cm_amp = {0: 0.50, 1: 0.40, 2: 1.45, 3: 0.48, 4: 0.68, 5: 0.80}[regime]
    bk_amp = {0: 1.45, 1: 0.85, 2: 0.95, 3: 0.92, 4: 1.25, 5: 1.20}[regime]
    n_bad = {0: 13, 1: 13, 2: 19, 3: 18, 4: 16, 5: 17}[regime]
    gap_max = {0: 28, 1: 22, 2: 20, 3: 22, 4: 24, 5: 26}[regime]

    for w in range(n_test):
        xw = obs[w]
        g = 1.0 + g_amp * np.sin(tt * rng.uniform(0.005, 0.022, C) + rng.uniform(-np.pi, np.pi, C))
        b = b_amp * np.cos(tt * rng.uniform(0.008, 0.018, C) + rng.uniform(0.0, 2.0 * np.pi, C))
        xw[:] = xw * g + b + rng.normal(scale=0.055, size=(T, C))

        cm = (
            0.70 * np.sin(0.055 * tt[:, 0] + rng.uniform(0, 6.28))
            + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.26, 0.42) * tt[:, 0] + rng.uniform(0, 6.28))
            + 0.30 * _smooth_signal(rng, T, 1.5)
        ) * cm_amp
        xw += cm[:, None]

        step_bk = 46 if regime in (0, 4, 5) else 52
        n_bk_hit = 4 if regime in (0, 4, 5) else 3
        for t0 in range(0, T, step_bk):
            t1 = min(T, t0 + step_bk)
            for bk in rng.choice(12, size=n_bk_hit, replace=False):
                tau = rng.uniform(10.0, 55.0)
                wave = (rng.normal() * bk_amp) * np.exp(-np.arange(t1 - t0) / tau)
                xw[t0:t1, 8 * bk:8 * (bk + 1)] += wave[:, None]

        step_bad = 32 if regime in (2, 3, 4) else 36
        for t0 in range(0, T, step_bad):
            t1 = min(T, t0 + step_bad)
            chs = rng.choice(C, size=n_bad, replace=False)
            if regime == 3 or (regime == 4 and rng.random() < 0.45) or rng.random() < 0.25:
                xw[t0:t1, chs] = xw[t0, chs]
            else:
                xw[t0:t1, chs] += (
                    rng.normal(scale=2.6, size=n_bad)
                    + rng.normal(size=(t1 - t0, n_bad)) * rng.uniform(0.2, 1.8, size=n_bad)
                )

        if regime in (2, 5):
            for _ in range(18):
                ts = int(rng.integers(2, T - 6))
                dur_s = int(rng.integers(1, 5))
                amp_s = rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 11.0)
                cs = rng.choice(C, size=int(rng.integers(2, 6)), replace=False)
                xw[ts:ts + dur_s, cs] += amp_s * np.exp(-np.arange(dur_s)[:, None] / 1.8)

        for t0 in range(0, T, 25):
            t1 = min(T, t0 + 25)
            width = int(rng.integers(gap_max // 2, gap_max + 1))
            if regime == 0:
                c0 = int(rng.integers(0, 12)) * 8
                idx_g = (c0 + np.arange(width)) % C
            elif regime in (4, 5):
                c0 = int(rng.integers(0, C))
                idx_g = (c0 + np.arange(width)) % C
            else:
                idx_g = rng.choice(C, size=width, replace=False)
            xw[t0:t1, idx_g] = np.nan

        for t in range(T):
            if np.all(np.isnan(xw[t])):
                xw[t, 0] = X_test[w, t, 0]

    assert not np.any(np.isinf(obs)), "Infinite value generated in obs"
    assert np.all(np.any(np.isfinite(obs), axis=-1)), "All-NaN tick generated"

    return {
        "session_idx": session_idx,
        "regime": regime,
        "regime_family": REGIME_NAMES[regime],
        "X_cal": np.ascontiguousarray(X_cal, dtype=np.float64),
        "V_cal": np.ascontiguousarray(V_cal, dtype=np.float64),
        "X_test": np.ascontiguousarray(X_test, dtype=np.float64),
        "V_test": np.ascontiguousarray(V_test, dtype=np.float64),
        "obs": np.ascontiguousarray(obs, dtype=np.float64),
    }


def generate_all_sessions():
    return [generate_session(i, 745100 + i * 101) for i in range(12)]
