"""Blind independent verifier for regional calibration and perturbation replay."""
import argparse
import hashlib
import json
import os
import pwd
import resource
import shutil
import stat
import subprocess
import sys
import time

import numpy as np
from scipy import special as sp_spec

# Exact canonical prefix of column.py through the last statement of advance
CANONICAL_PREFIX_LEN = 2660
CANONICAL_PREFIX_SHA256 = "ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6"
MAX_FILE_BYTES = 524288
WORKER_TIMEOUT_SEC = 540.0
MAX_TOTAL_RSS_MIB = 3072.0

# Exact binary score thresholds from CONTRACT.md
POOLED_LIMITS = {
    "tau_e": 0.103,
    "tau_i": 0.077,
    "b_e": 0.129,
    "tonic": 0.0845,
    "pop": 1.18,
    "evoked": 0.833,
}
COND_LIMITS = {
    "tau_e": 0.128,
    "tau_i": 0.091,
    "b_e": 0.162,
    "tonic": 0.0985,
    "pop": 1.406,
    "evoked": 1.30,
}

# ---------------------------------------------------------------------------
# Independent reference cortical column physics (strictly matching CONTRACT.md)
# ---------------------------------------------------------------------------
_P_E = [
    -0.05017034,  0.00451531, -0.00794377, -0.00208418, -0.00054697,
     0.00341614, -0.01156433,  0.00194753,  0.00274079, -0.01066769,
]
_P_I = [
    -0.05184978,  0.0061593 , -0.01403522,  0.00166511, -0.0020559 ,
     0.00318432, -0.03112775,  0.00656668,  0.00171829, -0.04516385,
]


def _ref_fluct(Fe, Fi, Fe_ext, Fi_ext, W, Q_e, tau_e, E_e, Q_i, tau_i, E_i,
               g_L, C_m, E_L, N_tot, p_e, p_i, g, K_ext_e, K_ext_i):
    fe = (Fe + 1e-06) * (1.0 - g) * p_e * N_tot + Fe_ext * K_ext_e
    fi = (Fi + 1e-06) * g * p_i * N_tot + Fi_ext * K_ext_i
    mu_Ge, mu_Gi = (Q_e * tau_e * fe, Q_i * tau_i * fi)
    mu_G = g_L + mu_Ge + mu_Gi
    T_m = C_m / mu_G
    mu_V = (mu_Ge * E_e + mu_Gi * E_i + g_L * E_L - W) / mu_G
    U_e, U_i = (Q_e / mu_G * (E_e - mu_V), Q_i / mu_G * (E_i - mu_V))
    sigma_V = np.sqrt(
        fe * (U_e * tau_e) ** 2 / (2.0 * (tau_e + T_m))
        + fi * (U_i * tau_i) ** 2 / (2.0 * (tau_i + T_m))
    )
    T_V_num = fe * (U_e * tau_e) ** 2 + fi * (U_i * tau_i) ** 2
    T_V_den = fe * (U_e * tau_e) ** 2 / (tau_e + T_m) + fi * (U_i * tau_i) ** 2 / (tau_i + T_m)
    return mu_V, sigma_V, T_V_num / T_V_den


def _ref_thresh(muV, sigmaV, TvN, P):
    V = (muV + 60.0) / 10.0
    S = (sigmaV - 4.0) / 6.0
    T = (TvN - 0.5) / 1.0
    return (
        P[0] + P[1] * V + P[2] * S + P[3] * T
        + P[4] * V ** 2 + P[5] * S ** 2 + P[6] * T ** 2
        + P[7] * V * S + P[8] * V * T + P[9] * S * T
    )


def _ref_tf(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    mu_V, sigma_V, T_V = _ref_fluct(
        fe, fi, fe_ext, 0.0, W, 1.5, tau_e, 0.0, 5.0, tau_i, -80.0,
        10.0, 200.0, E_L, 10000, 0.05, 0.05, 0.2, 400, 0,
    )
    V_thre = _ref_thresh(mu_V, sigma_V, T_V * 10.0 / 200.0, P) * 1e3
    return sp_spec.erfc((V_thre - mu_V) / (np.sqrt(2.0) * sigma_V)) / (2.0 * T_V)


def ref_advance(state, theta, drive):
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * 0.001, i * 0.001
    external = np.maximum(0.0, drive + tonic) * 0.001
    dE = (_ref_tf(E, I, external, W_e, _P_E, -64.0, tau_e, tau_i) - E) / 20.0
    dI = (_ref_tf(E, I, external, 0.0, _P_I, -65.0, tau_e, tau_i) - I) / 20.0
    dW = -W_e / 500.0 + b_e * E
    return e + 2500.0 * dE, i + 2500.0 * dI, W_e + 2.5 * dW


def sim_calib_clean(initial, theta, drive):
    e = np.array(initial[..., 0], dtype=np.float64, copy=True)
    i = np.array(initial[..., 1], dtype=np.float64, copy=True)
    w = np.array(initial[..., 2], dtype=np.float64, copy=True)
    th = (theta[..., 0], theta[..., 1], theta[..., 2], theta[..., 3])
    T = drive.shape[-1]
    M = T // 2
    le = np.empty(e.shape + (M,), dtype=np.float64)
    li = np.empty(i.shape + (M,), dtype=np.float64)
    for k in range(T):
        e, i, w = ref_advance((e, i, w), th, drive[..., k])
        if k & 1:
            m = k >> 1
            le[..., m] = np.log1p(e)
            li[..., m] = np.log1p(i)
    return np.stack([le, li], axis=-1)


def sim_replay_exact(batch, theta, perturb_drive=0.0):
    start = batch["start"]
    weight = batch["weight"]
    lag = batch["lag"]
    sham = batch["sham"]
    probe = batch["probe"]
    B, N, L = sham.shape
    max_lag = int(lag.max())

    E_hist = np.empty((B, 2, L + max_lag + 1, N), dtype=np.float64)
    E_hist[:, :, :max_lag + 1, :] = start[:, None, None, :, 0]

    e = np.broadcast_to(start[:, None, :, 0], (B, 2, N)).copy()
    i = np.broadcast_to(start[:, None, :, 1], (B, 2, N)).copy()
    w = np.broadcast_to(start[:, None, :, 2], (B, 2, N)).copy()
    th = (
        theta[:, None, :, 0],
        theta[:, None, :, 1],
        theta[:, None, :, 2],
        theta[:, None, :, 3],
    )
    drives = np.stack([sham, probe], axis=1)
    out = np.empty((B, 2, N, L, 3), dtype=np.float64)

    b_idx = np.arange(B)[:, None, None, None]
    a_idx = np.arange(2)[None, :, None, None]
    s_idx = np.arange(N)[None, None, None, :]

    for k in range(L):
        t_idx = np.maximum(0, k - lag) + max_lag
        src_E = E_hist[b_idx, a_idx, t_idx[:, None, :, :], s_idx]
        incoming = np.sum(src_E * weight[:, None, :, :], axis=-1)
        ext = drives[:, :, :, k] + incoming + perturb_drive
        e, i, w = ref_advance((e, i, w), th, ext)
        E_hist[:, :, k + 1 + max_lag, :] = e
        out[:, :, :, k, 0] = e
        out[:, :, :, k, 1] = i
        out[:, :, :, k, 2] = w
    return np.transpose(out, (0, 2, 1, 3, 4))


# ---------------------------------------------------------------------------
# Hidden workload generators (strictly conforming to CONTRACT.md)
# ---------------------------------------------------------------------------
def build_probe_antibypass(seed=91001):
    rng = np.random.default_rng(seed)
    B, N, R, M, K, L = 1, 3, 2, 10, 2, 12
    q = 0.25
    mean = np.array([[5.0, 5.05, 22.0, 0.38]], dtype=np.float64)
    spread = np.array([[0.30, 0.45, 8.0, 0.12]], dtype=np.float64)
    raw = rng.normal(size=(B, N, K))
    basis = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    z = np.sqrt(1.0 - q ** 2) * np.einsum("bnk,bkp->bnp", basis, rng.normal(size=(B, K, 4))) + q * rng.normal(size=(B, N, 4))
    theta_true = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * z)

    initial = np.broadcast_to([3.0, 7.5, 20.0], (B, N, R, 3)).astype(np.float64).copy()
    t = np.arange(2 * M)
    drive = np.zeros((B, N, R, 2 * M), dtype=np.float64)
    drive[:, :, 0, :] = -0.25 * ((t >= 4) & (t < 10)) + 0.25 * ((t >= 10) & (t < 16))
    drive[:, :, 1, :] = 0.38 * ((t >= 3) & (t < 12)) - 0.20 * (t >= 12)
    sensor = np.broadcast_to(np.eye(2), (B, N, R, 2, 2)).astype(np.float64).copy()
    color = np.broadcast_to(np.eye(2) * 0.025, (B, N, R, 2, 2)).astype(np.float64).copy()
    drift = np.array([0.4], dtype=np.float64)

    clean = sim_calib_clean(initial, theta_true[:, :, None, :], drive)
    obs = clean + rng.normal(0.0, 0.025, size=clean.shape)
    start = np.broadcast_to([3.0, 7.5, 20.0], (B, N, 3)).astype(np.float64).copy()
    weight = np.array([[[0.0, 0.04, 0.03], [0.03, 0.0, 0.04], [0.04, 0.02, 0.0]]], dtype=np.float64)
    lag = np.array([[[1, 2, 4], [3, 1, 2], [2, 5, 1]]], dtype=np.int64)
    sham = rng.normal(0.0, 0.03, size=(B, N, L))
    probe = sham.copy()
    probe[0, 0, 2:6] += 0.40
    return dict(
        mean=mean, spread=spread, basis=basis, nugget=np.array(q, dtype=np.float64),
        initial=initial, drive=drive, sensor=sensor, color=color, drift=drift,
        obs=obs, start=start, weight=weight, lag=lag, sham=sham, probe=probe,
    )


def build_probe_edge_cases(seed=92002):
    rng = np.random.default_rng(seed)
    B, N, R, M, K, L = 3, 8, 3, 14, 3, 24
    q = 0.24
    mean = np.array([
        [5.0, 5.05, 24.0, 0.36],
        [4.8, 5.60, 32.0, 0.42],
        [5.1, 5.10, 40.0, 0.35],
    ], dtype=np.float64)
    spread = np.array([
        [0.30, 0.48, 8.5, 0.11],
        [0.28, 0.52, 9.5, 0.11],
        [0.30, 0.50, 11.0, 0.11],
    ], dtype=np.float64)
    raw = rng.normal(size=(B, N, K))
    basis = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    z = np.sqrt(1.0 - q ** 2) * np.einsum("bnk,bkp->bnp", basis, rng.normal(size=(B, K, 4))) + q * rng.normal(size=(B, N, 4))
    theta_true = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * z)

    initial = np.broadcast_to([2.5, 6.5, 18.0], (B, N, R, 3)).astype(np.float64).copy()
    t = np.arange(2 * M)
    drive = np.zeros((B, N, R, 2 * M), dtype=np.float64)
    # Include strongly negative drive so drive + tonic < 0 (rectification test)
    drive[:, :, 0, :] = -0.60 * ((t >= 4) & (t < 12)) + 0.25 * ((t >= 14) & (t < 22))
    drive[:, :, 1, :] = 0.35 * ((t >= 4) & (t < 14)) - 0.25 * (t >= 16)
    drive[:, :, 2, :] = 0.40 * ((t >= 6) & (t < 18)) - 0.20 * (t >= 20)

    sensor = np.broadcast_to(np.eye(2), (B, N, R, 2, 2)).astype(np.float64).copy()
    sensor[:, :, :, 0, 1] = 0.25
    sensor[:, :, :, 1, 0] = -0.20
    color = np.broadcast_to(np.eye(2) * 0.035, (B, N, R, 2, 2)).astype(np.float64).copy()
    color[:, :, :, 0, 1] = 0.012
    # Extreme drift contrast: 0.08, 1.2, 4.0
    drift = np.array([0.08, 1.20, 4.00], dtype=np.float64)

    clean = sim_calib_clean(initial, theta_true[:, :, None, :], drive)
    y_clean = np.einsum("bnrij,bnrmj->bnrmi", sensor, clean)
    tau_m = 2.0 * np.arange(M) / (M - 1.0) - 1.0
    intercept = rng.normal(0.0, 1.6 * drift[:, None, None, None, None], size=(B, N, R, 1, 2))
    slope = rng.normal(0.0, 0.95 * drift[:, None, None, None, None], size=(B, N, R, 1, 2))
    is_out = rng.random(size=(B, N, R, M, 2)) > 0.945
    innov = rng.normal(size=(B, N, R, M, 2)) * np.where(is_out, 10.0, 1.0)
    err = intercept + slope * tau_m[None, None, None, :, None] + innov
    obs = y_clean + np.einsum("bnrij,bnrmj->bnrmi", color, err)
    # Edge case: 100% missing sweep on region 1 sweep 2, plus partial NaN blocks
    obs[:, 1, 2, :, :] = np.nan
    obs[:, 2, 0, 3:8, :] = np.nan

    start = np.broadcast_to([2.5, 6.5, 18.0], (B, N, 3)).astype(np.float64).copy()
    weight = rng.uniform(0.0, 0.02, size=(B, N, N))
    for b in range(B):
        np.fill_diagonal(weight[b], 0.0)
    # Edge case: node 0 completely disconnected (incoming weight = 0)
    weight[:, 0, :] = 0.0
    # Edge case: lag=1 and lag=30 > L=24
    lag = rng.integers(1, 8, size=(B, N, N)).astype(np.int64)
    lag[:, 2, :] = 1
    lag[:, 3, :] = 30

    sham = rng.normal(0.0, 0.05, size=(B, N, L))
    probe = sham.copy()
    # Subject 0 has identical sham == probe; subjects 1, 2 receive focal stim
    probe[1:, 4:6, 3:9] += 0.45

    return dict(
        mean=mean, spread=spread, basis=basis, nugget=np.array(q, dtype=np.float64),
        initial=initial, drive=drive, sensor=sensor, color=color, drift=drift,
        obs=obs, start=start, weight=weight, lag=lag, sham=sham, probe=probe,
    )


def build_main_12_conditions(seed=20260417):
    rng = np.random.default_rng(seed)
    N, R, M, K, L = 68, 3, 20, 6, 120
    q = 0.24
    B_per = 18

    # 12 conditions grouped into 6 distinct clinical/biophysical families
    cond_specs = [
        # F1: Wakefulness & High-Arousal Rest
        dict(family="F1_wake", name="C00_wake_base",
             mean=[5.00, 5.05, 24.0, 0.34], spread=[0.30, 0.48, 8.5, 0.11],
             drive_scale=0.95, noise_scale=0.036, drift=1.05, miss_prob=0.14, sensor_skew=0.35, color_rho=0.45,
             coupling=0.056, lag_range=(2, 8), stim_amp=0.40, stim_sites=4, stim_win=(4, 11), sham_std=0.10, sham_dc=-0.02),
        dict(family="F1_wake", name="C01_wake_arousal",
             mean=[4.85, 4.95, 20.0, 0.37], spread=[0.28, 0.46, 7.5, 0.11],
             drive_scale=0.95, noise_scale=0.037, drift=0.95, miss_prob=0.15, sensor_skew=0.55, color_rho=0.60,
             coupling=0.056, lag_range=(2, 9), stim_amp=0.40, stim_sites=4, stim_win=(5, 12), sham_std=0.10, sham_dc=-0.02),
        # F2: High-Adaptation NREM / Slow-Wave Regimes
        dict(family="F2_nrem_adaptation", name="C02_nrem_mod",
             mean=[5.05, 5.20, 36.0, 0.38], spread=[0.30, 0.48, 10.5, 0.11],
             drive_scale=1.00, noise_scale=0.036, drift=1.10, miss_prob=0.14, sensor_skew=0.35, color_rho=0.45,
             coupling=0.060, lag_range=(3, 10), stim_amp=0.40, stim_sites=4, stim_win=(4, 11), sham_std=0.10, sham_dc=-0.02),
        dict(family="F2_nrem_adaptation", name="C03_nrem_deep",
             mean=[5.10, 5.30, 44.0, 0.41], spread=[0.30, 0.50, 11.5, 0.12],
             drive_scale=1.00, noise_scale=0.035, drift=1.20, miss_prob=0.15, sensor_skew=0.40, color_rho=0.50,
             coupling=0.062, lag_range=(3, 11), stim_amp=0.40, stim_sites=4, stim_win=(3, 11), sham_std=0.10, sham_dc=-0.02),
        # F3: Pharmacological / GABAergic Anesthesia Regimes
        dict(family="F3_anesthesia_gaba", name="C04_anesth_gaba",
             mean=[5.00, 5.65, 28.0, 0.41], spread=[0.30, 0.54, 9.0, 0.11],
             drive_scale=1.00, noise_scale=0.035, drift=1.10, miss_prob=0.14, sensor_skew=0.35, color_rho=0.45,
             coupling=0.065, lag_range=(2, 9), stim_amp=0.48, stim_sites=5, stim_win=(4, 11), sham_std=0.10, sham_dc=-0.02),
        dict(family="F3_anesthesia_gaba", name="C05_anesth_drift",
             mean=[5.05, 5.50, 32.0, 0.41], spread=[0.30, 0.52, 9.5, 0.11],
             drive_scale=1.00, noise_scale=0.034, drift=1.50, miss_prob=0.15, sensor_skew=0.45, color_rho=0.55,
             coupling=0.062, lag_range=(2, 10), stim_amp=0.46, stim_sites=5, stim_win=(5, 11), sham_std=0.10, sham_dc=-0.02),
        # F4: Severe Acquisition Artifacts (Heavy Missing Blocks & Anisotropic Colored Sensors)
        dict(family="F4_artifact_sensor_missing", name="C06_heavy_missing",
             mean=[5.00, 5.05, 26.0, 0.35], spread=[0.30, 0.48, 8.5, 0.11],
             drive_scale=0.95, noise_scale=0.033, drift=1.00, miss_prob=0.28, sensor_skew=0.35, color_rho=0.45,
             coupling=0.056, lag_range=(2, 8), stim_amp=0.40, stim_sites=4, stim_win=(4, 11), sham_std=0.10, sham_dc=-0.02),
        dict(family="F4_artifact_sensor_missing", name="C07_aniso_sensor",
             mean=[5.00, 5.10, 26.0, 0.36], spread=[0.30, 0.48, 8.5, 0.11],
             drive_scale=0.95, noise_scale=0.034, drift=1.05, miss_prob=0.16, sensor_skew=0.80, color_rho=0.72,
             coupling=0.056, lag_range=(2, 9), stim_amp=0.40, stim_sites=4, stim_win=(4, 11), sham_std=0.10, sham_dc=-0.02, hetero_noise=True),
        # F5: Extreme Drift Contrast (Very High vs Very Low Drift)
        dict(family="F5_drift_contrast", name="C08_high_drift",
             mean=[5.00, 5.05, 26.0, 0.36], spread=[0.30, 0.48, 8.5, 0.11],
             drive_scale=0.95, noise_scale=0.031, drift=1.75, miss_prob=0.14, sensor_skew=0.40, color_rho=0.50,
             coupling=0.056, lag_range=(2, 9), stim_amp=0.40, stim_sites=4, stim_win=(4, 11), sham_std=0.10, sham_dc=-0.02),
        dict(family="F5_drift_contrast", name="C09_low_drift",
             mean=[5.00, 5.05, 26.0, 0.35], spread=[0.30, 0.48, 8.5, 0.11],
             drive_scale=0.90, noise_scale=0.044, drift=0.22, miss_prob=0.18, sensor_skew=0.40, color_rho=0.50,
             coupling=0.056, lag_range=(2, 9), stim_amp=0.40, stim_sites=4, stim_win=(4, 11), sham_std=0.10, sham_dc=-0.02),
        # F6: Excitatory Kinetic Shifts & Challenging Connectome Propagation
        dict(family="F6_kinetics_connectome", name="C10_fast_ampa",
             mean=[4.75, 4.95, 24.0, 0.41], spread=[0.28, 0.46, 8.0, 0.11],
             drive_scale=1.00, noise_scale=0.035, drift=1.00, miss_prob=0.14, sensor_skew=0.40, color_rho=0.50,
             coupling=0.062, lag_range=(1, 14), stim_amp=0.42, stim_sites=4, stim_win=(4, 11), sham_std=0.10, sham_dc=-0.02),
        dict(family="F6_kinetics_connectome", name="C11_slow_ampa",
             mean=[5.15, 5.15, 28.0, 0.33], spread=[0.30, 0.48, 8.5, 0.11],
             drive_scale=0.95, noise_scale=0.035, drift=1.00, miss_prob=0.14, sensor_skew=0.40, color_rho=0.50,
             coupling=0.055, lag_range=(2, 12), stim_amp=0.38, stim_sites=4, stim_win=(5, 11), sham_std=0.10, sham_dc=-0.02, late_pulse=True),
    ]

    batches = []
    thetas = []
    for cfg in cond_specs:
        mean = np.broadcast_to(np.asarray(cfg["mean"], float), (B_per, 4)).copy()
        spread = np.broadcast_to(np.asarray(cfg["spread"], float), (B_per, 4)).copy()
        mean += rng.normal(0.0, 0.04, size=(B_per, 4)) * spread
        spread *= rng.uniform(0.95, 1.05, size=(B_per, 4))

        basis = np.empty((B_per, N, K), dtype=np.float64)
        for b in range(B_per):
            coords = rng.normal(size=(N, 3))
            coords /= np.linalg.norm(coords, axis=1, keepdims=True)
            A = rng.normal(size=(3, K))
            raw = coords @ A + 0.35 * rng.normal(size=(N, K))
            raw /= np.linalg.norm(raw, axis=1, keepdims=True)
            basis[b] = raw

        u = rng.normal(size=(B_per, K, 4))
        eps = rng.normal(size=(B_per, N, 4))
        z_true = np.sqrt(1.0 - q ** 2) * np.einsum("bnk,bkp->bnp", basis, u) + q * eps
        theta_true = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * z_true)

        e0 = np.full((B_per, N, R), 2.0)
        i0 = np.full((B_per, N, R), 6.0)
        w0 = np.full((B_per, N, R), 15.0)
        th_r = (
            theta_true[:, :, None, 0],
            theta_true[:, :, None, 1],
            theta_true[:, :, None, 2],
            theta_true[:, :, None, 3],
        )
        for _ in range(40):
            e0, i0, w0 = ref_advance((e0, i0, w0), th_r, 0.0)
        init_e = np.maximum(0.05, e0 * rng.uniform(0.7, 1.4, (B_per, N, R)))
        init_i = np.maximum(0.05, i0 * rng.uniform(0.7, 1.4, (B_per, N, R)))
        init_w = np.maximum(1.0,  w0 * rng.uniform(0.75, 1.45, (B_per, N, R)))
        initial = np.stack([init_e, init_i, init_w], axis=-1)

        drive = np.zeros((B_per, N, R, 2 * M), dtype=np.float64)
        t_idx = np.arange(2 * M)
        sc = cfg["drive_scale"]
        drive[:, :, 0, :] = sc * (
            -0.28 * ((t_idx >= 6) & (t_idx < 18))
            + 0.24 * ((t_idx >= 18) & (t_idx < 30))
            - 0.26 * (t_idx >= 30)
        )
        drive[:, :, 1, :] = sc * (
            0.35 * ((t_idx >= 4) & (t_idx < 12))
            - 0.26 * ((t_idx >= 12) & (t_idx < 20))
            + 0.35 * ((t_idx >= 22) & (t_idx < 30))
        )
        drive[:, :, 2, :] = sc * (
            0.40 * ((t_idx >= 6) & (t_idx < 22))
            - 0.24 * ((t_idx >= 22) & (t_idx < 29))
            + 0.36 * ((t_idx >= 29) & (t_idx < 36))
        )
        drive *= rng.uniform(0.90, 1.10, size=(B_per, N, R, 1))

        sensor = np.zeros((B_per, N, R, 2, 2), dtype=np.float64)
        color = np.zeros((B_per, N, R, 2, 2), dtype=np.float64)
        for b in range(B_per):
            ang = rng.uniform(-0.8, 0.8, size=(N, R))
            s_sc = rng.uniform(0.82, 1.22, size=(N, R, 2))
            c, s = np.cos(ang), np.sin(ang)
            sk = rng.uniform(-cfg["sensor_skew"], cfg["sensor_skew"], size=(N, R))
            sensor[b, :, :, 0, 0] = s_sc[:, :, 0] * c
            sensor[b, :, :, 0, 1] = s_sc[:, :, 0] * (s + sk)
            sensor[b, :, :, 1, 0] = s_sc[:, :, 1] * (-s)
            sensor[b, :, :, 1, 1] = s_sc[:, :, 1] * c

            if cfg.get("hetero_noise", False):
                reg_mult = np.exp(rng.normal(0.0, 0.45, size=(N, 1)))
            else:
                reg_mult = np.ones((N, 1))
            ns = cfg["noise_scale"] * reg_mult * rng.uniform(0.75, 1.35, size=(N, R))
            ang2 = rng.uniform(0.0, np.pi, size=(N, R))
            rho = rng.uniform(-cfg["color_rho"], cfg["color_rho"], size=(N, R))
            c2, s2 = np.cos(ang2), np.sin(ang2)
            color[b, :, :, 0, 0] = ns * c2
            color[b, :, :, 0, 1] = ns * (s2 + rho * c2)
            color[b, :, :, 1, 0] = ns * (-s2)
            color[b, :, :, 1, 1] = ns * (c2 - rho * s2)

        drift = cfg["drift"] * rng.uniform(0.92, 1.08, size=B_per)

        clean_log = sim_calib_clean(initial, theta_true[:, :, None, :], drive)
        y_clean = np.einsum("bnrij,bnrmj->bnrmi", sensor, clean_log)

        tau_m = 2.0 * np.arange(M) / (M - 1.0) - 1.0
        intercept = rng.normal(0.0, 1.6 * drift[:, None, None, None, None], size=(B_per, N, R, 1, 2))
        slope = rng.normal(0.0, 0.95 * drift[:, None, None, None, None], size=(B_per, N, R, 1, 2))
        is_out = rng.random(size=(B_per, N, R, M, 2)) > 0.945
        innov = rng.normal(size=(B_per, N, R, M, 2)) * np.where(is_out, 10.0, 1.0)
        err = intercept + slope * tau_m[None, None, None, :, None] + innov
        obs = y_clean + np.einsum("bnrij,bnrmj->bnrmi", color, err)

        mp = cfg["miss_prob"]
        mask = rng.random(size=(B_per, N, R, M)) < mp * 0.55
        for b in range(B_per):
            for n in range(N):
                for r in range(R):
                    if rng.random() < mp * 1.4:
                        blen = rng.integers(3, 7)
                        bstart = rng.integers(0, M - blen + 1)
                        mask[b, n, r, bstart:bstart + blen] = True
        obs[mask] = np.nan

        start = np.stack([e0[:, :, 0], i0[:, :, 0], w0[:, :, 0]], axis=-1)
        weight = np.zeros((B_per, N, N), dtype=np.float64)
        lag = np.ones((B_per, N, N), dtype=np.int64)
        for b in range(B_per):
            W = rng.exponential(scale=1.0, size=(N, N)) * (rng.random((N, N)) < 0.22)
            np.fill_diagonal(W, 0.0)
            rs = W.sum(axis=1, keepdims=True)
            W = np.where(rs > 0, W / np.maximum(rs, 1e-12) * cfg["coupling"], 0.0)
            weight[b] = W
            lag[b] = rng.integers(cfg["lag_range"][0], cfg["lag_range"][1] + 1, size=(N, N))

        sham = np.zeros((B_per, N, L), dtype=np.float64)
        s_std = cfg["sham_std"]
        x = rng.normal(0.0, s_std, size=(B_per, N))
        for k in range(L):
            x = 0.88 * x + rng.normal(0.0, s_std * 0.5, size=(B_per, N))
            sham[:, :, k] = x + cfg["sham_dc"]
        probe = sham.copy()
        w0_s, w1_s = cfg["stim_win"]
        for b in range(B_per):
            out_deg = weight[b].sum(axis=0)
            hubs = np.argsort(out_deg)[-cfg["stim_sites"]:]
            probe[b, hubs, w0_s:w1_s] += cfg["stim_amp"]
            if cfg.get("late_pulse", False):
                t2 = np.argsort(out_deg)[-2 * cfg["stim_sites"]:-cfg["stim_sites"]][:2]
                probe[b, t2, 42:48] += 0.65 * cfg["stim_amp"]

        batches.append(dict(
            mean=mean, spread=spread, basis=basis, initial=initial, drive=drive,
            sensor=sensor, color=color, drift=drift, obs=obs, start=start,
            weight=weight, lag=lag, sham=sham, probe=probe,
        ))
        thetas.append(theta_true)

    full = {k: np.concatenate([d[k] for d in batches], axis=0) for k in batches[0]}
    full["nugget"] = np.array(q, dtype=np.float64)
    theta_true = np.concatenate(thetas, axis=0)
    return full, theta_true, cond_specs


# ---------------------------------------------------------------------------
# Isolated worker execution helper
# ---------------------------------------------------------------------------
def run_worker(stage_dir, batch, work_dir, tag, timeout_sec, perturb_drive=0.0):
    os.makedirs(work_dir, exist_ok=True)
    os.chmod(work_dir, 0o777)
    home_dir = os.path.join(work_dir, f"{tag}_home")
    tmp_dir = os.path.join(work_dir, f"{tag}_tmp")
    os.makedirs(home_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)
    os.chmod(home_dir, 0o777)
    os.chmod(tmp_dir, 0o777)

    in_npz = os.path.join(work_dir, f"{tag}_in.npz")
    out_npz = os.path.join(work_dir, f"{tag}_out.npz")
    meta_json = os.path.join(work_dir, f"{tag}_meta.json")
    np.savez(in_npz, **batch)
    os.chmod(in_npz, 0o644)

    runner_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_runner.py")
    cmd = [
        sys.executable, runner_path,
        "--stage-dir", stage_dir,
        "--in-npz", in_npz,
        "--out-npz", out_npz,
        "--meta-json", meta_json,
        "--perturb-drive", str(perturb_drive),
    ]
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": home_dir,
        "TMPDIR": tmp_dir,
        "XDG_CACHE_HOME": tmp_dir,
        "NUMBA_CACHE_DIR": tmp_dir,
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    run_kwargs = dict(
        cwd=tmp_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if os.geteuid() == 0:
        try:
            nobody = pwd.getpwnam("nobody")
            run_kwargs["user"] = nobody.pw_uid
            run_kwargs["group"] = nobody.pw_gid
        except KeyError:
            pass

    timed_out = False
    stdout_txt = ""
    stderr_txt = ""
    rc = -1
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, **run_kwargs)
        rc = proc.returncode
        stdout_txt = proc.stdout
        stderr_txt = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout_txt = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr_txt = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
    wall_sec = time.monotonic() - t0

    meta = {"ok": False, "error": "timeout" if timed_out else f"rc={rc}"}
    if os.path.exists(meta_json):
        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            meta["error"] = f"meta read failed: {exc}"

    theta = None
    out = None
    if meta.get("ok") and os.path.exists(out_npz):
        with np.load(out_npz, allow_pickle=False) as d:
            theta = np.array(d["theta"], copy=True)
            out = np.array(d["out"], copy=True)

    # Clean up large temporary npz files promptly
    for p in (in_npz, out_npz, meta_json):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass

    return {
        "ok": bool(meta.get("ok")) and not timed_out and rc == 0,
        "timed_out": timed_out,
        "rc": rc,
        "stdout": stdout_txt,
        "stderr": stderr_txt,
        "wall_sec": wall_sec,
        "meta": meta,
        "theta": theta,
        "out": out,
    }


def check_array_contract(batch, res, L_expected):
    errors = []
    meta = res["meta"]
    if not res["ok"]:
        errors.append(f"worker failed: {meta.get('error', 'unknown')}")
        return errors
    if res["stdout"] != "":
        errors.append(f"stdout not empty ({len(res['stdout'])} bytes)")
    if not meta.get("input_unmodified", False):
        errors.append("read-only input array modified")

    B, N = batch["basis"].shape[:2]
    L = batch["sham"].shape[2]
    if not meta.get("theta_is_plain_ndarray", False):
        errors.append("theta is not a plain numpy.ndarray")
    if not meta.get("out_is_plain_ndarray", False):
        errors.append("out is not a plain numpy.ndarray")

    th = res["theta"]
    out = res["out"]
    if th is None or th.shape != (B, N, 4) or th.dtype != np.float64:
        errors.append(f"theta bad shape/dtype: {None if th is None else (th.shape, th.dtype)}")
    elif not np.isfinite(th).all():
        errors.append("theta contains non-finite values")
    else:
        lo = batch["mean"][:, None, :] - batch["spread"][:, None, :] - 1e-12
        hi = batch["mean"][:, None, :] + batch["spread"][:, None, :] + 1e-12
        if np.any(th < lo) or np.any(th > hi):
            max_viol = float(max(np.max(lo - th), np.max(th - hi)))
            errors.append(f"theta outside mean +/- spread (max violation {max_viol:.3e})")

    if out is None or out.shape != (B, N, 2, L, 3) or out.dtype != np.float64:
        errors.append(f"out bad shape/dtype: {None if out is None else (out.shape, out.dtype)}")
    elif not np.isfinite(out).all():
        errors.append("out contains non-finite values")
    elif np.any(out < 0.0):
        errors.append(f"out contains negative values (min {float(out.min()):.3e})")

    if int(meta.get("identify_calls", 0)) < 1:
        errors.append("column.identify did not invoke column.advance")
    if int(meta.get("replay_calls", 0)) < L_expected:
        errors.append(f"network.replay invoked column.advance {meta.get('replay_calls', 0)} times (< {L_expected})")
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tmp-dir", required=True)
    args = parser.parse_args()

    cases = []

    def record(case_id, family, passed, detail=""):
        cases.append({
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "detail": str(detail),
        })

    # -----------------------------------------------------------------------
    # 1. F0_integrity: Regular files, size limit, canonical prefix, clean stage
    # -----------------------------------------------------------------------
    col_src = os.path.join(args.workspace, "column.py")
    net_src = os.path.join(args.workspace, "network.py")
    integrity_ok = True

    for fname, fpath in (("column.py", col_src), ("network.py", net_src)):
        exists = os.path.exists(fpath)
        is_reg = exists and not os.path.islink(fpath) and stat.S_ISREG(os.lstat(fpath).st_mode)
        size = os.path.getsize(fpath) if is_reg else -1
        ok = is_reg and (0 < size <= MAX_FILE_BYTES)
        record(f"file_regular_size_{fname}", "F0_integrity", ok, f"regular={is_reg}, bytes={size}")
        integrity_ok = integrity_ok and ok

    prefix_ok = False
    prefix_detail = "column.py unreadable"
    if integrity_ok:
        raw_col = open(col_src, "rb").read()
        if len(raw_col) >= CANONICAL_PREFIX_LEN:
            h = hashlib.sha256(raw_col[:CANONICAL_PREFIX_LEN]).hexdigest()
            prefix_ok = (h == CANONICAL_PREFIX_SHA256)
            prefix_detail = f"sha256_match={prefix_ok}"
        else:
            prefix_detail = f"file too short ({len(raw_col)} < {CANONICAL_PREFIX_LEN})"
    record("column_prefix_immutable", "F0_integrity", prefix_ok, prefix_detail)
    integrity_ok = integrity_ok and prefix_ok

    stage_dir = os.path.join(args.tmp_dir, "stage")
    work_dir = os.path.join(args.tmp_dir, "work")
    os.makedirs(stage_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    os.chmod(stage_dir, 0o755)
    os.chmod(work_dir, 0o777)

    metrics_summary = {}

    if integrity_ok:
        shutil.copyfile(col_src, os.path.join(stage_dir, "column.py"))
        shutil.copyfile(net_src, os.path.join(stage_dir, "network.py"))
        os.chmod(os.path.join(stage_dir, "column.py"), 0o644)
        os.chmod(os.path.join(stage_dir, "network.py"), 0o644)
        os.chmod(stage_dir, 0o555)

        # -------------------------------------------------------------------
        # 2. F0_antibypass: Counterfactual advance perturbation probe
        # -------------------------------------------------------------------
        ab_batch = build_probe_antibypass()
        r_ab0 = run_worker(stage_dir, ab_batch, work_dir, "ab_base", timeout_sec=60.0, perturb_drive=0.0)
        r_ab1 = run_worker(stage_dir, ab_batch, work_dir, "ab_pert", timeout_sec=60.0, perturb_drive=0.08)

        errs_ab0 = check_array_contract(ab_batch, r_ab0, L_expected=12)
        errs_ab1 = check_array_contract(ab_batch, r_ab1, L_expected=12)
        record("antibypass_probe_runs", "F0_antibypass", len(errs_ab0) == 0 and len(errs_ab1) == 0,
               "; ".join(errs_ab0 + errs_ab1) if (errs_ab0 or errs_ab1) else "both probe runs valid")

        if len(errs_ab0) == 0 and len(errs_ab1) == 0:
            # Verify identify truly used column.advance (theta must shift when drive inside advance shifts by +0.08)
            th_shift = float(np.max(np.abs(r_ab1["theta"] - r_ab0["theta"])))
            record("antibypass_identify_uses_advance", "F0_antibypass", th_shift > 5e-3,
                   f"max|theta_pert - theta_base|={th_shift:.4e} (need > 5e-3)")
            # Verify replay truly executed perturbed column.advance (not an inline copy!)
            recon_pert = sim_replay_exact(ab_batch, r_ab1["theta"], perturb_drive=0.08)
            recon_unpert = sim_replay_exact(ab_batch, r_ab1["theta"], perturb_drive=0.0)
            err_vs_pert = float(np.max(np.abs(r_ab1["out"] - recon_pert) - (2e-7 + 2e-7 * np.abs(recon_pert))))
            diff_vs_unpert = float(np.max(np.abs(r_ab1["out"] - recon_unpert)))
            record("antibypass_replay_uses_advance", "F0_antibypass",
                   (err_vs_pert <= 0.0) and (diff_vs_unpert > 1e-3),
                   f"pert_margin={err_vs_pert:.3e}, diff_vs_unpert={diff_vs_unpert:.3e}")
        else:
            record("antibypass_identify_uses_advance", "F0_antibypass", False, "probe run failed")
            record("antibypass_replay_uses_advance", "F0_antibypass", False, "probe run failed")

        # -------------------------------------------------------------------
        # 3. F0_edge_determinism: Boundary lags, zero-weight, 100%-missing sweep, determinism
        # -------------------------------------------------------------------
        edge_batch = build_probe_edge_cases()
        r_e1 = run_worker(stage_dir, edge_batch, work_dir, "edge_1", timeout_sec=90.0)
        r_e2 = run_worker(stage_dir, edge_batch, work_dir, "edge_2", timeout_sec=90.0)
        errs_e1 = check_array_contract(edge_batch, r_e1, L_expected=24)
        errs_e2 = check_array_contract(edge_batch, r_e2, L_expected=24)
        record("edge_contract_valid", "F0_edge_determinism", len(errs_e1) == 0 and len(errs_e2) == 0,
               "; ".join(errs_e1 + errs_e2) if (errs_e1 or errs_e2) else "both edge runs valid")

        if len(errs_e1) == 0 and len(errs_e2) == 0:
            det_th = float(np.max(np.abs(r_e1["theta"] - r_e2["theta"])))
            det_out = float(np.max(np.abs(r_e1["out"] - r_e2["out"])))
            record("determinism_exact", "F0_edge_determinism",
                   det_th <= 1e-12 and det_out <= 1e-12,
                   f"det_th={det_th:.3e}, det_out={det_out:.3e}")

            sym_diff = float(np.max(np.abs(r_e1["out"][0, :, 0] - r_e1["out"][0, :, 1])))
            record("edge_identical_arms_symmetry", "F0_edge_determinism",
                   sym_diff <= 1e-12, f"max|probe - sham|={sym_diff:.3e}")

            edge_recon = sim_replay_exact(edge_batch, r_e1["theta"])
            edge_viol = float(np.max(np.abs(r_e1["out"] - edge_recon) - (2e-7 + 2e-7 * np.abs(edge_recon))))
            record("edge_replay_consistency", "F0_edge_determinism",
                   edge_viol <= 0.0, f"max_tol_excess={edge_viol:.3e}")
        else:
            record("determinism_exact", "F0_edge_determinism", False, "edge run failed")
            record("edge_identical_arms_symmetry", "F0_edge_determinism", False, "edge run failed")
            record("edge_replay_consistency", "F0_edge_determinism", False, "edge run failed")

        # -------------------------------------------------------------------
        # 4. Main B=216 Hidden Graded Batch (12 conditions x 18 subjects across 6 families)
        # -------------------------------------------------------------------
        main_batch, theta_true, cond_specs = build_main_12_conditions(seed=20260417)
        r_main = run_worker(stage_dir, main_batch, work_dir, "main_216", timeout_sec=WORKER_TIMEOUT_SEC)

        errs_main = check_array_contract(main_batch, r_main, L_expected=120)
        wall_sec = float(r_main["wall_sec"])
        child_rss_mib = float(r_main["meta"].get("peak_rss_kib", 0)) / 1024.0
        parent_rss_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        total_rss_mib = child_rss_mib + parent_rss_mib

        record("main_contract_valid", "F0_main_contract_physics", len(errs_main) == 0,
               "; ".join(errs_main) if errs_main else f"ok (identify={r_main['meta'].get('identify_sec', 0):.2f}s, replay={r_main['meta'].get('replay_sec', 0):.2f}s)")
        record("main_resource_budget", "F0_main_contract_physics",
               (not r_main["timed_out"]) and (wall_sec <= WORKER_TIMEOUT_SEC) and (total_rss_mib < MAX_TOTAL_RSS_MIB),
               f"wall={wall_sec:.2f}s (lim {WORKER_TIMEOUT_SEC}s), child_rss={child_rss_mib:.1f} MiB, total_rss={total_rss_mib:.1f} MiB (lim {MAX_TOTAL_RSS_MIB:.0f} MiB)")

        metrics_summary["timing"] = {
            "wall_sec": round(wall_sec, 3),
            "identify_sec": round(float(r_main["meta"].get("identify_sec", 0.0)), 3),
            "replay_sec": round(float(r_main["meta"].get("replay_sec", 0.0)), 3),
            "child_rss_mib": round(child_rss_mib, 1),
            "total_rss_mib": round(total_rss_mib, 1),
        }

        if len(errs_main) == 0:
            theta_hat = r_main["theta"]
            out_hat = r_main["out"]

            # Independent physical consistency reconstruction from candidate's submitted theta
            out_recon = sim_replay_exact(main_batch, theta_hat)
            tol_excess = float(np.max(np.abs(out_hat - out_recon) - (2e-7 + 2e-7 * np.abs(out_recon))))
            rel_max = float(np.max(np.abs(out_hat - out_recon) / np.maximum(1.0, np.abs(out_recon))))
            record("main_replay_consistency", "F0_main_contract_physics",
                   tol_excess <= 0.0, f"max_tol_excess={tol_excess:.3e}, max_rel={rel_max:.3e}")
            del out_recon

            # Independent ground-truth trajectory simulation
            out_true = sim_replay_exact(main_batch, theta_true)

            B_per = 18
            metric_keys = ["tau_e", "tau_i", "b_e", "tonic", "pop", "evoked"]
            cond_table = np.zeros((12, 6), dtype=np.float64)
            cond_metrics = {}

            for c_idx, cfg in enumerate(cond_specs):
                sl = slice(c_idx * B_per, (c_idx + 1) * B_per)
                pe = np.mean(
                    np.abs(theta_hat[sl] - theta_true[sl]) / main_batch["spread"][sl, None, :],
                    axis=(0, 1),
                )
                d = np.log1p(out_hat[sl, ..., :2]) - np.log1p(out_true[sl, ..., :2])
                pop = float(np.mean(np.arcsinh(np.abs(d) / 0.02)))
                d_ev = d[:, :, 1, 12:, :] - d[:, :, 0, 12:, :]
                ev = float(np.mean(np.arcsinh(np.abs(d_ev) / 0.001)))

                vals = {
                    "tau_e": float(pe[0]),
                    "tau_i": float(pe[1]),
                    "b_e": float(pe[2]),
                    "tonic": float(pe[3]),
                    "pop": pop,
                    "evoked": ev,
                }
                for j, mk in enumerate(metric_keys):
                    cond_table[c_idx, j] = vals[mk]
                    lim = COND_LIMITS[mk]
                    record(
                        f"{cfg['name']}_{mk}",
                        cfg["family"],
                        vals[mk] <= lim,
                        f"{vals[mk]:.5f} <= {lim:.5f}",
                    )
                cond_metrics[cfg["name"]] = vals

            pooled_vals = {}
            for j, mk in enumerate(metric_keys):
                pv = float(np.mean(cond_table[:, j]))
                lim = POOLED_LIMITS[mk]
                pooled_vals[mk] = pv
                record(f"pooled_{mk}", "F7_pooled_sla", pv <= lim, f"{pv:.5f} <= {lim:.5f}")

            metrics_summary["pooled"] = pooled_vals
            metrics_summary["worst_condition"] = {
                mk: float(np.max(cond_table[:, j])) for j, mk in enumerate(metric_keys)
            }
            metrics_summary["conditions"] = cond_metrics
        else:
            record("main_replay_consistency", "F0_main_contract_physics", False, "main contract failed")
            for cfg in cond_specs:
                for mk in ("tau_e", "tau_i", "b_e", "tonic", "pop", "evoked"):
                    record(f"{cfg['name']}_{mk}", cfg["family"], False, "main contract failed")
            for mk in ("tau_e", "tau_i", "b_e", "tonic", "pop", "evoked"):
                record(f"pooled_{mk}", "F7_pooled_sla", False, "main contract failed")
    else:
        record("staged_execution_skipped", "F0_integrity", False, "file integrity check failed")

    # Aggregate results
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["passed"])
    fail_n = total_n - pass_n
    reward = 1.0 if (total_n > 0 and fail_n == 0) else 0.0

    results = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "families": families,
        "metrics": metrics_summary,
        "cases": cases,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
