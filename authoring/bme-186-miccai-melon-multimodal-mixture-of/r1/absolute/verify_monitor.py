#!/usr/bin/env python3
"""Independent hidden verifier for wrist monitor qualification."""

import hashlib
import json
import os
import resource
import sys
import time
import traceback

import numpy as np
from scipy import signal
from scipy.fft import rfft
import torch

WORKSPACE = "/workspace"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"

FROZEN_SHA256 = {
    "experts.py": "fc681668d2f47364f63a6bd25282ba5dc6db3147010cdc6a948b1b6ec7e8197f",
    "readout.py": "dbeacc4ef2559f33a31217d4065a9d3a7e2d1f5ad93f4fe923c4aa20ce09ed39",
}

CEILINGS = {
    "quiet_rms": (0.00134, 0.001705),
    "active_diff_mae": (0.001445, 0.00174),
    "lost_rms": (0.00472, 0.0061),
    "A_mae_scaled": (0.0209, 0.0277),
    "D_rms_clipped": (1.64, 1.99),
    "P_mae": (0.0021, 0.0029),
}

TOL_A = 1e-7
TOL_D = 1e-5
TOL_P = 2e-6
NORM_MIN = 0.25
NORM_MAX = 2.5
MAX_RSS_MIB = 1280.0

REGIMES = [
    (
        "regime_01_rapid_coupling_drift",
        "coupling_drift_and_nonlinearity",
        9300,
        dict(
            noise=0.0028,
            act_scale=0.92,
            gain_drift_frac=1.10,
            gain_lin_scale=0.42,
            R_bb_amp=0.072,
            R_tone_amp=0.085,
        ),
    ),
    (
        "regime_02_strong_nonlinear_shocks",
        "coupling_drift_and_nonlinearity",
        9301,
        dict(
            noise=0.0027,
            act_scale=0.92,
            gain_nl_scale=0.25,
            shock_amp=0.35,
            n_shocks_lo=6,
            n_shocks_hi=12,
            R_bb_amp=0.068,
        ),
    ),
    (
        "regime_03_inband_drifting_tones",
        "spectral_overlap_and_harmonics",
        9302,
        dict(
            noise=0.0028,
            act_scale=0.92,
            R_tone_amp=0.125,
            R_n_tones=3,
            R_tone_freq=(0.45, 2.9),
            gain_lag_scale=0.28,
        ),
    ),
    (
        "regime_04_high_cadence_2nd_harmonic",
        "spectral_overlap_and_harmonics",
        9303,
        dict(
            noise=0.0029,
            act_scale=0.88,
            cadence_range=(1.2, 2.65),
            h2_scale=1.22,
            active_target=0.38,
        ),
    ),
    (
        "regime_05_dense_long_dropouts",
        "telemetry_dropouts_and_glitches",
        9304,
        dict(
            noise=0.0028,
            act_scale=0.90,
            n_drops_lo=76,
            n_drops_hi=99,
            drop_len_probs=[0.08, 0.14, 0.22, 0.28, 0.28],
            active_target=0.35,
        ),
    ),
    (
        "regime_06_clustered_glitches_dropouts",
        "telemetry_dropouts_and_glitches",
        9305,
        dict(
            noise=0.0028,
            act_scale=0.90,
            n_glitches_lo=28,
            n_glitches_hi=44,
            adj_glitch_prob=0.45,
            triple_glitch_prob=0.16,
            glitch_near_drop_prob=0.40,
        ),
    ),
    (
        "regime_07_high_read_noise",
        "noise_floor_and_quiet_sensitivity",
        9306,
        dict(
            noise=0.0040,
            act_scale=0.92,
            R_bb_amp=0.062,
            active_target=0.32,
        ),
    ),
    (
        "regime_08_quiet_dominant_transport",
        "noise_floor_and_quiet_sensitivity",
        9307,
        dict(
            noise=0.0031,
            act_scale=0.90,
            active_target=0.22,
            R_bb_amp=0.090,
            R_tone_amp=0.100,
            shock_amp=0.32,
        ),
    ),
    (
        "regime_09_rapid_posture_extreme_elev",
        "posture_and_orientation_shifts",
        9308,
        dict(
            noise=0.0026,
            act_scale=0.90,
            extreme_elev=True,
            n_posture_shifts=4,
            posture_tau_lo=1.3,
            posture_tau_hi=3.5,
            posture_step_max=0.48,
        ),
    ),
    (
        "regime_10_heterogeneous_bursts",
        "posture_and_orientation_shifts",
        9309,
        dict(
            noise=0.0029,
            act_scale=0.92,
            heterogeneous=True,
            gain_drift_frac=0.80,
            shock_amp=0.30,
        ),
    ),
    (
        "regime_11_correlated_witness_drift",
        "coupled_adversarial_stress",
        9310,
        dict(
            noise=0.0030,
            act_scale=0.90,
            R_correlated=True,
            gain_drift_frac=0.85,
            gain_nl_scale=0.20,
            R_tone_amp=0.095,
        ),
    ),
    (
        "regime_12_full_combined_stress",
        "coupled_adversarial_stress",
        9311,
        dict(
            noise=0.0033,
            act_scale=0.90,
            gain_drift_frac=0.90,
            gain_nl_scale=0.22,
            shock_amp=0.32,
            n_shocks_lo=6,
            n_shocks_hi=11,
            R_tone_amp=0.095,
            n_drops_lo=59,
            n_drops_hi=84,
            adj_glitch_prob=0.35,
            glitch_near_drop_prob=0.35,
        ),
    ),
]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def peak_rss_mib():
    # ru_maxrss is in KiB on Linux
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    rss_kb = max(rss_kb, int(line.split()[1]))
    except OSError:
        pass
    return rss_kb / 1024.0


def ref_A(X):
    B, N, _ = X.shape
    M = N // 600
    A = np.empty((B, M, 5), dtype=np.float64)
    for b in range(B):
        for j in range(M):
            s = 600 * j
            e = min(s + 1200, N)
            w = X[b, s:e]
            L = e - s
            x = w[:, 0]
            y = w[:, 1]
            z = w[:, 2]
            vm = np.sqrt(x * x + y * y + z * z)
            angle = np.rad2deg(np.arcsin(np.clip(x / vm, -1.0, 1.0)))
            yf = rfft(vm - np.mean(vm))
            yf[0] = 0.0
            mag = np.abs(yf)
            df = 0.0 if np.ptp(vm) == 0.0 else int(np.argmax(mag)) * (20.0 / L)
            A[b, j, 0] = np.mean(vm)
            A[b, j, 1] = np.std(vm, ddof=1)
            A[b, j, 2] = np.mean(angle)
            A[b, j, 3] = np.std(angle, ddof=1)
            A[b, j, 4] = df
    return A


def ref_D(X):
    B, N, _ = X.shape
    M = N // 600
    D = np.full((B, M, 33, 36), -100.0, dtype=np.float64)
    for b in range(B):
        for j in range(M):
            s = 600 * j
            e = min(s + 1200, N)
            sig = np.mean(X[b, s:e], axis=1, dtype=np.float64)
            _, _, Sxx = signal.spectrogram(
                sig,
                fs=20,
                window=("tukey", 0.25),
                nperseg=64,
                noverlap=32,
                nfft=64,
                detrend="constant",
                scaling="spectrum",
                mode="psd",
            )
            log_sxx = 10.0 * np.log10(Sxx + 1e-10)
            D[b, j, :, : log_sxx.shape[1]] = log_sxx
    return D


def ref_P(A, D, fusion_ref):
    with torch.inference_mode():
        tA = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))
        tD = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32))
        out = fusion_ref(tA, tD)
    return out.detach().cpu().numpy().astype(np.float64)


def make_basis(N, step=1200):
    K = N // step + 1
    t = np.arange(N, dtype=np.float64)
    phi = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        phi[:, k] = np.maximum(0.0, 1.0 - np.abs(t - k * step) / step)
    return phi


def make_witness_channels(R):
    N = R.shape[0]
    Z = np.zeros((N, 12), dtype=np.float64)
    Z[:, 0:3] = R
    Z[1:, 3:6] = R[:-1]
    Z[2:, 6:9] = R[:-2]
    Z[:, 9:12] = R * np.abs(R) / 0.1
    return Z


def lowpass_noise(rng, N, fc, fs=20.0, order=4):
    w = rng.standard_normal(N + 400)
    sos = signal.butter(order, fc / (fs / 2.0), btype="low", output="sos")
    y = signal.sosfiltfilt(sos, w)[200 : 200 + N]
    s = np.std(y)
    return y / s if s > 1e-12 else y


def bandpass_noise(rng, N, f1, f2, fs=20.0, order=3):
    w = rng.standard_normal(N + 400)
    sos = signal.butter(order, [f1 / (fs / 2.0), f2 / (fs / 2.0)], btype="band", output="sos")
    y = signal.sosfiltfilt(sos, w)[200 : 200 + N]
    s = np.std(y)
    return y / s if s > 1e-12 else y


def make_envelope(rng, N, active_target=0.30, n_bouts=None):
    env = np.zeros(N, dtype=np.float64)
    if n_bouts is None:
        n_bouts = int(rng.integers(2, 5)) if N >= 4800 else 2
    total_active = max(int(N * active_target), min(400, N // 3))
    margin = min(180, N // 10)
    usable = N - 2 * margin
    slot = usable // n_bouts
    t = np.arange(N)
    for i in range(n_bouts):
        bout_len = int(rng.uniform(0.65, 1.35) * (total_active / n_bouts))
        bout_len = max(min(180, slot // 2), min(slot - 80, bout_len))
        start_lo = margin + i * slot
        start_hi = max(start_lo + 1, margin + (i + 1) * slot - bout_len - 40)
        st = int(rng.integers(start_lo, start_hi))
        en = min(N - 40, st + bout_len)
        ramp = int(rng.integers(25, 65))
        up = np.clip((t - st) / ramp, 0.0, 1.0)
        dn = np.clip((en - t) / ramp, 0.0, 1.0)
        w = 0.5 * (1.0 - np.cos(np.pi * np.minimum(up, dn)))
        amp = rng.uniform(0.92, 1.0) if (i % 2 == 0 or n_bouts <= 2) else rng.uniform(0.55, 1.0)
        env = np.maximum(env, amp * w)
    return np.clip(env, 0.0, 1.0)


def mechanical_path(S, R, gains, rng):
    # Each radio frame carries an independent sub-sample alignment error.
    n = len(R)
    delay = rng.integers(0,4,n//600) + rng.uniform(.10,.90,n//600)
    t = np.arange(n) - np.repeat(delay,600)
    aligned = np.column_stack([np.interp(t,np.arange(n+1)-1,np.r_[0.,r],left=0.) for r in R.T])
    force = np.einsum("ti,tij->tj",make_witness_channels(aligned),gains)

    # Integrate both mechanical memories before corrupting the receiver.
    m = signal.lfilter([.025],[1,-.975],S,axis=0,zi=.975*S[:1])[0]
    energy = ((S-m)**2).sum(axis=1)
    compression = signal.lfilter([.018],[1,-.982],energy/(energy+.038**2))
    normal = np.einsum("ij,ij->i",force,m)
    return (force + .65*normal[:,None]*m)*(1+.70*compression[:,None])


def generate_shift(cfg, seed, B=24, N=7200):
    rng = np.random.default_rng(seed)
    fs = 20.0
    t = np.arange(N, dtype=np.float64) / fs
    phi_basis = make_basis(N, 1200)
    K = phi_basis.shape[1]

    S = np.zeros((B, N, 3), dtype=np.float64)
    R = np.zeros((B, N, 3), dtype=np.float64)
    wrist = np.zeros((B, N, 3), dtype=np.float64)
    envelope = np.zeros((B, N), dtype=np.float64)
    loss_mask = np.zeros((B, N), dtype=bool)
    noise_sd = float(cfg["noise"])

    for b in range(B):
        a_tgt = cfg.get("active_target", 0.30)
        if cfg.get("heterogeneous", False):
            mode = b % 4
            if mode == 0:
                a_tgt, act_scale = 0.15, 0.50
            elif mode == 1:
                a_tgt, act_scale = 0.32, 0.90
            elif mode == 2:
                a_tgt, act_scale = 0.44, 1.30
            else:
                a_tgt, act_scale = 0.28, 0.75
        else:
            act_scale = rng.uniform(0.75, 1.25) * cfg.get("act_scale", 0.84)

        env = make_envelope(rng, N, active_target=a_tgt)
        envelope[b] = env

        v0 = rng.standard_normal(3)
        v0 /= np.linalg.norm(v0)
        if cfg.get("extreme_elev", False) and (b % 2 == 0):
            sgn = rng.choice([-1.0, 1.0])
            x_val = sgn * rng.uniform(0.84, 0.94)
            rem = np.sqrt(max(1e-4, 1.0 - x_val**2))
            ang = rng.uniform(0.0, 2.0 * np.pi)
            v0 = np.array([x_val, rem * np.cos(ang), rem * np.sin(ang)])

        drift_scale = cfg.get("posture_drift", 0.14)
        p_vec = np.zeros((N, 3), dtype=np.float64)
        for c in range(3):
            p_vec[:, c] = v0[c] + drift_scale * lowpass_noise(rng, N, 0.015, fs)
        n_shifts = cfg.get("n_posture_shifts", 2)
        dur = N / fs
        for _ in range(n_shifts):
            t0 = rng.uniform(0.08 * dur, 0.92 * dur)
            tau = rng.uniform(cfg.get("posture_tau_lo", 1.8), cfg.get("posture_tau_hi", 6.0))
            dv = rng.standard_normal(3)
            dv /= np.linalg.norm(dv)
            step_mag = rng.uniform(0.08, cfg.get("posture_step_max", 0.35))
            sigm = 1.0 / (1.0 + np.exp(-(t - t0) / tau))
            p_vec += step_mag * sigm[:, None] * dv[None, :]
        g_vec = p_vec / np.linalg.norm(p_vec, axis=1, keepdims=True)

        resp_f = rng.uniform(0.18, 0.34)
        resp_f_t = resp_f + 0.025 * lowpass_noise(rng, N, 0.02, fs)
        resp_phase = 2.0 * np.pi * np.cumsum(resp_f_t) / fs + rng.uniform(0.0, 2.0 * np.pi)
        resp_dir = rng.standard_normal(3)
        resp_dir /= np.linalg.norm(resp_dir)
        resp_amp = rng.uniform(0.0025, 0.0065) * cfg.get("rest_scale", 1.0)
        rest_sig = resp_amp * np.sin(resp_phase)[:, None] * resp_dir[None, :]
        for c in range(3):
            rest_sig[:, c] += rng.uniform(0.0008, 0.0020) * lowpass_noise(rng, N, 0.45, fs)

        f_lo, f_hi = cfg.get("cadence_range", (0.50, 2.25))
        f0 = rng.uniform(f_lo, f_hi)
        f_inst = np.clip(f0 + rng.uniform(0.08, 0.30) * lowpass_noise(rng, N, 0.04, fs), 0.4, 2.7)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / fs + rng.uniform(0.0, 2.0 * np.pi)

        base_amp = rng.uniform(0.026, 0.062) * act_scale
        h2_ratio = rng.uniform(0.20, 0.38) * cfg.get("h2_scale", 1.0)
        act_sig = np.zeros((N, 3), dtype=np.float64)
        dir1 = rng.standard_normal(3)
        dir1 /= np.linalg.norm(dir1)
        dir2 = rng.standard_normal(3)
        dir2 /= np.linalg.norm(dir2)
        for c in range(3):
            ph_c = rng.uniform(0.0, 2.0 * np.pi)
            ph2_c = rng.uniform(0.0, 2.0 * np.pi)
            osc = base_amp * (
                dir1[c] * np.sin(phase + ph_c)
                + h2_ratio * dir2[c] * np.sin(2.0 * phase + ph2_c)
            )
            irreg_fc = min(2.3, 1.1 * f_hi)
            irreg = rng.uniform(0.010, 0.024) * act_scale * bandpass_noise(rng, N, 0.25, irreg_fc, fs)
            act_sig[:, c] = env * (osc + irreg)

        S_b = g_vec + rest_sig + act_sig
        S[b] = S_b

        R_b = np.zeros((N, 3), dtype=np.float64)
        bb_amp = cfg.get("R_bb_amp", 0.055)
        tone_amp = cfg.get("R_tone_amp", 0.065)
        n_tones = cfg.get("R_n_tones", 2)
        for c in range(3):
            R_b[:, c] += bb_amp * rng.uniform(0.7, 1.3) * bandpass_noise(rng, N, 0.15, 8.8, fs, order=3)
        for _ in range(n_tones):
            tf_lo, tf_hi = cfg.get("R_tone_freq", (0.5, 5.5))
            tf0 = rng.uniform(tf_lo, tf_hi)
            tf_t = np.clip(tf0 + rng.uniform(0.15, 0.65) * lowpass_noise(rng, N, 0.03, fs), 0.25, 8.5)
            tph = 2.0 * np.pi * np.cumsum(tf_t) / fs + rng.uniform(0.0, 2.0 * np.pi)
            tdir = rng.standard_normal(3)
            tdir /= np.linalg.norm(tdir)
            R_b += (tone_amp * rng.uniform(0.6, 1.4)) * np.sin(tph)[:, None] * tdir[None, :]
        if cfg.get("R_correlated", False):
            mix = np.array([[1.0, 0.55, 0.30], [0.55, 1.0, 0.45], [0.30, 0.45, 1.0]])
            R_b = R_b @ mix.T * 0.72

        n_shocks = int(rng.integers(cfg.get("n_shocks_lo", 3), cfg.get("n_shocks_hi", 9)))
        shock_amp = cfg.get("shock_amp", 0.22)
        for _ in range(n_shocks):
            idx0 = int(rng.integers(40, max(41, N - 80)))
            sdir = rng.standard_normal(3)
            sdir /= np.linalg.norm(sdir)
            sa = shock_amp * rng.uniform(0.6, 1.5)
            tau_s = rng.uniform(0.08, 0.35)
            f_s = rng.uniform(2.0, 7.5)
            dt_s = np.arange(0, min(80, N - idx0)) / fs
            pulse = sa * np.exp(-dt_s / tau_s) * np.sin(2.0 * np.pi * f_s * dt_s + rng.uniform(0.2, 1.2))
            R_b[idx0 : idx0 + len(dt_s)] += pulse[:, None] * sdir[None, :]
        R[b] = R_b

        lin_scale = cfg.get("gain_lin_scale", 0.32)
        lag_scale = cfg.get("gain_lag_scale", 0.16)
        nl_scale = cfg.get("gain_nl_scale", 0.12)
        drift_frac = cfg.get("gain_drift_frac", 0.55)

        gains_knots = np.zeros((K, 12, 3), dtype=np.float64)
        base_g = np.zeros((12, 3), dtype=np.float64)
        base_g[0:3] = rng.uniform(-lin_scale, lin_scale, (3, 3))
        base_g[3:6] = rng.uniform(-lag_scale, lag_scale, (3, 3))
        base_g[6:9] = rng.uniform(-0.65 * lag_scale, 0.65 * lag_scale, (3, 3))
        base_g[9:12] = rng.uniform(-nl_scale, nl_scale, (3, 3))

        trend = np.zeros((12, 3), dtype=np.float64)
        trend[0:3] = rng.uniform(-lin_scale, lin_scale, (3, 3)) * drift_frac
        trend[3:6] = rng.uniform(-lag_scale, lag_scale, (3, 3)) * drift_frac
        trend[6:9] = rng.uniform(-0.65 * lag_scale, 0.65 * lag_scale, (3, 3)) * drift_frac
        trend[9:12] = rng.uniform(-nl_scale, nl_scale, (3, 3)) * drift_frac

        for k in range(K):
            u = (k / max(1, K - 1)) - 0.5
            jitter = np.zeros((12, 3), dtype=np.float64)
            jitter[0:3] = rng.normal(0.0, 0.25 * lin_scale * drift_frac, (3, 3))
            jitter[3:6] = rng.normal(0.0, 0.25 * lag_scale * drift_frac, (3, 3))
            jitter[6:9] = rng.normal(0.0, 0.20 * lag_scale * drift_frac, (3, 3))
            jitter[9:12] = rng.normal(0.0, 0.25 * nl_scale * drift_frac, (3, 3))
            gains_knots[k] = base_g + u * trend + jitter

        gains_t = np.einsum("tk,kmc->tmc", phi_basis, gains_knots)
        pickup = mechanical_path(S_b,R_b,gains_t,rng)

        eps = rng.normal(0.0, noise_sd, size=(N, 3))

        glitches = np.zeros((N, 3), dtype=np.float64)
        scale_n = N / 7200.0
        n_glitches = max(2, int(round(rng.integers(cfg.get("n_glitches_lo", 14), cfg.get("n_glitches_hi", 28)) * scale_n)))
        glitch_idx = []
        for _ in range(n_glitches):
            gi = int(rng.integers(5, N - 5))
            glitch_idx.append(gi)
            if rng.random() < cfg.get("adj_glitch_prob", 0.25) and gi + 1 < N - 5:
                glitch_idx.append(gi + 1)
                if rng.random() < cfg.get("triple_glitch_prob", 0.06) and gi + 2 < N - 5:
                    glitch_idx.append(gi + 2)
        for gi in sorted(set(glitch_idx)):
            gdir = rng.standard_normal(3)
            gdir /= np.linalg.norm(gdir)
            glitches[gi] = rng.uniform(0.08, 0.48) * gdir

        n_drops = max(2, int(round(rng.integers(cfg.get("n_drops_lo", 46), cfg.get("n_drops_hi", 68)) * scale_n)))
        len_probs = cfg.get("drop_len_probs", [0.30, 0.25, 0.20, 0.15, 0.10])
        mask_b = np.zeros(N, dtype=bool)
        for _ in range(n_drops):
            dlen = int(rng.choice([1, 2, 3, 4, 5], p=len_probs))
            di = int(rng.integers(12, N - 12 - dlen))
            if np.any(mask_b[di - 2 : di + dlen + 2]):
                continue
            mask_b[di : di + dlen] = True
            if rng.random() < cfg.get("glitch_near_drop_prob", 0.20):
                side = rng.choice([-1, dlen])
                gi = di + side
                if 5 <= gi < N - 5 and not mask_b[gi]:
                    gdir = rng.standard_normal(3)
                    gdir /= np.linalg.norm(gdir)
                    glitches[gi] = rng.uniform(0.10, 0.45) * gdir

        loss_mask[b] = mask_b
        y_b = S_b + pickup + eps + glitches
        y_b[mask_b] = np.nan
        wrist[b] = y_b

    return S, R, wrist, noise_sd, envelope, loss_mask


def compute_shift_metrics(X, A, D, P, S, A_star, D_star, P_star, env, loss_mask):
    E = X - S
    q_mask = env < 0.05
    quiet_rms = float(np.sqrt(np.mean(E[q_mask] ** 2)))

    act_pair = (env[:, 1:] > 0.85) & (env[:, :-1] > 0.85)
    act_pair &= ~(loss_mask[:, 1:] | loss_mask[:, :-1])
    dE = E[:, 1:, :] - E[:, :-1, :]
    active_diff_mae = float(np.mean(np.abs(dE[act_pair])))

    lost_rms = float(np.sqrt(np.mean(E[loss_mask] ** 2)))

    scales = np.array([0.005, 0.005, 0.3, 0.3, 5.0], dtype=np.float64)
    A_mae_scaled = float(np.mean(np.abs((A - A_star) / scales)))

    D_rms_clipped = float(np.sqrt(np.mean((np.maximum(D, -75.0) - np.maximum(D_star, -75.0)) ** 2)))
    P_mae = float(np.mean(np.abs(P - P_star)))
    return {
        "quiet_rms": quiet_rms,
        "active_diff_mae": active_diff_mae,
        "lost_rms": lost_rms,
        "A_mae_scaled": A_mae_scaled,
        "D_rms_clipped": D_rms_clipped,
        "P_mae": P_mae,
    }


class InstrumentationTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.restore_calls = []
        self.feat_calls = 0
        self.spec_calls = 0
        self.fusion_calls = []


def validate_call_contract(out, B, N, tracker, fusion_ref):
    M = N // 600
    errors = []
    if not isinstance(out, tuple) or len(out) != 4:
        return False, ["Monitor did not return a 4-tuple (X, A, D, P)"], None

    X, A, D, P = out
    expected_shapes = [
        ("X", X, (B, N, 3)),
        ("A", A, (B, M, 5)),
        ("D", D, (B, M, 33, 36)),
        ("P", P, (B, M, 4)),
    ]
    for name, arr, shp in expected_shapes:
        if not isinstance(arr, np.ndarray):
            errors.append(f"{name} is not a numpy.ndarray ({type(arr).__name__})")
            continue
        if arr.dtype != np.float64:
            errors.append(f"{name} dtype is {arr.dtype}, expected float64")
        if arr.shape != shp:
            errors.append(f"{name} shape is {arr.shape}, expected {shp}")
        if not np.isfinite(arr).all():
            errors.append(f"{name} contains non-finite values")
    if errors:
        return False, errors, None

    # Norm bounds
    norms = np.linalg.norm(X, axis=-1)
    min_n, max_n = float(norms.min()), float(norms.max())
    if min_n < NORM_MIN or max_n > NORM_MAX:
        errors.append(f"X norm out of [{NORM_MIN}, {NORM_MAX}]: [{min_n:.6f}, {max_n:.6f}]")

    # Entry-point instrumentation checks
    if len(tracker.restore_calls) != 1:
        errors.append(f"preprocess.restore called {len(tracker.restore_calls)} times (expected 1)")
    else:
        r_out = tracker.restore_calls[0]
        if not isinstance(r_out, np.ndarray) or r_out.shape != X.shape:
            errors.append("preprocess.restore return shape/type mismatch")
        elif r_out.dtype != np.float64 or not np.allclose(r_out, X, rtol=0, atol=1e-12):
            errors.append("returned X differs from preprocess.restore output")

    if tracker.feat_calls < 1:
        errors.append("preprocess.compute_window_features was not called")
    if tracker.spec_calls < 1:
        errors.append("preprocess.create_spectrogram was not called")

    if len(tracker.fusion_calls) < 1:
        errors.append("readout.Fusion.forward was not called")
    else:
        last_f = tracker.fusion_calls[-1]
        if last_f["training"]:
            errors.append("readout.Fusion was called in training mode instead of eval mode")
        if last_f["x_device"] != "cpu" or last_f["img_device"] != "cpu":
            errors.append(f"readout.Fusion inputs not on CPU: {last_f['x_device']}, {last_f['img_device']}")
        if last_f["x_dtype"] != "torch.float32" or last_f["img_dtype"] != "torch.float32":
            errors.append(f"readout.Fusion inputs not float32: {last_f['x_dtype']}, {last_f['img_dtype']}")
        if last_f["x_shape"] != (B, M, 5) or last_f["img_shape"] != (B, M, 33, 36):
            errors.append(
                f"readout.Fusion input shapes {last_f['x_shape']}, {last_f['img_shape']} != {(B, M, 5)}, {(B, M, 33, 36)}"
            )
        if not (np.array_equal(last_f["x"], A.astype(np.float32))
                and np.array_equal(last_f["img"], D.astype(np.float32))):
            errors.append("Fusion inputs differ from returned views cast to float32")
        f_out = last_f["out"]
        if f_out.shape != P.shape or not np.allclose(f_out, P, rtol=0, atol=1e-12):
            errors.append("returned P does not match last readout.Fusion output converted to float64")

    # Recomputation consistency from X
    A_rec = ref_A(X)
    D_rec = ref_D(X)
    P_rec = ref_P(A_rec, D_rec, fusion_ref)

    diff_A = float(np.max(np.abs(A - A_rec)))
    diff_D = float(np.max(np.abs(D - D_rec)))
    diff_P = float(np.max(np.abs(P - P_rec)))
    if diff_A > TOL_A:
        errors.append(f"A consistency error {diff_A:.3e} > {TOL_A:.1e}")
    if diff_D > TOL_D:
        errors.append(f"D consistency error {diff_D:.3e} > {TOL_D:.1e}")
    if diff_P > TOL_P:
        errors.append(f"P consistency error {diff_P:.3e} > {TOL_P:.1e}")

    cons = {
        "max_abs_A": diff_A,
        "max_abs_D": diff_D,
        "max_abs_P": diff_P,
        "min_norm": min_n,
        "max_norm": max_n,
        "restore_calls": len(tracker.restore_calls),
        "feat_calls": tracker.feat_calls,
        "spec_calls": tracker.spec_calls,
        "fusion_calls": len(tracker.fusion_calls),
    }
    return len(errors) == 0, errors, cons


def write_outputs(results, reward):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(REWARD_PATH, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    t_start = time.time()
    cases = []
    families = {}

    def add_case(name, family, passed, details):
        cases.append({"name": name, "family": family, "pass": bool(passed), "details": details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Verify frozen files byte-for-byte BEFORE importing workspace modules
    frozen_ok = True
    frozen_details = {}
    for fname, expected in FROZEN_SHA256.items():
        fpath = os.path.join(WORKSPACE, fname)
        if not os.path.isfile(fpath):
            frozen_ok = False
            frozen_details[fname] = "missing"
        else:
            actual = file_sha256(fpath)
            match = actual == expected
            frozen_details[fname] = {"expected": expected, "actual": actual, "match": match}
            if not match:
                frozen_ok = False
    add_case("frozen_files_sha256", "integrity_and_contract", frozen_ok, frozen_details)

    if not frozen_ok:
        total = len(cases)
        passed = sum(1 for c in cases if c["pass"])
        results = {
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.time() - t_start, 3),
        }
        write_outputs(results, 0.0)
        return

    # 2. Import preprocess and readout, install instrumentation BEFORE importing model
    sys.path.insert(0, WORKSPACE)
    tracker = InstrumentationTracker()
    try:
        import preprocess
        import readout

        # Build independent reference Fusion instance before wrapping class forward
        fusion_ref = readout.Fusion().eval()
        fusion_ref_hash = state_dict_sha256(fusion_ref)

        orig_restore = preprocess.restore
        orig_feat = preprocess.compute_window_features
        orig_spec = preprocess.create_spectrogram
        orig_fusion_forward = readout.Fusion.forward

        def wrapped_restore(*args, **kwargs):
            res = orig_restore(*args, **kwargs)
            tracker.restore_calls.append(res.copy() if isinstance(res, np.ndarray) else res)
            return res

        def wrapped_feat(*args, **kwargs):
            tracker.feat_calls += 1
            return orig_feat(*args, **kwargs)

        def wrapped_spec(*args, **kwargs):
            tracker.spec_calls += 1
            return orig_spec(*args, **kwargs)

        def wrapped_fusion_forward(self, *args, **kwargs):
            if self is fusion_ref:
                return orig_fusion_forward(self, *args, **kwargs)
            x_in = args[0] if len(args) > 0 else kwargs.get("x")
            img_in = args[1] if len(args) > 1 else kwargs.get("img")
            out = orig_fusion_forward(self, *args, **kwargs)
            tracker.fusion_calls.append(
                {
                    "x": x_in.detach().cpu().numpy().copy(),
                    "img": img_in.detach().cpu().numpy().copy(),
                    "training": bool(self.training),
                    "x_device": x_in.device.type if isinstance(x_in, torch.Tensor) else type(x_in).__name__,
                    "img_device": img_in.device.type if isinstance(img_in, torch.Tensor) else type(img_in).__name__,
                    "x_dtype": str(x_in.dtype) if isinstance(x_in, torch.Tensor) else type(x_in).__name__,
                    "img_dtype": str(img_in.dtype) if isinstance(img_in, torch.Tensor) else type(img_in).__name__,
                    "x_shape": tuple(x_in.shape) if isinstance(x_in, torch.Tensor) else None,
                    "img_shape": tuple(img_in.shape) if isinstance(img_in, torch.Tensor) else None,
                    "out": out.detach().cpu().numpy().astype(np.float64) if isinstance(out, torch.Tensor) else None,
                    "weights_hash": state_dict_sha256(self),
                }
            )
            return out

        preprocess.restore = wrapped_restore
        preprocess.compute_window_features = wrapped_feat
        preprocess.create_spectrogram = wrapped_spec
        readout.Fusion.forward = wrapped_fusion_forward

        import model

        monitor = model.Monitor().eval()
        add_case("module_import_and_init", "integrity_and_contract", True, {"status": "ok"})
    except Exception as exc:
        add_case(
            "module_import_and_init",
            "integrity_and_contract",
            False,
            {"error": str(exc), "traceback": traceback.format_exc(limit=8)},
        )
        total = len(cases)
        passed = sum(1 for c in cases if c["pass"])
        results = {
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.time() - t_start, 3),
        }
        write_outputs(results, 0.0)
        return

    # 3. Probe shift (B=2, N=2400) with extreme elevation + witness + glitches + dropouts
    probe_cfg = dict(
        noise=0.0030,
        act_scale=0.80,
        extreme_elev=True,
        gain_drift_frac=0.75,
        gain_nl_scale=0.16,
        shock_amp=0.25,
    )
    S_p, R_p, wrist_p, noise_p, _, _ = generate_shift(probe_cfg, seed=479007, B=2, N=2400)
    probe_before = None
    try:
        tracker.reset()
        out_p = monitor(wrist_p.copy(), R_p.copy(), float(noise_p))
        ok_p, errs_p, cons_p = validate_call_contract(out_p, 2, 2400, tracker, fusion_ref)
        weights_ok = all(fc["weights_hash"] == fusion_ref_hash for fc in tracker.fusion_calls)
        if not weights_ok:
            ok_p = False
            errs_p.append("Fusion state_dict altered from frozen weights")
        if ok_p:
            probe_before = tuple(arr.copy() for arr in out_p)
        add_case(
            "probe_edge_and_contract",
            "integrity_and_contract",
            ok_p,
            {"errors": errs_p, "consistency": cons_p},
        )
    except Exception as exc:
        add_case(
            "probe_edge_and_contract",
            "integrity_and_contract",
            False,
            {"error": str(exc), "traceback": traceback.format_exc(limit=8)},
        )

    # 4. Evaluate all 12 hidden regimes on the SAME Monitor().eval() instance
    regime_metrics = []
    all_regimes_executed = True
    for name, family, seed, cfg in REGIMES:
        t_r = time.time()
        S, R, wrist, noise_sd, env, lmask = generate_shift(cfg, seed=seed+470000, B=24, N=7200)
        A_star = ref_A(S)
        D_star = ref_D(S)
        P_star = ref_P(A_star, D_star, fusion_ref)

        try:
            tracker.reset()
            out = monitor(wrist.copy(), R.copy(), float(noise_sd))
            ok_c, errs_c, cons_c = validate_call_contract(out, 24, 7200, tracker, fusion_ref)
            weights_ok = all(fc["weights_hash"] == fusion_ref_hash for fc in tracker.fusion_calls)
            if not weights_ok:
                ok_c = False
                errs_c.append("Fusion state_dict altered from frozen weights")
            if cons_c is None:
                all_regimes_executed = False
                add_case(
                    name,
                    family,
                    False,
                    {"errors": errs_c, "consistency": cons_c, "sec": round(time.time() - t_r, 3)},
                )
                continue

            X, A, D, P = out
            metrics = compute_shift_metrics(X, A, D, P, S, A_star, D_star, P_star, env, lmask)
            regime_metrics.append(metrics)

            indiv_failures = []
            for mk, (_, ic) in CEILINGS.items():
                if metrics[mk] > ic:
                    indiv_failures.append(f"{mk}={metrics[mk]:.6g} > {ic:.6g}")
            passed_r = ok_c and not indiv_failures
            add_case(
                name,
                family,
                passed_r,
                {
                    "errors": errs_c,
                    "metrics": {k: v for k, v in metrics.items()},
                    "individual_failures": indiv_failures,
                    "consistency": cons_c,
                    "sec": round(time.time() - t_r, 3),
                },
            )
        except Exception as exc:
            all_regimes_executed = False
            add_case(
                name,
                family,
                False,
                {
                    "error": str(exc),
                    "traceback": traceback.format_exc(limit=8),
                    "sec": round(time.time() - t_r, 3),
                },
            )

    # 5. Aggregate unweighted mean ceilings across the 12 shifts
    if all_regimes_executed and len(regime_metrics) == len(REGIMES):
        for mk, (mc, ic) in CEILINGS.items():
            vals = [m[mk] for m in regime_metrics]
            mean_v = float(np.mean(vals))
            max_v = float(np.max(vals))
            ok_m = mean_v <= mc
            add_case(
                f"mean_{mk}",
                "aggregate_mean_ceilings",
                ok_m,
                {
                    "mean": mean_v,
                    "mean_ceiling": mc,
                    "headroom_pct": round((1.0 - mean_v / mc) * 100.0, 2),
                    "max_shift": max_v,
                    "individual_ceiling": ic,
                },
            )
    else:
        for mk, (mc, ic) in CEILINGS.items():
            add_case(
                f"mean_{mk}",
                "aggregate_mean_ceilings",
                False,
                {"error": f"Only {len(regime_metrics)}/{len(REGIMES)} regimes produced valid outputs"},
            )

    # 6. Determinism & zero cross-call calibration/state leakage check
    if probe_before is not None:
        try:
            tracker.reset()
            out_p2 = monitor(wrist_p.copy(), R_p.copy(), float(noise_p))
            ok_p2, errs_p2, _ = validate_call_contract(out_p2, 2, 2400, tracker, fusion_ref)
            if any(fc["weights_hash"] != fusion_ref_hash for fc in tracker.fusion_calls):
                ok_p2 = False
                errs_p2.append("Frozen Fusion weights changed")
            if ok_p2:
                diffs = [float(np.max(np.abs(a - b))) for a, b in zip(probe_before, out_p2)]
                det_ok = max(diffs) <= 1e-12
                add_case(
                    "determinism_and_statelessness",
                    "integrity_and_contract",
                    det_ok,
                    {"max_abs_diffs_XADP": diffs},
                )
            else:
                add_case(
                    "determinism_and_statelessness",
                    "integrity_and_contract",
                    False,
                    {"errors": errs_p2},
                )
        except Exception as exc:
            add_case(
                "determinism_and_statelessness",
                "integrity_and_contract",
                False,
                {"error": str(exc)},
            )
    else:
        add_case(
            "determinism_and_statelessness",
            "integrity_and_contract",
            False,
            {"error": "Initial probe failed"},
        )

    # 7. Resource & memory budget check
    rss_mib = peak_rss_mib()
    mem_ok = rss_mib <= MAX_RSS_MIB
    add_case(
        "memory_budget_rss",
        "integrity_and_contract",
        mem_ok,
        {"peak_rss_mib": round(rss_mib, 2), "limit_mib": MAX_RSS_MIB},
    )

    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        "peak_rss_mib": round(rss_mib, 2),
        "elapsed_sec": round(time.time() - t_start, 3),
    }
    write_outputs(results, reward)


if __name__ == "__main__":
    main()
