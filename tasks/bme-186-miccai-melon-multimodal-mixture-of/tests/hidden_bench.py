#!/usr/bin/env python3
"""Independent blind hidden verifier for wrist monitor qualification."""

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fft import rfft
import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

EXPECTED_SHA256 = {
    "experts.py": "fc681668d2f47364f63a6bd25282ba5dc6db3147010cdc6a948b1b6ec7e8197f",
    "readout.py": "dbeacc4ef2559f33a31217d4065a9d3a7e2d1f5ad93f4fe923c4aa20ce09ed39",
}

MEAN_CEILINGS = {
    "quiet_rms": 0.00134,
    "active_de": 0.123,
    "loss_rms": 0.55,
    "a_mae": 0.0209,
    "d_rms": 1.64,
    "p_mae": 0.0021,
}

INDIV_CEILINGS = {
    "quiet_rms": 0.001705,
    "active_de": 0.15,
    "loss_rms": 0.65,
    "a_mae": 0.0277,
    "d_rms": 1.99,
    "p_mae": 0.0029,
}

TIME_LIMIT_SEC = 540.0
RSS_LIMIT_MIB = 1280.0
FS = 20.0
A_SCALES = np.array([0.005, 0.005, 0.3, 0.3, 5.0], dtype=np.float64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_peak_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kib = int(line.split()[1])
                    return kib / 1024.0
    except OSError:
        pass
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def reference_views(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute reference A and D from X strictly per CONTRACT.md."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    B, N, C = X.shape
    assert C == 3 and N % 600 == 0
    M = N // 600
    A = np.empty((B, M, 5), dtype=np.float64)
    D = np.full((B, M, 33, 36), -100.0, dtype=np.float64)
    tukey_win = signal.get_window(("tukey", 0.25), 64, fftbins=True)

    for b in range(B):
        for j in range(M):
            start = 600 * j
            end = min(start + 1200, N)
            win = np.ascontiguousarray(X[b, start:end, :], dtype=np.float64)
            L = end - start

            x = np.ascontiguousarray(win[:, 0], dtype=np.float64)
            y = np.ascontiguousarray(win[:, 1], dtype=np.float64)
            z = np.ascontiguousarray(win[:, 2], dtype=np.float64)
            vm = np.sqrt(x * x + y * y + z * z)
            vm_mean = float(np.mean(vm))
            vm_std = float(np.std(vm, ddof=1))

            ratio = np.clip(x / vm, -1.0, 1.0)
            angle = np.rad2deg(np.arcsin(ratio))
            ang_mean = float(np.mean(angle))
            ang_std = float(np.std(angle, ddof=1))

            yf = rfft(vm - vm_mean)
            yf[0] = 0.0
            mag = np.abs(yf)
            if float(np.max(mag)) == 0.0:
                df = 0.0
            else:
                idx = int(np.argmax(mag))
                df = float(idx) * (FS / float(L))

            A[b, j, 0] = vm_mean
            A[b, j, 1] = vm_std
            A[b, j, 2] = ang_mean
            A[b, j, 3] = ang_std
            A[b, j, 4] = df

            sig = np.ascontiguousarray(np.mean(win, axis=1), dtype=np.float64)
            _, _, Sxx = signal.spectrogram(
                sig,
                fs=FS,
                window=tukey_win,
                nperseg=64,
                noverlap=32,
                nfft=64,
                detrend="constant",
                return_onesided=True,
                scaling="spectrum",
                mode="psd",
            )
            spec = 10.0 * np.log10(Sxx + 1e-10)
            D[b, j, :, : spec.shape[1]] = spec

    return A, D


def reference_readout(ref_fusion: torch.nn.Module, A: np.ndarray, D: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        ta = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))
        td = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32))
        out = ref_fusion(ta, td)
    return out.detach().cpu().numpy().astype(np.float64, copy=True)


# ---------------------------------------------------------------------------
# Independent Synthetic Physical Bench Generator (12 Adversarial Regimes)
# ---------------------------------------------------------------------------

def _smooth_bandlimited(rng: np.random.Generator, n: int, f_low: float, f_high: float) -> np.ndarray:
    """Zero-phase FFT-shaped smooth real signal of length n with unit RMS."""
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    spec = rng.standard_normal(freqs.shape) + 1j * rng.standard_normal(freqs.shape)
    spec[0] = 0.0
    if n % 2 == 0:
        spec[-1] = spec[-1].real
    # Smooth cosine-tapered bandpass
    mask = np.zeros_like(freqs)
    if f_low <= 0.0:
        lo_taper = np.ones_like(freqs)
    else:
        lo_w = max(0.05, 0.25 * f_low)
        lo_taper = np.clip((freqs - (f_low - lo_w)) / (2.0 * lo_w), 0.0, 1.0)
        lo_taper = 0.5 - 0.5 * np.cos(np.pi * lo_taper)
    hi_w = max(0.10, 0.15 * f_high)
    hi_taper = np.clip(((f_high + hi_w) - freqs) / (2.0 * hi_w), 0.0, 1.0)
    hi_taper = 0.5 - 0.5 * np.cos(np.pi * hi_taper)
    mask = lo_taper * hi_taper
    mask[0] = 0.0
    y = np.fft.irfft(spec * mask, n=n)
    sd = float(np.std(y))
    if sd > 1e-12:
        y /= sd
    return y


def _build_envelope(rng: np.random.Generator, n: int, active_frac: float,
                    n_bouts_range: tuple[int, int], bursty: bool = False) -> np.ndarray:
    """Smooth movement envelope in [0, 1] with clean quiet (<0.05) and active (>0.85) segments."""
    env = np.zeros(n, dtype=np.float64)
    if active_frac <= 0.0:
        return env
    n_bouts = int(rng.integers(n_bouts_range[0], n_bouts_range[1] + 1))
    total_active = int(round(active_frac * n))
    if n_bouts <= 0 or total_active < 120:
        return env

    # Place non-overlapping bouts with clean margins
    slot = n // n_bouts
    for idx in range(n_bouts):
        slot_start = idx * slot + 30
        slot_end = (idx + 1) * slot - 30
        max_len = max(80, slot_end - slot_start - 40)
        target_len = int(np.clip(total_active / n_bouts * rng.uniform(0.7, 1.3), 80, max_len))
        if bursty:
            target_len = int(np.clip(target_len * 0.75, 70, max_len))
        ramp = int(rng.integers(24, 50)) if not bursty else int(rng.integers(14, 28))
        if 2 * ramp + 30 >= target_len:
            ramp = max(12, target_len // 4)
        start = int(rng.integers(slot_start, max(slot_start + 1, slot_end - target_len)))
        end = min(n - 20, start + target_len)
        L = end - start
        if L <= 2 * ramp + 10:
            continue
        seg = np.ones(L, dtype=np.float64)
        t_up = np.linspace(0.0, np.pi, ramp, endpoint=False)
        t_dn = np.linspace(0.0, np.pi, ramp, endpoint=False)
        seg[:ramp] = 0.5 * (1.0 - np.cos(t_up))
        seg[-ramp:] = 0.5 * (1.0 + np.cos(t_dn))
        env[start:end] = np.maximum(env[start:end], seg)
    return np.clip(env, 0.0, 1.0)


def _generate_clean_burst(rng: np.random.Generator, n: int, cfg: dict, burst_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean wrist acceleration S (n, 3) including gravity, and movement envelope (n,)."""
    t = np.arange(n, dtype=np.float64) / FS

    # Determine burst activity level (allows mixed-shift burst diversity)
    if cfg.get("mixed_bursts", False):
        mode = burst_idx % 4
        if mode == 0:
            active_frac = rng.uniform(0.0, 0.05)
            act_amp = rng.uniform(0.015, 0.028)
        elif mode == 1:
            active_frac = rng.uniform(0.18, 0.32)
            act_amp = rng.uniform(0.028, 0.045)
        elif mode == 2:
            active_frac = rng.uniform(0.38, 0.55)
            act_amp = rng.uniform(0.045, 0.070)
        else:
            active_frac = rng.uniform(0.55, 0.75)
            act_amp = rng.uniform(0.065, 0.095)
    else:
        lo_f, hi_f = cfg["active_frac_range"]
        active_frac = float(rng.uniform(lo_f, hi_f))
        lo_a, hi_a = cfg["active_amp_range"]
        act_amp = float(rng.uniform(lo_a, hi_a))

    env = _build_envelope(
        rng,
        n,
        active_frac=active_frac,
        n_bouts_range=cfg["n_bouts_range"],
        bursty=cfg.get("bursty", False),
    )

    # 1. Smooth 3D orientation / gravity vector (unit norm)
    posture_rate = cfg.get("posture_rate", 0.012)
    posture_amp = cfg.get("posture_amp", 0.08)
    base_dir = rng.standard_normal(3)
    base_dir /= np.linalg.norm(base_dir)
    # Build two smooth orthogonal basis vectors
    tmp = np.array([1.0, 0.0, 0.0]) if abs(base_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(base_dir, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(base_dir, e1)

    if cfg.get("large_posture_sweeps", False):
        # Smooth full-burst 3D re-orientations rotating m[t] strongly while keeping
        # 60 s window elevation SD in physical bench readout range
        f1 = rng.uniform(0.0018, 0.0042)
        f2 = rng.uniform(0.0022, 0.0055)
        ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
        theta = rng.uniform(-0.85, 0.85) + 0.50 * np.sin(2.0 * np.pi * f1 * t + ph1)
        theta += 0.08 * _smooth_bandlimited(rng, n, 0.003, 0.025)
        theta = np.clip(theta, -1.30, 1.30)
        phi = rng.uniform(-np.pi, np.pi) + 1.10 * np.sin(2.0 * np.pi * f2 * t + ph2)
        phi += 0.15 * _smooth_bandlimited(rng, n, 0.003, 0.025)
        g_vec = np.stack([
            np.sin(theta),
            np.cos(theta) * np.cos(phi),
            np.cos(theta) * np.sin(phi),
        ], axis=-1)
    else:
        d1 = posture_amp * _smooth_bandlimited(rng, n, 0.002, posture_rate)
        d2 = posture_amp * _smooth_bandlimited(rng, n, 0.002, posture_rate)
        # Add mild posture wobble during active bouts
        d1 += 0.09 * env * _smooth_bandlimited(rng, n, 0.025, 0.14)
        d2 += 0.09 * env * _smooth_bandlimited(rng, n, 0.025, 0.14)
        g_raw = base_dir[None, :] + d1[:, None] * e1[None, :] + d2[:, None] * e2[None, :]
        g_vec = g_raw / np.linalg.norm(g_raw, axis=-1, keepdims=True)

    # 2. Respiratory excursion (smooth ~0.18-0.34 Hz, gives clean quiet dominant frequency)
    f_resp = float(rng.uniform(0.19, 0.34))
    resp_phase = 2.0 * np.pi * f_resp * t + 0.12 * np.sin(2.0 * np.pi * 0.015 * t + rng.uniform(0, 6.28))
    resp_amp = float(rng.uniform(0.0040, 0.0075))
    # Align primarily with gravity + mild cross-axis so VM has clean respiratory peak
    resp_axis = 0.80 * g_vec + 0.20 * (e1[None, :] * np.cos(0.02 * t)[:, None] + e2[None, :] * np.sin(0.02 * t)[:, None])
    resp_axis /= np.linalg.norm(resp_axis, axis=-1, keepdims=True)
    a_resp = resp_amp * np.sin(resp_phase)[:, None] * resp_axis

    # 3. Small smooth rest micro-movements (strictly < 0.65 Hz)
    rest_amp = float(rng.uniform(0.0014, 0.0030))
    a_rest = np.stack([
        rest_amp * _smooth_bandlimited(rng, n, 0.04, 0.52) for _ in range(3)
    ], axis=-1) * (1.0 - 0.5 * env)[:, None]

    # 4. Active wrist acceleration: cadence [0.4, 2.7] Hz + 2nd harmonic + smooth irregular
    f_lo, f_hi = cfg["cadence_range"]
    f_c0 = float(rng.uniform(f_lo, f_hi))
    f_drift = 0.08 * (f_hi - f_lo + 0.4) * _smooth_bandlimited(rng, n, 0.008, 0.06)
    f_inst = np.clip(f_c0 + f_drift, 0.42, 2.68)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / FS + rng.uniform(0.0, 2.0 * np.pi)

    amp_mod = 1.0 + 0.22 * _smooth_bandlimited(rng, n, 0.01, 0.08)
    amp_mod = np.clip(amp_mod, 0.55, 1.45)

    h2_ratio = float(rng.uniform(*cfg.get("h2_ratio_range", (0.22, 0.38))))
    irreg_ratio = float(rng.uniform(*cfg.get("irreg_ratio_range", (0.22, 0.42))))

    a_act = np.zeros((n, 3), dtype=np.float64)
    ax_weights = rng.uniform(0.45, 1.15, size=3)
    ax_weights /= np.linalg.norm(ax_weights) / np.sqrt(3.0)
    ph_offsets = rng.uniform(0.0, 2.0 * np.pi, size=3)
    ph2_offsets = rng.uniform(0.0, 2.0 * np.pi, size=3)
    for ax in range(3):
        c1 = np.sin(phase + ph_offsets[ax])
        c2 = h2_ratio * np.sin(2.0 * phase + ph2_offsets[ax])
        irr = irreg_ratio * _smooth_bandlimited(rng, n, 0.30, min(3.4, f_hi + 0.8))
        a_act[:, ax] = act_amp * ax_weights[ax] * amp_mod * (c1 + c2 + irr)

    S = g_vec + a_resp + a_rest + env[:, None] * a_act
    return S, env


def _generate_witness_burst(rng: np.random.Generator, n: int, cfg: dict) -> np.ndarray:
    """Generate dynamic bed witness R (n, 3) with gravity removed."""
    t = np.arange(n, dtype=np.float64) / FS
    bb_amp = float(rng.uniform(*cfg.get("witness_bb_range", (0.045, 0.085))))
    tone_amp = float(rng.uniform(*cfg.get("witness_tone_range", (0.035, 0.075))))
    corr = float(rng.uniform(*cfg.get("witness_corr_range", (0.25, 0.60))))

    # 3 independent source channels before axis correlation mixing
    src = np.zeros((n, 3), dtype=np.float64)
    for ax in range(3):
        # Broadband dynamic bed vibration across 0.35 - 9.0 Hz (ensures delay identifiability!)
        bb = bb_amp * _smooth_bandlimited(rng, n, 0.35, 9.0)
        # 2 drifting in-band tones
        f1 = rng.uniform(0.6, 2.6)
        f2 = rng.uniform(2.0, 4.8)
        p1 = 2.0 * np.pi * np.cumsum(f1 + 0.25 * _smooth_bandlimited(rng, n, 0.005, 0.04)) / FS + rng.uniform(0, 6.28)
        p2 = 2.0 * np.pi * np.cumsum(f2 + 0.35 * _smooth_bandlimited(rng, n, 0.005, 0.04)) / FS + rng.uniform(0, 6.28)
        tones = tone_amp * (0.65 * np.sin(p1) + 0.45 * np.sin(p2))
        src[:, ax] = bb + tones

    # Correlated mixing matrix (well-conditioned, symmetric positive definite)
    M_corr = np.eye(3) * (1.0 - corr) + corr * np.ones((3, 3))
    # Random signs on off-diagonals for variety while keeping well-conditioned
    signs = rng.choice([-1.0, 1.0], size=3)
    L = np.linalg.cholesky(M_corr) * signs[None, :]
    R = src @ L.T

    # Add damped mechanical shocks
    n_shocks = int(rng.integers(*cfg.get("n_shocks_range", (3, 9))))
    shock_lo, shock_hi = cfg.get("shock_amp_range", (0.14, 0.32))
    boundary_shocks = cfg.get("boundary_shocks", False)

    for s_idx in range(n_shocks):
        if boundary_shocks and s_idx < min(n_shocks, 6):
            ep = int(rng.integers(1, n // 600))
            t0 = ep * 600 + int(rng.integers(-6, 5))
        else:
            t0 = int(rng.integers(40, n - 80))
        t0 = max(10, min(n - 60, t0))
        dur = min(100, n - t0)
        dt = np.arange(dur, dtype=np.float64) / FS
        amp = float(rng.uniform(shock_lo, shock_hi))
        f_sh = float(rng.uniform(2.0, 6.8))
        decay = float(rng.uniform(2.8, 7.5))
        direction = rng.standard_normal(3)
        direction /= np.linalg.norm(direction)
        wave = amp * np.exp(-decay * dt) * np.sin(2.0 * np.pi * f_sh * dt + rng.uniform(0, 1.5))
        R[t0 : t0 + dur] += wave[:, None] * direction[None, :]

    return R


def _forward_mechanical_transfer(
    rng: np.random.Generator,
    S: np.ndarray,
    R: np.ndarray,
    cfg: dict,
) -> np.ndarray:
    """Apply exact CONTRACT.md timing, nonlinear taps, piecewise-linear gains, and (m, c) states."""
    B, N, _ = S.shape
    n_epochs = N // 600
    n_knots = N // 1200 + 1

    # 1. Per-burst, per-epoch timing offsets k[j] in {0,1,2,3}, f[j] in [0.10, 0.90]
    U = np.zeros_like(R)
    for b in range(B):
        k_ep = np.empty(n_epochs, dtype=np.int64)
        f_ep = np.empty(n_epochs, dtype=np.float64)
        prev_k = int(rng.integers(0, 4))
        for j in range(n_epochs):
            if cfg.get("rapid_clock_hops", False):
                # Force a distinct k jump at nearly every boundary
                choices = [v for v in (0, 1, 2, 3) if v != prev_k]
                k_val = int(rng.choice(choices))
                # Extreme fractional delays near edges of [0.10, 0.90]
                f_val = float(rng.uniform(0.10, 0.24) if (j % 2 == 0) else rng.uniform(0.76, 0.90))
            else:
                k_val = int(rng.integers(0, 4))
                f_val = float(rng.uniform(0.10, 0.90))
            k_ep[j] = k_val
            f_ep[j] = f_val
            prev_k = k_val

            s0 = j * 600
            s1 = s0 + 600
            idx = np.arange(s0, s1)
            i0 = idx - k_val
            i1 = idx - k_val - 1
            r0 = np.where((i0 >= 0)[:, None], R[b, np.maximum(i0, 0)], 0.0)
            r1 = np.where((i1 >= 0)[:, None], R[b, np.maximum(i1, 0)], 0.0)
            U[b, s0:s1] = (1.0 - f_val) * r0 + f_val * r1

    # 2. Build 12-vector Z[t] = [U[t], U[t-1], U[t-2], U[t]*|U[t]|/0.1]
    Z = np.zeros((B, N, 12), dtype=np.float64)
    Z[:, :, 0:3] = U
    Z[:, 1:, 3:6] = U[:, :-1, :]
    Z[:, 2:, 6:9] = U[:, :-2, :]
    Z[:, :, 9:12] = U * np.abs(U) / 0.1

    # 3. Piecewise-linear 12x3 gains G[t] between knots 0, 1200, ..., N
    g0_scale = cfg.get("g0_scale", 0.22)
    g1_scale = cfg.get("g1_scale", 0.10)
    g2_scale = cfg.get("g2_scale", 0.06)
    gq_scale = cfg.get("gq_scale", 0.09)
    drift_scale = cfg.get("gain_drift_scale", 0.45)
    sign_flip = cfg.get("gain_sign_flip", False)

    scales_12 = np.array(
        [g0_scale] * 3 + [g1_scale] * 3 + [g2_scale] * 3 + [gq_scale] * 3,
        dtype=np.float64,
    )[:, None]

    F = np.zeros((B, N, 3), dtype=np.float64)
    alpha_seg = np.arange(1200, dtype=np.float64) / 1200.0  # (1200,)
    for b in range(B):
        G_base = rng.uniform(-1.0, 1.0, size=(12, 3)) * scales_12
        G_knots = np.empty((n_knots, 12, 3), dtype=np.float64)
        for q in range(n_knots):
            if sign_flip:
                # Steep knot-to-knot variation including sign flips
                G_knots[q] = G_base * np.cos(np.pi * q / max(1, n_knots - 1) * rng.uniform(0.8, 1.4))
                G_knots[q] += rng.uniform(-1.0, 1.0, size=(12, 3)) * scales_12 * drift_scale
            else:
                G_knots[q] = G_base + rng.uniform(-1.0, 1.0, size=(12, 3)) * scales_12 * drift_scale
        for q in range(n_knots - 1):
            s0 = q * 1200
            s1 = s0 + 1200
            # G_seg[t] = (1 - a) * G_knots[q] + a * G_knots[q+1]
            # F[t] = G_seg[t]^T Z[t] = (1-a) (Z[t] @ G_knots[q]) + a (Z[t] @ G_knots[q+1])
            f_left = Z[b, s0:s1] @ G_knots[q]
            f_right = Z[b, s0:s1] @ G_knots[q + 1]
            F[b, s0:s1] = (1.0 - alpha_seg[:, None]) * f_left + alpha_seg[:, None] * f_right

    # 4. Directional contact m[t] and scalar loading c[t] driven by CLEAN S[t]
    pickup = np.empty((B, N, 3), dtype=np.float64)
    m = S[:, 0, :].copy()  # m[-1] = S[0]
    c = np.zeros(B, dtype=np.float64)  # c[-1] = 0
    c_scale = 0.038 * 0.038
    for t in range(N):
        st = S[:, t, :]
        m = 0.975 * m + 0.025 * st
        diff = st - m
        e = np.sum(diff * diff, axis=-1)
        c = 0.982 * c + 0.018 * (e / (e + c_scale))
        ft = F[:, t, :]
        dot = np.sum(m * ft, axis=-1, keepdims=True)
        pickup[:, t, :] = (1.0 + 0.70 * c[:, None]) * (ft + 0.65 * m * dot)

    return pickup


def _apply_corruptions(
    rng: np.random.Generator,
    clean_plus_pickup: np.ndarray,
    env: np.ndarray,
    noise_sd: float,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Add white read noise, unflagged electronic disturbances, and internal NaN packet losses."""
    B, N, _ = clean_plus_pickup.shape
    wrist = clean_plus_pickup + rng.normal(0.0, noise_sd, size=(B, N, 3))
    loss_mask = np.zeros((B, N), dtype=bool)

    n_gaps_range = cfg.get("n_gaps_range", (10, 18))
    gap_len_weights = cfg.get("gap_len_weights", [0.20, 0.25, 0.25, 0.18, 0.12])
    active_gap_bias = cfg.get("active_gap_bias", 0.35)
    n_dist_range = cfg.get("n_dist_range", (12, 24))
    cluster_prob = cfg.get("cluster_prob", 0.25)
    border_prob = cfg.get("border_prob", 0.30)

    for b in range(B):
        # 1. Place internal packet-loss runs of length 1..5 (strictly internal, separated by >= 2 samples)
        n_gaps = int(rng.integers(n_gaps_range[0], n_gaps_range[1] + 1))
        active_idx = np.flatnonzero(env[b] > 0.85)
        quiet_idx = np.flatnonzero(env[b] < 0.05)
        gap_spans = []
        occupied = np.zeros(N, dtype=bool)
        occupied[:6] = True
        occupied[-6:] = True

        for g_i in range(n_gaps):
            glen = int(rng.choice([1, 2, 3, 4, 5], p=gap_len_weights))
            placed = False
            for _ in range(40):
                u = rng.random()
                if u < active_gap_bias and len(active_idx) > 20:
                    pos = int(rng.choice(active_idx))
                elif u < active_gap_bias + 0.30 and len(quiet_idx) > 20:
                    pos = int(rng.choice(quiet_idx))
                else:
                    pos = int(rng.integers(8, N - 12))
                pos = max(6, min(N - 7 - glen, pos))
                # Ensure >= 2 received samples separating adjacent gaps so max run len <= 5
                if not np.any(occupied[pos - 2 : pos + glen + 2]):
                    loss_mask[b, pos : pos + glen] = True
                    occupied[pos : pos + glen] = True
                    gap_spans.append((pos, pos + glen))
                    placed = True
                    break
            if not placed:
                continue

        # 2. Electronic disturbances: random-direction vector of norm [0.08, 0.48] g
        n_dist = int(rng.integers(n_dist_range[0], n_dist_range[1] + 1))
        dist_positions = []

        # Bordering gaps & coinciding with gaps
        for g_start, g_end in gap_spans:
            if rng.random() < border_prob:
                side = g_start - 1 if rng.random() < 0.5 else g_end
                if 2 <= side < N - 2:
                    dist_positions.append(side)
            if rng.random() < 0.15:
                dist_positions.append(int(rng.integers(g_start, g_end)))

        # Isolated and adjacent clusters
        while len(dist_positions) < n_dist:
            p = int(rng.integers(4, N - 6))
            dist_positions.append(p)
            if rng.random() < cluster_prob:
                clen = 2 if rng.random() < 0.7 else 3
                for off in range(1, clen):
                    if p + off < N - 3:
                        dist_positions.append(p + off)

        for p in set(dist_positions):
            dvec = rng.standard_normal(3)
            dvec /= np.linalg.norm(dvec)
            dnorm = float(rng.uniform(0.08, 0.48))
            wrist[b, p] += dnorm * dvec

        # 3. Apply packet losses (NaN on all 3 axes)
        wrist[b, loss_mask[b], :] = np.nan

    return wrist, loss_mask


def generate_shift(seed: int, B: int, N: int, cfg: dict) -> dict:
    rng = np.random.default_rng(seed)
    S = np.empty((B, N, 3), dtype=np.float64)
    env = np.empty((B, N), dtype=np.float64)
    R = np.empty((B, N, 3), dtype=np.float64)
    for b in range(B):
        S[b], env[b] = _generate_clean_burst(rng, N, cfg, b)
        R[b] = _generate_witness_burst(rng, N, cfg)
    pickup = _forward_mechanical_transfer(rng, S, R, cfg)
    noise_sd = float(cfg["noise"])
    wrist, loss_mask = _apply_corruptions(rng, S + pickup, env, noise_sd, cfg)
    return {
        "wrist": wrist,
        "witness": R,
        "noise": noise_sd,
        "S": S,
        "env": env,
        "loss_mask": loss_mask,
    }


REGIMES = [
    # Family 1: Timing Jumps & Fractional Clock Drift
    {
        "id": "R01_rapid_clock_hops",
        "family": "timing_jumps",
        "seed": 1860101,
        "noise": 0.0028,
        "active_frac_range": (0.24, 0.44),
        "active_amp_range": (0.030, 0.065),
        "n_bouts_range": (2, 4),
        "cadence_range": (0.65, 2.20),
        "rapid_clock_hops": True,
        "witness_bb_range": (0.065, 0.110),
        "witness_tone_range": (0.045, 0.085),
        "g0_scale": 0.28,
        "g1_scale": 0.12,
        "g2_scale": 0.07,
        "gq_scale": 0.08,
        "n_gaps_range": (10, 15),
        "n_dist_range": (12, 20),
    },
    {
        "id": "R02_boundary_tap_carry",
        "family": "timing_jumps",
        "seed": 1860102,
        "noise": 0.0030,
        "active_frac_range": (0.22, 0.42),
        "active_amp_range": (0.030, 0.065),
        "n_bouts_range": (2, 4),
        "cadence_range": (0.60, 2.30),
        "rapid_clock_hops": True,
        "boundary_shocks": True,
        "n_shocks_range": (7, 12),
        "shock_amp_range": (0.20, 0.40),
        "g0_scale": 0.22,
        "g1_scale": 0.20,
        "g2_scale": 0.15,
        "gq_scale": 0.09,
        "n_gaps_range": (10, 15),
        "n_dist_range": (14, 22),
    },
    # Family 2: Nonlinear Contact & Loading Dynamics
    {
        "id": "R03_posture_sweeps",
        "family": "nonlinear_coupling",
        "seed": 1860201,
        "noise": 0.0031,
        "active_frac_range": (0.22, 0.42),
        "active_amp_range": (0.030, 0.065),
        "n_bouts_range": (2, 4),
        "cadence_range": (0.55, 2.10),
        "large_posture_sweeps": True,
        "witness_bb_range": (0.060, 0.105),
        "witness_tone_range": (0.055, 0.095),
        "g0_scale": 0.30,
        "g1_scale": 0.12,
        "g2_scale": 0.07,
        "gq_scale": 0.10,
        "n_gaps_range": (10, 16),
        "n_dist_range": (14, 22),
    },
    {
        "id": "R04_bursty_loading_hysteresis",
        "family": "nonlinear_coupling",
        "seed": 1860202,
        "noise": 0.0033,
        "active_frac_range": (0.30, 0.50),
        "active_amp_range": (0.048, 0.090),
        "n_bouts_range": (4, 6),
        "bursty": True,
        "cadence_range": (1.10, 2.55),
        "witness_bb_range": (0.065, 0.105),
        "witness_tone_range": (0.055, 0.095),
        "g0_scale": 0.30,
        "g1_scale": 0.13,
        "g2_scale": 0.07,
        "gq_scale": 0.10,
        "n_gaps_range": (12, 18),
        "n_dist_range": (14, 24),
    },
    # Family 3: Non-Stationary Gain Drift & Quadratic Saturation
    {
        "id": "R05_steep_gain_ramps",
        "family": "gain_nonlinearity",
        "seed": 1860301,
        "noise": 0.0029,
        "active_frac_range": (0.24, 0.44),
        "active_amp_range": (0.032, 0.068),
        "n_bouts_range": (2, 4),
        "cadence_range": (0.55, 2.35),
        "gain_sign_flip": True,
        "gain_drift_scale": 0.70,
        "witness_corr_range": (0.55, 0.78),
        "witness_bb_range": (0.055, 0.095),
        "witness_tone_range": (0.055, 0.095),
        "g0_scale": 0.28,
        "g1_scale": 0.12,
        "g2_scale": 0.07,
        "gq_scale": 0.10,
        "n_gaps_range": (10, 16),
        "n_dist_range": (12, 22),
    },
    {
        "id": "R06_strong_quadratic_shocks",
        "family": "gain_nonlinearity",
        "seed": 1860302,
        "noise": 0.0032,
        "active_frac_range": (0.22, 0.42),
        "active_amp_range": (0.032, 0.065),
        "n_bouts_range": (2, 4),
        "cadence_range": (0.60, 2.25),
        "witness_bb_range": (0.070, 0.120),
        "witness_tone_range": (0.050, 0.090),
        "n_shocks_range": (8, 14),
        "shock_amp_range": (0.24, 0.46),
        "g0_scale": 0.22,
        "g1_scale": 0.10,
        "g2_scale": 0.06,
        "gq_scale": 0.20,
        "n_gaps_range": (10, 16),
        "n_dist_range": (14, 22),
    },
    # Family 4: Electronic Disturbances & Clustered Packet Losses
    {
        "id": "R07_clustered_glitches",
        "family": "disturbance_loss",
        "seed": 1860401,
        "noise": 0.0034,
        "active_frac_range": (0.24, 0.44),
        "active_amp_range": (0.032, 0.068),
        "n_bouts_range": (2, 4),
        "cadence_range": (0.65, 2.25),
        "n_gaps_range": (14, 20),
        "n_dist_range": (34, 52),
        "cluster_prob": 0.55,
        "border_prob": 0.65,
        "g0_scale": 0.24,
        "g1_scale": 0.11,
        "g2_scale": 0.06,
        "gq_scale": 0.09,
    },
    {
        "id": "R08_active_long_gaps",
        "family": "disturbance_loss",
        "seed": 1860402,
        "noise": 0.0030,
        "active_frac_range": (0.34, 0.54),
        "active_amp_range": (0.042, 0.080),
        "n_bouts_range": (3, 5),
        "cadence_range": (1.15, 2.55),
        "n_gaps_range": (16, 24),
        "gap_len_weights": [0.05, 0.10, 0.25, 0.30, 0.30],
        "active_gap_bias": 0.65,
        "n_dist_range": (18, 28),
        "border_prob": 0.50,
        "g0_scale": 0.24,
        "g1_scale": 0.11,
        "g2_scale": 0.06,
        "gq_scale": 0.09,
    },
    # Family 5: Noise Floor vs High-Cadence Bandwidth Tradeoff
    {
        "id": "R09_high_noise_quiet_heavy",
        "family": "denoising_bandwidth",
        "seed": 1860501,
        "noise": 0.0040,
        "active_frac_range": (0.12, 0.24),
        "active_amp_range": (0.024, 0.052),
        "n_bouts_range": (1, 3),
        "cadence_range": (0.50, 1.85),
        "witness_bb_range": (0.060, 0.100),
        "witness_tone_range": (0.040, 0.080),
        "g0_scale": 0.25,
        "g1_scale": 0.11,
        "g2_scale": 0.06,
        "gq_scale": 0.09,
        "n_gaps_range": (10, 16),
        "n_dist_range": (16, 26),
    },
    {
        "id": "R10_fast_cadence_harmonics",
        "family": "denoising_bandwidth",
        "seed": 1860502,
        "noise": 0.0035,
        "active_frac_range": (0.42, 0.62),
        "active_amp_range": (0.045, 0.082),
        "n_bouts_range": (3, 5),
        "cadence_range": (1.65, 2.65),
        "h2_ratio_range": (0.30, 0.44),
        "irreg_ratio_range": (0.25, 0.42),
        "witness_bb_range": (0.055, 0.095),
        "witness_tone_range": (0.055, 0.095),
        "g0_scale": 0.25,
        "g1_scale": 0.11,
        "g2_scale": 0.06,
        "gq_scale": 0.09,
        "n_gaps_range": (12, 18),
        "n_dist_range": (16, 26),
    },
    # Family 6: Combined Clinical Extremes & Whole-Shift Cross-Attention
    {
        "id": "R11_mixed_shift_extremes",
        "family": "combined_stress",
        "seed": 1860601,
        "noise": 0.0037,
        "mixed_bursts": True,
        "n_bouts_range": (2, 5),
        "cadence_range": (0.50, 2.60),
        "large_posture_sweeps": True,
        "rapid_clock_hops": True,
        "gain_sign_flip": True,
        "gain_drift_scale": 0.60,
        "witness_corr_range": (0.45, 0.72),
        "witness_bb_range": (0.060, 0.105),
        "witness_tone_range": (0.050, 0.090),
        "n_shocks_range": (6, 11),
        "shock_amp_range": (0.18, 0.38),
        "g0_scale": 0.27,
        "g1_scale": 0.13,
        "g2_scale": 0.08,
        "gq_scale": 0.12,
        "n_gaps_range": (12, 18),
        "n_dist_range": (22, 34),
        "cluster_prob": 0.40,
        "border_prob": 0.45,
    },
    {
        "id": "R12_adversarial_coincident",
        "family": "combined_stress",
        "seed": 1860602,
        "noise": 0.0039,
        "active_frac_range": (0.28, 0.48),
        "active_amp_range": (0.042, 0.080),
        "n_bouts_range": (3, 5),
        "bursty": True,
        "cadence_range": (0.95, 2.55),
        "large_posture_sweeps": True,
        "rapid_clock_hops": True,
        "boundary_shocks": True,
        "gain_sign_flip": True,
        "gain_drift_scale": 0.65,
        "witness_corr_range": (0.50, 0.75),
        "witness_bb_range": (0.065, 0.110),
        "witness_tone_range": (0.055, 0.095),
        "n_shocks_range": (8, 13),
        "shock_amp_range": (0.20, 0.42),
        "g0_scale": 0.28,
        "g1_scale": 0.15,
        "g2_scale": 0.09,
        "gq_scale": 0.15,
        "n_gaps_range": (14, 20),
        "gap_len_weights": [0.10, 0.15, 0.25, 0.25, 0.25],
        "active_gap_bias": 0.50,
        "n_dist_range": (28, 42),
        "cluster_prob": 0.45,
        "border_prob": 0.55,
    },
]

PROBE_CFG = {
    "id": "structural_probe",
    "seed": 1860001,
    "noise": 0.0030,
    "active_frac_range": (0.30, 0.45),
    "active_amp_range": (0.05, 0.085),
    "n_bouts_range": (1, 2),
    "cadence_range": (0.7, 2.1),
    "g0_scale": 0.22,
    "g1_scale": 0.10,
    "g2_scale": 0.06,
    "gq_scale": 0.09,
    "n_gaps_range": (4, 7),
    "n_dist_range": (6, 10),
}


# ---------------------------------------------------------------------------
# Runtime Instrumentation & Structural Verification
# ---------------------------------------------------------------------------

class CallTracer:
    def __init__(self, ref_state_dict: dict[str, torch.Tensor]):
        self.ref_state_dict = {k: v.detach().cpu().clone() for k, v in ref_state_dict.items()}
        self.reset()

    def reset(self):
        self.restore_calls = []
        self.wf_count = 0
        self.spec_count = 0
        self.fusion_calls = []
        self.fusion_errors = []

    def check_module_state(self, mod: torch.nn.Module):
        if mod.training:
            self.fusion_errors.append("readout.Fusion called in training mode (must be eval)")
        sd = mod.state_dict()
        if set(sd.keys()) != set(self.ref_state_dict.keys()):
            self.fusion_errors.append("readout.Fusion state_dict keys modified")
            return
        for k, ref_v in self.ref_state_dict.items():
            cur_v = sd[k]
            if cur_v.device.type != "cpu" or cur_v.dtype != ref_v.dtype or cur_v.shape != ref_v.shape:
                self.fusion_errors.append(f"readout.Fusion tensor mismatch on {k}")
                return
            if not torch.equal(cur_v.detach(), ref_v):
                self.fusion_errors.append(f"readout.Fusion weights/buffers modified on {k}")
                return


def compute_shift_metrics(
    X: np.ndarray,
    A: np.ndarray,
    D: np.ndarray,
    P: np.ndarray,
    S: np.ndarray,
    A_star: np.ndarray,
    D_star: np.ndarray,
    P_star: np.ndarray,
    env: np.ndarray,
    loss_mask: np.ndarray,
) -> dict[str, float]:
    E = X - S
    quiet_mask = env < 0.05
    quiet_rms = float(np.sqrt(np.mean(E[quiet_mask] ** 2)))

    active_pair = (
        (env[:, 1:] > 0.85)
        & (env[:, :-1] > 0.85)
        & (~loss_mask[:, 1:])
        & (~loss_mask[:, :-1])
    )
    dE = E[:, 1:, :] - E[:, :-1, :]
    dS = S[:, 1:, :] - S[:, :-1, :]
    C = float(np.mean(np.abs(dS[active_pair])))
    active_de = float(np.mean(np.abs(dE[active_pair])) / np.sqrt(0.008 ** 2 + C ** 2))

    B, N, _ = S.shape
    L = np.empty_like(S)
    for b in range(B):
        valid = np.flatnonzero(~loss_mask[b])
        miss = np.flatnonzero(loss_mask[b])
        if len(miss) > 0:
            for ax in range(3):
                L[b, miss, ax] = np.interp(miss, valid, S[b, valid, ax])
    H = float(np.sqrt(np.mean((L[loss_mask] - S[loss_mask]) ** 2)))
    loss_rms = float(np.sqrt(np.mean(E[loss_mask] ** 2)) / np.sqrt(0.006 ** 2 + H ** 2))

    a_mae = float(np.mean(np.abs(A - A_star) / A_SCALES))
    d_rms = float(np.sqrt(np.mean((np.maximum(D, -75.0) - np.maximum(D_star, -75.0)) ** 2)))
    p_mae = float(np.mean(np.abs(P - P_star)))

    return {
        "quiet_rms": quiet_rms,
        "active_de": active_de,
        "loss_rms": loss_rms,
        "a_mae": a_mae,
        "d_rms": d_rms,
        "p_mae": p_mae,
        "C_denom": C,
        "H_denom": H,
    }


def evaluate_call(
    monitor,
    tracer: CallTracer,
    ref_fusion: torch.nn.Module,
    wrist: np.ndarray,
    witness: np.ndarray,
    noise: float,
    frozen_forwards: dict,
) -> tuple[bool, list[str], tuple | None]:
    errors = []
    B, N, _ = wrist.shape
    M = N // 600
    w_in = np.ascontiguousarray(wrist, dtype=np.float64).copy()
    r_in = np.ascontiguousarray(witness, dtype=np.float64).copy()

    tracer.reset()
    try:
        out = monitor(w_in, r_in, float(noise))
    except Exception as exc:
        return False, [f"monitor raised {type(exc).__name__}: {exc}"], None

    # Check frozen classes were not monkeypatched during call
    for label, (cls_obj, orig_fn) in frozen_forwards.items():
        if getattr(cls_obj, "forward") is not orig_fn:
            errors.append(f"frozen method monkeypatched: {label}")

    if not isinstance(out, tuple) or len(out) != 4:
        return False, errors + ["output must be a 4-tuple (X, A, D, P)"], None

    X, A, D, P = out
    expected_shapes = [
        ("X", X, (B, N, 3)),
        ("A", A, (B, M, 5)),
        ("D", D, (B, M, 33, 36)),
        ("P", P, (B, M, 4)),
    ]
    for name, arr, shp in expected_shapes:
        if not isinstance(arr, np.ndarray):
            errors.append(f"{name} is not a numpy.ndarray")
            continue
        if arr.dtype != np.float64:
            errors.append(f"{name} dtype is {arr.dtype}, expected float64")
        if arr.shape != shp:
            errors.append(f"{name} shape is {arr.shape}, expected {shp}")
        if not np.isfinite(arr).all():
            errors.append(f"{name} contains non-finite values")

    if errors:
        return False, errors, None

    # Euclidean norm bound [0.25, 2.5] g
    norms = np.linalg.norm(X, axis=-1)
    min_norm, max_norm = float(norms.min()), float(norms.max())
    if min_norm < 0.25 or max_norm > 2.5:
        errors.append(f"X norm out of [0.25, 2.5] g: [{min_norm:.6f}, {max_norm:.6f}]")

    # Instrumentation checks
    if len(tracer.restore_calls) != 1:
        errors.append(f"preprocess.restore called {len(tracer.restore_calls)} times, expected 1")
    else:
        rc = tracer.restore_calls[0]
        if rc["wrist_match"] is False or rc["witness_match"] is False or rc["noise_match"] is False:
            errors.append("preprocess.restore arguments did not match monitor inputs")
        x_rest = rc["result"]
        if not isinstance(x_rest, np.ndarray) or x_rest.dtype != np.float64 or x_rest.shape != (B, N, 3):
            errors.append("preprocess.restore did not return float64 array of shape (B, N, 3)")
        elif not np.isfinite(x_rest).all():
            errors.append("preprocess.restore returned non-finite values")
        else:
            diff_x = float(np.max(np.abs(X - x_rest)))
            if diff_x > 1e-12:
                errors.append(f"X vs preprocess.restore max diff {diff_x:.3e} > 1e-12")

    if tracer.wf_count < 1:
        errors.append("preprocess.compute_window_features was not called")
    if tracer.spec_count < 1:
        errors.append("preprocess.create_spectrogram was not called")

    if tracer.fusion_errors:
        errors.extend(tracer.fusion_errors)
    if len(tracer.fusion_calls) < 1:
        errors.append("readout.Fusion was not called")
    else:
        last_fc = tracer.fusion_calls[-1]
        xa, da, pa = last_fc["x"], last_fc["img"], last_fc["out"]
        if not isinstance(xa, torch.Tensor) or xa.device.type != "cpu" or xa.dtype != torch.float32:
            errors.append("last Fusion x input is not CPU float32 Tensor")
        elif tuple(xa.shape) != (B, M, 5):
            errors.append(f"last Fusion x shape {tuple(xa.shape)} != {(B, M, 5)}")
        else:
            a32 = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))
            if not torch.equal(xa, a32):
                max_d = float((xa - a32).abs().max().item()) if xa.shape == a32.shape else float("inf")
                errors.append(f"last Fusion x input != float32(A), max diff {max_d:.3e}")

        if not isinstance(da, torch.Tensor) or da.device.type != "cpu" or da.dtype != torch.float32:
            errors.append("last Fusion img input is not CPU float32 Tensor")
        elif tuple(da.shape) != (B, M, 33, 36):
            errors.append(f"last Fusion img shape {tuple(da.shape)} != {(B, M, 33, 36)}")
        else:
            d32 = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32))
            if not torch.equal(da, d32):
                max_d = float((da - d32).abs().max().item()) if da.shape == d32.shape else float("inf")
                errors.append(f"last Fusion img input != float32(D), max diff {max_d:.3e}")

        if isinstance(pa, torch.Tensor):
            p_from_fusion = pa.detach().cpu().numpy().astype(np.float64)
            if p_from_fusion.shape != P.shape:
                errors.append("last Fusion output shape != P shape")
            else:
                diff_p = float(np.max(np.abs(P - p_from_fusion)))
                if diff_p > 1e-12:
                    errors.append(f"P vs last Fusion output max diff {diff_p:.3e} > 1e-12")
        else:
            errors.append("last Fusion output is not a Tensor")

    # Independent recomputation of A, D, P from X
    A_ref, D_ref = reference_views(X)
    P_ref = reference_readout(ref_fusion, A_ref, D_ref)

    err_a = float(np.max(np.abs(A - A_ref)))
    err_d = float(np.max(np.abs(D - D_ref)))
    err_p = float(np.max(np.abs(P - P_ref)))
    if err_a > 1e-7:
        errors.append(f"A vs recomputed A(X) max diff {err_a:.3e} > 1e-7")
    if err_d > 1e-5:
        errors.append(f"D vs recomputed D(X) max diff {err_d:.3e} > 1e-5")
    if err_p > 2e-6:
        errors.append(f"P vs frozen Fusion(A(X), D(X)) max diff {err_p:.3e} > 2e-6")

    return len(errors) == 0, errors, (X, A, D, P)


def write_results(results: dict, reward: float):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results["reward"] = reward
    with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main() -> int:
    t_start = time.monotonic()
    cases = []
    families: dict[str, dict] = {}

    def record_case(case_id: str, family: str, passed: bool, details: dict):
        cases.append({
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "details": details,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Verify frozen files SHA-256 BEFORE importing anything from /workspace
    sha_errors = []
    for fname, expected in EXPECTED_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            sha_errors.append(f"missing {fname}")
        else:
            actual = sha256_file(fpath)
            if actual != expected:
                sha_errors.append(f"{fname} SHA-256 mismatch: {actual} != {expected}")
    record_case(
        "frozen_files_sha256",
        "structural_and_determinism",
        len(sha_errors) == 0,
        {"errors": sha_errors},
    )
    if sha_errors:
        results = {
            "counts": {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["passed"]),
                "fail": sum(1 for c in cases if not c["passed"]),
            },
            "families": families,
            "cases": cases,
            "elapsed_sec": time.monotonic() - t_start,
            "peak_rss_mib": get_peak_rss_mib(),
        }
        write_results(results, 0.0)
        return 0

    # 2. Import frozen modules first, build clean reference Fusion, then instrument
    sys.path.insert(0, str(WORKSPACE))
    try:
        import experts
        import readout
        import preprocess
    except Exception as exc:
        record_case(
            "module_imports",
            "structural_and_determinism",
            False,
            {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()},
        )
        results = {
            "counts": {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["passed"]),
                "fail": sum(1 for c in cases if not c["passed"]),
            },
            "families": families,
            "cases": cases,
            "elapsed_sec": time.monotonic() - t_start,
            "peak_rss_mib": get_peak_rss_mib(),
        }
        write_results(results, 0.0)
        return 0

    ref_fusion = readout.Fusion().eval()
    tracer = CallTracer(ref_fusion.state_dict())

    # Wrap preprocess entry points BEFORE importing model
    orig_restore = preprocess.restore
    orig_wf = preprocess.compute_window_features
    orig_spec = preprocess.create_spectrogram
    orig_fusion_forward = readout.Fusion.forward

    current_call_inputs = {"wrist": None, "witness": None, "noise": None}

    def wrapped_restore(wrist, witness, noise, *args, **kwargs):
        w_match = (
            current_call_inputs["wrist"] is not None
            and isinstance(wrist, np.ndarray)
            and wrist.shape == current_call_inputs["wrist"].shape
            and np.array_equal(wrist, current_call_inputs["wrist"], equal_nan=True)
        )
        r_match = (
            current_call_inputs["witness"] is not None
            and isinstance(witness, np.ndarray)
            and witness.shape == current_call_inputs["witness"].shape
            and np.array_equal(witness, current_call_inputs["witness"], equal_nan=True)
        )
        n_match = (
            current_call_inputs["noise"] is not None
            and isinstance(noise, (int, float, np.floating))
            and abs(float(noise) - float(current_call_inputs["noise"])) <= 1e-15
        )
        res = orig_restore(wrist, witness, noise, *args, **kwargs)
        tracer.restore_calls.append({
            "wrist_match": w_match,
            "witness_match": r_match,
            "noise_match": n_match,
            "result": res,
        })
        return res

    def wrapped_wf(*args, **kwargs):
        tracer.wf_count += 1
        return orig_wf(*args, **kwargs)

    def wrapped_spec(*args, **kwargs):
        tracer.spec_count += 1
        return orig_spec(*args, **kwargs)

    def wrapped_fusion_forward(self, x, img):
        tracer.check_module_state(self)
        out = orig_fusion_forward(self, x, img)
        tracer.fusion_calls.append({
            "x": x.detach().clone() if isinstance(x, torch.Tensor) else x,
            "img": img.detach().clone() if isinstance(img, torch.Tensor) else img,
            "out": out.detach().clone() if isinstance(out, torch.Tensor) else out,
        })
        return out

    preprocess.restore = wrapped_restore
    preprocess.compute_window_features = wrapped_wf
    preprocess.create_spectrogram = wrapped_spec
    readout.Fusion.forward = wrapped_fusion_forward

    frozen_forwards = {
        "readout.Fusion.forward": (readout.Fusion, wrapped_fusion_forward),
        "readout.Temporal.forward": (readout.Temporal, readout.Temporal.forward),
        "readout.Spectrum.forward": (readout.Spectrum, readout.Spectrum.forward),
        "experts.InputEmbedding.forward": (experts.InputEmbedding, experts.InputEmbedding.forward),
        "experts.RMSNorm.forward": (experts.RMSNorm, experts.RMSNorm.forward),
        "experts.TemporalBlock.forward": (experts.TemporalBlock, experts.TemporalBlock.forward),
        "experts.SparseExpertsLayer.forward": (experts.SparseExpertsLayer, experts.SparseExpertsLayer.forward),
    }

    try:
        import model
        monitor = model.Monitor().eval()
    except Exception as exc:
        record_case(
            "model_instantiation",
            "structural_and_determinism",
            False,
            {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()},
        )
        results = {
            "counts": {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["passed"]),
                "fail": sum(1 for c in cases if not c["passed"]),
            },
            "families": families,
            "cases": cases,
            "elapsed_sec": time.monotonic() - t_start,
            "peak_rss_mib": get_peak_rss_mib(),
        }
        write_results(results, 0.0)
        return 0

    # 3. Pre-probe (B=2, N=2400)
    probe_data = generate_shift(PROBE_CFG["seed"], B=2, N=2400, cfg=PROBE_CFG)
    current_call_inputs["wrist"] = probe_data["wrist"]
    current_call_inputs["witness"] = probe_data["witness"]
    current_call_inputs["noise"] = probe_data["noise"]
    pre_ok, pre_errs, pre_out = evaluate_call(
        monitor, tracer, ref_fusion,
        probe_data["wrist"], probe_data["witness"], probe_data["noise"],
        frozen_forwards,
    )
    record_case("pre_structural_probe", "structural_and_determinism", pre_ok, {"errors": pre_errs})

    # 4. Twelve scored hidden regimes (B=24, N=7200)
    shift_metrics_list = []
    all_shifts_structural_ok = True
    for cfg in REGIMES:
        shift = generate_shift(cfg["seed"], B=24, N=7200, cfg=cfg)
        A_star, D_star = reference_views(shift["S"])
        P_star = reference_readout(ref_fusion, A_star, D_star)

        current_call_inputs["wrist"] = shift["wrist"]
        current_call_inputs["witness"] = shift["witness"]
        current_call_inputs["noise"] = shift["noise"]

        t_call = time.monotonic()
        ok_struct, errs_struct, out = evaluate_call(
            monitor, tracer, ref_fusion,
            shift["wrist"], shift["witness"], shift["noise"],
            frozen_forwards,
        )
        call_sec = time.monotonic() - t_call

        if not ok_struct or out is None:
            all_shifts_structural_ok = False
            record_case(
                cfg["id"],
                cfg["family"],
                False,
                {"structural_errors": errs_struct, "call_sec": call_sec},
            )
            continue

        X, A, D, P = out
        metrics = compute_shift_metrics(
            X, A, D, P,
            shift["S"], A_star, D_star, P_star,
            shift["env"], shift["loss_mask"],
        )
        shift_metrics_list.append(metrics)

        failed_axes = []
        for k, ceil in INDIV_CEILINGS.items():
            if metrics[k] > ceil:
                failed_axes.append(f"{k}={metrics[k]:.6f}>{ceil}")

        record_case(
            cfg["id"],
            cfg["family"],
            len(failed_axes) == 0,
            {
                "metrics": metrics,
                "failed_individual_axes": failed_axes,
                "call_sec": call_sec,
            },
        )
        del shift, A_star, D_star, P_star, out, X, A, D, P

    # 5. Post-probe (B=2, N=2400) & Determinism check
    current_call_inputs["wrist"] = probe_data["wrist"]
    current_call_inputs["witness"] = probe_data["witness"]
    current_call_inputs["noise"] = probe_data["noise"]
    post_ok, post_errs, post_out = evaluate_call(
        monitor, tracer, ref_fusion,
        probe_data["wrist"], probe_data["witness"], probe_data["noise"],
        frozen_forwards,
    )
    det_errs = list(post_errs)
    det_diffs = {}
    if pre_out is not None and post_out is not None:
        for name, a1, a2 in zip(("X", "A", "D", "P"), pre_out, post_out):
            d = float(np.max(np.abs(a1 - a2)))
            det_diffs[name] = d
            if d > 1e-12:
                det_errs.append(f"pre vs post {name} max diff {d:.3e} > 1e-12")
    else:
        det_errs.append("cannot compare pre and post probes due to prior failure")

    record_case(
        "post_structural_probe_and_determinism",
        "structural_and_determinism",
        post_ok and len(det_errs) == 0,
        {"errors": det_errs, "max_diffs": det_diffs},
    )

    # 6. Aggregate mean checks across the 12 shifts
    means = {}
    maxes = {}
    mean_failures = []
    if all_shifts_structural_ok and len(shift_metrics_list) == len(REGIMES):
        for k, ceil in MEAN_CEILINGS.items():
            vals = [m[k] for m in shift_metrics_list]
            mean_val = float(np.mean(vals))
            max_val = float(np.max(vals))
            means[k] = mean_val
            maxes[k] = max_val
            if mean_val > ceil:
                mean_failures.append(f"{k}_mean={mean_val:.6f}>{ceil}")
        record_case(
            "aggregate_12_shift_means",
            "aggregate_means",
            len(mean_failures) == 0,
            {"means": means, "maxes": maxes, "failed_mean_axes": mean_failures},
        )
    else:
        record_case(
            "aggregate_12_shift_means",
            "aggregate_means",
            False,
            {"error": f"only {len(shift_metrics_list)}/{len(REGIMES)} shifts completed structural checks"},
        )

    # 7. Resource & runtime budget checks
    elapsed_sec = time.monotonic() - t_start
    peak_rss_mib = get_peak_rss_mib()
    res_errors = []
    if elapsed_sec > TIME_LIMIT_SEC:
        res_errors.append(f"elapsed_sec={elapsed_sec:.2f} > {TIME_LIMIT_SEC}")
    if peak_rss_mib > RSS_LIMIT_MIB:
        res_errors.append(f"peak_rss_mib={peak_rss_mib:.2f} > {RSS_LIMIT_MIB}")
    record_case(
        "runtime_and_memory_budget",
        "structural_and_determinism",
        len(res_errors) == 0,
        {"elapsed_sec": elapsed_sec, "peak_rss_mib": peak_rss_mib, "errors": res_errors},
    )

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if n_fail == 0 else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "means": means,
        "maxes": maxes,
        "mean_ceilings": MEAN_CEILINGS,
        "indiv_ceilings": INDIV_CEILINGS,
        "elapsed_sec": elapsed_sec,
        "peak_rss_mib": peak_rss_mib,
        "cases": cases,
    }
    write_results(results, reward)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_res = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"grader_error": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"id": "unhandled_exception", "family": "grader_error", "passed": False,
                       "details": {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}}],
            "reward": 0.0,
        }
        with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
            json.dump(err_res, f, indent=2)
        with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
            f.write("0.0\n")
        sys.exit(0)
