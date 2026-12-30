#!/usr/bin/env python3
"""Independent hidden verifier for masked multi-echo 4D fMRI reconstruction."""
import argparse
import ast
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Fixed pristine starter hashes from environment/
SHA_WINDOWS = "474d86b533f3ae5d53586d8fa35d308e5a8c93073f64e1d18835249d9496428a"
SHA_RUN = "05dbc180673cc3cd86c8f32a44c638b33fc003579d19499659da0aaa51fab1fc"
SHA_VOL_STARTER = "09393ccc573bd23e077ec3252c47f835bac08ace4c6ebd6ff1c7394246f2ca85"
VOL_PREFIX_LEN = 1688
SHA_VOL_PREFIX = "43fa6660f8b55b160262aedfca9205d1ba96090e1e29bf75a618c8b6449060a1"

CEIL_POOLED = dict(bold=0.152, amp=0.190, temp=0.127, conn=0.074, echo=0.177)
CEIL_REGIME = dict(bold=0.178, amp=0.229, temp=0.146, conn=0.087, echo=0.206)
SPAN_TOL = 1e-7
MAX_RSS_MIB = 3072.0  # 3 GiB

REGIMES = [
    "R01_nominal_balanced",
    "R02_high_motion",
    "R03_strong_slice_timing",
    "R04_heavy_coil_drift",
    "R05_tight_echo_spacing",
    "R06_complete_frame_gaps",
    "R07_spatial_hole_gaps",
    "R08_severe_spikes",
    "R09_echo_frame_attenuation",
    "R10_echo_frame_ghosts",
    "R11_asymmetric_padding",
    "R12_coupled_extreme",
]

REGIME_FAMILY = {
    "R01_nominal_balanced": "motion_timing_and_drift_regimes",
    "R02_high_motion": "motion_timing_and_drift_regimes",
    "R03_strong_slice_timing": "motion_timing_and_drift_regimes",
    "R04_heavy_coil_drift": "motion_timing_and_drift_regimes",
    "R05_tight_echo_spacing": "masking_geometry_and_echo_regimes",
    "R06_complete_frame_gaps": "masking_geometry_and_echo_regimes",
    "R07_spatial_hole_gaps": "masking_geometry_and_echo_regimes",
    "R11_asymmetric_padding": "masking_geometry_and_echo_regimes",
    "R08_severe_spikes": "adversarial_corruption_and_extreme_regimes",
    "R09_echo_frame_attenuation": "adversarial_corruption_and_extreme_regimes",
    "R10_echo_frame_ghosts": "adversarial_corruption_and_extreme_regimes",
    "R12_coupled_extreme": "adversarial_corruption_and_extreme_regimes",
}

CLIPS_PER_REGIME = 40  # 20 cohort 0 + 20 cohort 1 = 40; 12 * 40 = 480 total
BASE_SEED = 7142000


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- Independent reference forward operators (matching CONTRACT.md) ---

def _window_partition(x, window_size):
    b, d, h, w, t, c = x.shape
    x = x.view(
        b,
        d // window_size[0], window_size[0],
        h // window_size[1], window_size[1],
        w // window_size[2], window_size[2],
        t // window_size[3], window_size[3],
        c,
    )
    return x.permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9).contiguous().view(
        -1, window_size[0] * window_size[1] * window_size[2] * window_size[3], c
    )


def _patchify_np(vol_4d):
    """Patchify (D, H, W, T) into (1, D/2, H/2, W/2, T, 8) matching Volume.patchify."""
    D, H, W, T = vol_4d.shape
    x = vol_4d.reshape(D // 2, 2, H // 2, 2, W // 2, 2, T)
    x = x.transpose(0, 2, 4, 6, 1, 3, 5).reshape(1, D // 2, H // 2, W // 2, T, 8)
    return np.ascontiguousarray(x)


def pack_tokens(y_obs, shape, shifts):
    """Pack y_obs[3, D, H, W, T] into tokens[3, L, 32, 8] with NaN in unavailable padding."""
    window_size = (2, 2, 2, 4)
    tokens_list = []
    for e in range(3):
        patches = torch.from_numpy(_patchify_np(y_obs[e]))
        _, d, h, w, t, _ = patches.shape
        pad_d1 = (window_size[0] - d % window_size[0]) % window_size[0]
        pad_h1 = (window_size[1] - h % window_size[1]) % window_size[1]
        pad_w1 = (window_size[2] - w % window_size[2]) % window_size[2]
        pad_t1 = (window_size[3] - t % window_size[3]) % window_size[3]
        padded = F.pad(patches, (0, 0, 0, pad_t1, 0, pad_w1, 0, pad_h1, 0, pad_d1), value=float("nan"))
        sh = tuple(map(int, shifts[e]))
        if any(i > 0 for i in sh):
            shifted = torch.roll(padded, shifts=(-sh[0], -sh[1], -sh[2], -sh[3]), dims=(1, 2, 3, 4))
        else:
            shifted = padded
        win = _window_partition(shifted, window_size)
        tokens_list.append(win.numpy().astype(np.float64))
    return np.stack(tokens_list, axis=0)


def trilinear_sample_maps(maps, delta_t):
    K, D, H, W = maps.shape
    gi = np.clip(np.arange(D, dtype=np.float64) + delta_t[0], 0.0, D - 1.0)
    gj = np.clip(np.arange(H, dtype=np.float64) + delta_t[1], 0.0, H - 1.0)
    gz = np.clip(np.arange(W, dtype=np.float64) + delta_t[2], 0.0, W - 1.0)

    i0 = np.floor(gi).astype(np.int64)
    j0 = np.floor(gj).astype(np.int64)
    z0 = np.floor(gz).astype(np.int64)
    i1 = np.minimum(i0 + 1, D - 1)
    j1 = np.minimum(j0 + 1, H - 1)
    z1 = np.minimum(z0 + 1, W - 1)
    wi = gi - i0
    wj = gj - j0
    wz = gz - z0

    m = maps[:, i0, :, :] * (1.0 - wi)[None, :, None, None] + maps[:, i1, :, :] * wi[None, :, None, None]
    m = m[:, :, j0, :] * (1.0 - wj)[None, None, :, None] + m[:, :, j1, :] * wj[None, None, :, None]
    m = m[:, :, :, z0] * (1.0 - wz)[None, None, None, :] + m[:, :, :, z1] * wz[None, None, None, :]
    return m


def apply_sampling_S(field, delta, timing):
    D, H, W, T = field.shape
    out = np.empty_like(field)
    w_next = timing[None, None, :]
    w_curr = 1.0 - w_next
    for t in range(T):
        t_next = min(t + 1, T - 1)
        pair = np.stack([field[..., t], field[..., t_next]], axis=0)
        sampled = trilinear_sample_maps(pair, delta[t])
        out[..., t] = w_curr * sampled[0] + w_next * sampled[1]
    return out


def compute_clean_C(B, N, delta, timing, te):
    SB = apply_sampling_S(B, delta, timing)
    SN = apply_sampling_S(N, delta, timing)
    return SN[None, ...] + (te[:, None, None, None, None] / 30.0) * SB[None, ...]


def check_map_span(pred_B, pred_N, maps, split):
    """Max abs residual of V - U @ lstsq(U, V, rcond=None)[0] for B and N."""
    M = int(split)
    T = pred_B.shape[-1]
    UB = maps[:M].reshape(M, -1).T  # (V, M)
    VB = pred_B.reshape(-1, T)
    cB, _, _, _ = np.linalg.lstsq(UB, VB, rcond=None)
    err_B = float(np.max(np.abs(VB - UB @ cB)))

    UN = maps[M:].reshape(maps.shape[0] - M, -1).T  # (V, K-M)
    VN = pred_N.reshape(-1, T)
    cN, _, _, _ = np.linalg.lstsq(UN, VN, rcond=None)
    err_N = float(np.max(np.abs(VN - UN @ cN)))
    return max(err_B, err_N), err_B, err_N


def make_atlas(shape3, rng):
    D, H, W = shape3
    V = D * H * W
    coords = np.stack(np.meshgrid(
        np.arange(D), np.arange(H), np.arange(W), indexing="ij"
    ), axis=-1).reshape(-1, 3).astype(np.float64)
    chosen = [int(rng.integers(0, V))]
    d2 = np.sum((coords - coords[chosen[0]]) ** 2, axis=1)
    for _ in range(9):
        idx = int(np.argmax(d2 + rng.uniform(0, 1e-3, size=V)))
        chosen.append(idx)
        d2 = np.minimum(d2, np.sum((coords - coords[idx]) ** 2, axis=1))
    centers = coords[chosen]
    dist2 = np.sum((coords[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dist2, axis=1).reshape(D, H, W)
    return labels


def score_clip(pred_B, pred_N, true_B, true_N, y_obs, packet, atlas):
    tr = float(packet["tr"])
    delta = packet["delta"]
    timing = packet["timing"]
    te = packet["te"]

    eB = pred_B - true_B
    eN = pred_N - true_N
    H = np.all(~np.isfinite(y_obs), axis=0)
    assert np.any(H), "H must be nonempty"

    bold = float(np.sqrt(np.mean(eB[H] ** 2)))
    amp = float(np.sqrt(np.mean(eN[H] ** 2)))
    temp = float(np.sqrt(np.mean(((eB[..., 1:] - eB[..., :-1]) / tr) ** 2)))

    T = true_B.shape[-1]
    reg_p = np.empty((10, T), dtype=np.float32)
    reg_t = np.empty((10, T), dtype=np.float32)
    flat_lbl = atlas.reshape(-1)
    flat_pB = pred_B.reshape(-1, T)
    flat_tB = true_B.reshape(-1, T)
    for r in range(10):
        m = (flat_lbl == r)
        reg_p[r] = flat_pB[m].mean(axis=0).astype(np.float32)
        reg_t[r] = flat_tB[m].mean(axis=0).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        Rp = np.corrcoef(reg_p)
        Rt = np.corrcoef(reg_t)
    Rp = np.where(np.isfinite(Rp), Rp, 0.0)
    Rt = np.where(np.isfinite(Rt), Rt, 0.0)
    iu = np.triu_indices(10, k=1)
    conn = float(np.sqrt(np.mean((Rp[iu] - Rt[iu]) ** 2)))

    C_pred = compute_clean_C(pred_B, pred_N, delta, timing, te)
    C_true = compute_clean_C(true_B, true_N, delta, timing, te)
    echo = float(np.sqrt(np.mean((C_pred - C_true) ** 2)))
    return dict(bold=bold, amp=amp, temp=temp, conn=conn, echo=echo)


# --- Hidden 12-Regime Synthetic Multi-Echo fMRI Generator ---

def make_spatial_maps(K, M, shape3, cohort, rng):
    D, H, W = shape3
    coords = np.stack(np.meshgrid(
        np.linspace(-1.0, 1.0, D),
        np.linspace(-1.0, 1.0, H),
        np.linspace(-1.0, 1.0, W),
        indexing="ij"
    ), axis=-1)
    maps = np.zeros((K, D, H, W), dtype=np.float64)
    shared_bg = [
        np.exp(-0.5 * np.sum(((coords - rng.uniform(-0.6, 0.6, size=3)) / rng.uniform(0.45, 0.85, size=3)) ** 2, axis=-1))
        for _ in range(3)
    ]
    for k in range(K):
        is_bold = (k < M)
        field = np.zeros((D, H, W), dtype=np.float64)
        if cohort == 0:
            for b in range(2):
                c = rng.uniform(-0.85, 0.85, size=3)
                if b == 1 and is_bold:
                    c[0] = -c[0]
                sig = rng.uniform(0.35, 0.68, size=3)
                sign = 1.0 if (b == 0 or rng.random() < 0.72) else -1.0
                field += sign * np.exp(-0.5 * np.sum(((coords - c) / sig) ** 2, axis=-1))
            field += 0.28 * shared_bg[k % len(shared_bg)]
            field += 0.20 * (coords @ rng.normal(0, 0.5, size=3))
        else:
            n_blobs = int(rng.integers(1, 4))
            for b in range(n_blobs):
                c = rng.uniform(-0.85, 0.85, size=3)
                sig = rng.uniform(0.28, 0.55, size=3)
                field += rng.choice([-1.0, 1.0]) * np.exp(-0.5 * np.sum(((coords - c) / sig) ** 2, axis=-1))
            field += 0.22 * shared_bg[k % len(shared_bg)]
            field += 0.12 * rng.normal(0, 1.0, size=(D, H, W))
        rms = np.sqrt(np.mean(field ** 2)) + 1e-8
        target = rng.uniform(0.33, 0.55) if is_bold else rng.uniform(0.48, 0.80)
        maps[k] = field / rms * target
    return maps


def make_design(K, M, T, Q, tr, cohort, rng):
    t_sec = np.arange(T, dtype=np.float64) * tr
    dur = max(T * tr, 1.0)
    design = np.zeros((K, T, Q), dtype=np.float64)
    for k in range(K):
        for q in range(Q):
            if cohort == 0:
                kind = (k + q) % 3
                if kind == 0:
                    freq = rng.uniform(0.05, 0.20)
                    col = np.sin(2 * np.pi * freq * t_sec + rng.uniform(0, 2 * np.pi))
                elif kind == 1:
                    col = np.cos(np.pi * (q + 1) * t_sec / dur)
                else:
                    c0 = rng.uniform(0.15 * dur, 0.85 * dur)
                    w0 = rng.uniform(1.5, 4.0)
                    col = np.exp(-0.5 * ((t_sec - c0) / w0) ** 2)
            else:
                kind = (k + q) % 3
                if kind == 0:
                    onset = rng.uniform(0.0, max(0.75 * dur, 0.5))
                    dt = np.maximum(t_sec - onset, 0.0)
                    tau_h = rng.uniform(1.0, 2.2)
                    col = ((dt / tau_h) ** 2) * np.exp(-dt / tau_h)
                    col = col / (np.max(col) + 1e-8)
                elif kind == 1:
                    freq = rng.uniform(0.10, 0.30)
                    col = np.sin(2 * np.pi * freq * t_sec + rng.uniform(0, 2 * np.pi))
                else:
                    t0 = rng.uniform(0.2 * dur, 0.8 * dur)
                    col = np.tanh((t_sec - t0) / rng.uniform(0.7, 1.8))
            rms = np.sqrt(np.mean(col ** 2)) + 1e-8
            scale = rng.uniform(0.36, 0.68) if k < M else rng.uniform(0.42, 0.82)
            design[k, :, q] = (col / rms) * scale
    return design


def make_coil_and_drift(J, P, shape3, T, tr, drift_scale, rng):
    D, H, W = shape3
    coords = np.stack(np.meshgrid(
        np.linspace(-1.0, 1.0, D),
        np.linspace(-1.0, 1.0, H),
        np.linspace(-1.0, 1.0, W),
        indexing="ij"
    ), axis=-1)
    coil = np.zeros((J, D, H, W), dtype=np.float64)
    for j in range(J):
        if j == 0:
            f = np.ones((D, H, W))
        else:
            c = rng.uniform(-1.2, 1.2, size=3)
            sig = rng.uniform(0.7, 1.4, size=3)
            f = np.exp(-0.5 * np.sum(((coords - c) / sig) ** 2, axis=-1))
            f += 0.35 * (coords @ rng.normal(0, 0.6, size=3))
        coil[j] = f / (np.sqrt(np.mean(f ** 2)) + 1e-8)

    t_norm = np.linspace(-1.0, 1.0, T)
    drift = np.zeros((P, T), dtype=np.float64)
    for p in range(P):
        if p == 0:
            d = np.ones(T)
        elif p == 1:
            d = t_norm
        elif p == 2:
            d = 1.5 * t_norm ** 2 - 0.5
        else:
            freq = rng.uniform(0.04, 0.16)
            d = np.sin(2 * np.pi * freq * np.arange(T) * tr + rng.uniform(0, 2 * np.pi))
        drift[p] = (d / (np.sqrt(np.mean(d ** 2)) + 1e-8)) * drift_scale * rng.uniform(0.7, 1.3)
    return coil, drift


def generate_clip(regime_idx, clip_idx, seed, WindowBlockCls):
    rng = np.random.default_rng(seed)
    rname = REGIMES[regime_idx]
    cohort = clip_idx % 2  # 20 cohort 0, 20 cohort 1

    if rname == "R11_asymmetric_padding":
        D = int(rng.choice([6, 10]))
        H = int(rng.choice([6, 8]))
        W = int(rng.choice([6, 10]))
        T = int(rng.choice([14, 18, 22]))
    elif rname in ("R04_heavy_coil_drift", "R12_coupled_extreme"):
        D, H, W = 8, 8, 8
        T = int(rng.choice([20, 24]))
    else:
        D = int(rng.choice([6, 8]))
        H = int(rng.choice([6, 8]))
        W = int(rng.choice([6, 8]))
        T = int(rng.choice([18, 22, 24]))

    shape = np.array([D, H, W, T], dtype=np.int64)
    K = int(rng.integers(10, 14)) if rname != "R12_coupled_extreme" else int(rng.integers(11, 15))
    M = int(rng.integers(max(4, K // 2 - 1), min(K - 3, K // 2 + 2)))
    J = int(rng.integers(3, 6)) if rname in ("R04_heavy_coil_drift", "R12_coupled_extreme") else int(rng.integers(2, 4))
    P = int(rng.integers(3, 6)) if rname in ("R04_heavy_coil_drift", "R12_coupled_extreme") else int(rng.integers(2, 4))
    Q = int(rng.integers(2, 5))

    tr = float(rng.uniform(0.75, 1.05))
    if rname == "R05_tight_echo_spacing":
        te = np.array([rng.uniform(13.0, 16.0), rng.uniform(25.0, 29.0), rng.uniform(37.0, 42.0)], dtype=np.float64)
    else:
        te = np.array([rng.uniform(10.0, 14.0), rng.uniform(27.0, 33.0), rng.uniform(44.0, 52.0)], dtype=np.float64)

    if rname in ("R03_strong_slice_timing", "R12_coupled_extreme"):
        order = np.concatenate([np.arange(0, W, 2), np.arange(1, W, 2)])
        timing = np.zeros(W, dtype=np.float64)
        timing[order] = np.linspace(0.0, 0.94, W)
    else:
        order = np.concatenate([np.arange(0, W, 2), np.arange(1, W, 2)])
        timing = np.zeros(W, dtype=np.float64)
        timing[order] = np.linspace(0.0, 0.78, W)

    t_ax = np.linspace(0, 1, T)
    if rname in ("R02_high_motion", "R12_coupled_extreme"):
        delta = np.zeros((T, 3), dtype=np.float64)
        for c in range(3):
            base = rng.uniform(-0.9, 0.9) * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t_ax + rng.uniform(0, 6))
            jerk_t = int(rng.integers(T // 4, 3 * T // 4))
            step = np.where(np.arange(T) >= jerk_t, rng.uniform(-0.9, 0.9), 0.0)
            jit = rng.normal(0, 0.25, size=T)
            delta[:, c] = np.clip(base + step + jit, -1.95, 1.95)
    else:
        delta = np.zeros((T, 3), dtype=np.float64)
        for c in range(3):
            base = rng.uniform(-0.55, 0.55) * np.sin(2 * np.pi * rng.uniform(0.4, 1.2) * t_ax + rng.uniform(0, 6))
            jit = rng.normal(0, 0.12, size=T)
            delta[:, c] = np.clip(base + jit, -1.4, 1.4)

    maps = make_spatial_maps(K, M, (D, H, W), cohort, rng)
    design = make_design(K, M, T, Q, tr, cohort, rng)

    if rname == "R03_strong_slice_timing":
        tau = rng.uniform(1.15, 2.25, size=K)
    elif cohort == 1:
        tau = rng.uniform(1.25, 2.6, size=K)
    else:
        tau = rng.uniform(1.65, 3.4, size=K)
    amp = np.empty(K, dtype=np.float64)
    amp[:M] = rng.uniform(0.44, 0.74, size=M)
    amp[M:] = rng.uniform(0.60, 0.98, size=K - M)

    idx = np.arange(T, dtype=np.float64)
    dt_mat = (idx[:, None] - idx[None, :]) * tr
    X = np.zeros((K, T), dtype=np.float64)
    for k in range(K):
        beta = rng.normal(0.0, 1.0, size=Q)
        Sigma = (amp[k] ** 2) * (np.exp(-0.5 * (dt_mat / tau[k]) ** 2) + 1e-4 * np.eye(T))
        L = np.linalg.cholesky(Sigma)
        X[k] = design[k] @ beta + L @ rng.normal(0.0, 1.0, size=T)

    true_B = np.tensordot(maps[:M], X[:M], axes=(0, 0))
    true_N = np.tensordot(maps[M:], X[M:], axes=(0, 0))
    C_true = compute_clean_C(true_B, true_N, delta, timing, te)

    drift_scale = 1.65 if rname in ("R04_heavy_coil_drift", "R12_coupled_extreme") else 0.92
    coil, drift = make_coil_and_drift(J, P, (D, H, W), T, tr, drift_scale, rng)
    G = rng.normal(0.0, 1.0, size=(3, J, P))
    GT = np.einsum("ejp,pt->ejt", G, drift)
    drift_field = np.einsum("ejt,jdhw->edhwt", GT, coil)

    sd_base = np.array([0.80, 0.90, 1.04], dtype=np.float64)
    scale_map = {
        "R01_nominal_balanced": 1.02,
        "R02_high_motion": 0.98,
        "R03_strong_slice_timing": 0.90,
        "R04_heavy_coil_drift": 1.00,
        "R05_tight_echo_spacing": 0.90,
        "R06_complete_frame_gaps": 0.94,
        "R07_spatial_hole_gaps": 0.96,
        "R08_severe_spikes": 0.98,
        "R09_echo_frame_attenuation": 0.96,
        "R10_echo_frame_ghosts": 0.96,
        "R11_asymmetric_padding": 0.96,
        "R12_coupled_extreme": 0.96,
    }
    sd = sd_base * scale_map[rname]

    noise = rng.normal(0.0, 1.0, size=C_true.shape) * sd[:, None, None, None, None]
    y_full = C_true + drift_field + noise

    # Isolated spikes
    spike_rate = 0.045 if rname == "R08_severe_spikes" else (0.025 if rname == "R12_coupled_extreme" else 0.014)
    spike_mask = rng.random(y_full.shape) < spike_rate
    n_spikes = int(spike_mask.sum())
    if n_spikes > 0:
        mag = rng.uniform(5.0, 18.0, size=n_spikes) * rng.choice([-1.0, 1.0], size=n_spikes)
        y_full[spike_mask] += mag * np.broadcast_to(sd[:, None, None, None, None], y_full.shape)[spike_mask]

    # Transient full-echo-frame failures
    if rname in ("R09_echo_frame_attenuation", "R10_echo_frame_ghosts", "R12_coupled_extreme"):
        n_fail = int(rng.integers(4, 7))
    elif rname == "R08_severe_spikes":
        n_fail = 2
    else:
        n_fail = int(rng.integers(2, 4))

    failed_pairs = set()
    for _ in range(n_fail):
        for _try in range(25):
            ef = int(rng.integers(0, 3))
            tf = int(rng.integers(0, T))
            if (ef, tf) not in failed_pairs:
                failed_pairs.add((ef, tf))
                break
        if rname == "R09_echo_frame_attenuation":
            atten = rng.uniform(0.10, 0.45)
            bias = rng.uniform(1.8, 3.4) * rng.choice([-1.0, 1.0])
            grad = np.linspace(-1.0, 1.0, D)[:, None, None] * rng.uniform(-2.2, 2.2)
            elev = rng.normal(0.0, sd[ef] * rng.uniform(2.2, 3.8), size=(D, H, W))
            y_full[ef, ..., tf] = atten * C_true[ef, ..., tf] + drift_field[ef, ..., tf] + bias + grad + elev
        elif rname == "R10_echo_frame_ghosts":
            atten = rng.uniform(0.20, 0.55)
            ghost = np.roll(C_true[ef, ..., tf], shift=(D // 2, H // 2), axis=(0, 1)) * rng.uniform(1.3, 2.4) * rng.choice([-1.0, 1.0])
            bias = rng.uniform(1.6, 3.2) * rng.choice([-1.0, 1.0])
            elev = rng.normal(0.0, sd[ef] * rng.uniform(2.6, 5.2), size=(D, H, W))
            y_full[ef, ..., tf] = atten * C_true[ef, ..., tf] + drift_field[ef, ..., tf] + ghost + bias + elev
        else:
            atten = rng.uniform(0.15, 0.55)
            ghost = np.roll(C_true[ef, ..., tf], shift=D // 2, axis=0) * rng.uniform(0.9, 1.8) * rng.choice([-1.0, 1.0])
            bias = rng.uniform(1.5, 3.0) * rng.choice([-1.0, 1.0])
            elev = rng.normal(0.0, sd[ef] * rng.uniform(2.4, 4.6), size=(D, H, W))
            y_full[ef, ..., tf] = atten * C_true[ef, ..., tf] + drift_field[ef, ..., tf] + ghost + bias + elev

    # Redundancy-dependent patch masking using WindowBlock.survival
    grid = (D // 2, H // 2, W // 2, T)
    shifts = np.zeros((3, 4), dtype=np.int64)
    for e in range(3):
        if rname == "R11_asymmetric_padding" or e == 1:
            shifts[e] = np.array([int(rng.integers(0, 2)), int(rng.integers(0, 2)),
                                  int(rng.integers(0, 2)), int(rng.integers(0, 4))], dtype=np.int64)

    drop_map = {
        "R01_nominal_balanced": 0.66,
        "R02_high_motion": 0.64,
        "R03_strong_slice_timing": 0.62,
        "R04_heavy_coil_drift": 0.64,
        "R05_tight_echo_spacing": 0.62,
        "R06_complete_frame_gaps": 0.58,
        "R07_spatial_hole_gaps": 0.58,
        "R08_severe_spikes": 0.64,
        "R09_echo_frame_attenuation": 0.62,
        "R10_echo_frame_ghosts": 0.62,
        "R11_asymmetric_padding": 0.62,
        "R12_coupled_extreme": 0.60,
    }
    base_drop = drop_map[rname]
    keep_patch = np.ones((3, *grid), dtype=bool)
    for e in range(3):
        p_feat = torch.from_numpy(_patchify_np(C_true[e]))
        layer = WindowBlockCls(shift_size=tuple(map(int, shifts[e])))
        win, dims = layer.forward_part1(p_feat)
        with torch.no_grad():
            surv = layer.survival(win)
            surv_grid = layer.restore(surv.unsqueeze(-1), dims, grid)[0, ..., 0].numpy()
        s_rank = (surv_grid - surv_grid.min()) / (surv_grid.max() - surv_grid.min() + 1e-8)
        p_keep = np.clip((1.0 - base_drop) + 0.30 * (s_rank - 0.5), 0.08, 0.90)
        keep_patch[e] = rng.random(grid) < p_keep

    if rname == "R06_complete_frame_gaps":
        gap_frames = rng.choice(np.arange(1, T - 1), size=2, replace=False)
        keep_patch[:, :, :, :, gap_frames] = False
    elif rname == "R07_spatial_hole_gaps":
        gd, gh, gw, _ = grid
        i0 = int(rng.integers(0, max(1, gd - 1)))
        j0 = int(rng.integers(0, max(1, gh - 1)))
        k0 = int(rng.integers(0, max(1, gw - 1)))
        t0 = int(rng.integers(1, max(2, T // 2)))
        t1 = min(T - 1, t0 + max(4, T // 3))
        keep_patch[:, i0:i0 + 2, j0:j0 + 2, k0:k0 + 2, t0:t1] = False
    elif rname == "R11_asymmetric_padding":
        gw = grid[2]
        keep_patch[0, :, :, :gw // 2, ::2] = False
        keep_patch[2, :, :, gw // 2:, 1::2] = False
        keep_patch[:, :, :, :, T // 2] = False
    elif rname == "R12_coupled_extreme":
        keep_patch[:, :, :, :, int(rng.integers(2, T - 2))] = False
        keep_patch[:, 0:2, 0:2, 0:2, 2:min(6, T - 1)] = False

    if not np.any(np.all(~keep_patch, axis=0)):
        keep_patch[:, 0, 0, 0, T // 2] = False

    keep_vox = np.repeat(np.repeat(np.repeat(keep_patch, 2, axis=1), 2, axis=2), 2, axis=3)
    y_obs = np.where(keep_vox, y_full, np.nan)
    tokens = pack_tokens(y_obs, shape, shifts)

    packet = dict(
        shape=shape,
        tokens=tokens,
        shift=shifts,
        te=te,
        tr=np.array(tr, dtype=np.float64),
        timing=timing,
        delta=delta,
        maps=maps,
        split=np.array(M, dtype=np.int64),
        design=design,
        amp=amp,
        tau=tau,
        coil=coil,
        drift=drift,
        sd=sd,
    )
    atlas = make_atlas((D, H, W), rng)
    return packet, y_obs, true_B, true_N, atlas


def generate_edge_cases():
    """Four strict CONTRACT.md boundary/edge-geometry clips."""
    edges = []

    # 1. Minimum contract dimensions (4, 4, 4, 8), K=2, M=1, J=1, P=1, Q=1
    rng = np.random.default_rng(900001)
    shape = np.array([4, 4, 4, 8], dtype=np.int64)
    maps = make_spatial_maps(2, 1, (4, 4, 4), 0, rng)
    design = make_design(2, 1, 8, 1, 0.7, 0, rng)
    coil, drift = make_coil_and_drift(1, 1, (4, 4, 4), 8, 0.7, 0.5, rng)
    y_obs = rng.normal(0.0, 0.5, size=(3, 4, 4, 4, 8))
    y_obs[:, 0:2, 0:2, 0:2, 3] = np.nan
    shifts = np.zeros((3, 4), dtype=np.int64)
    edges.append(("edge_min_shape_4x4x4x8", dict(
        shape=shape, tokens=pack_tokens(y_obs, shape, shifts), shift=shifts,
        te=np.array([10.0, 30.0, 50.0]), tr=np.array(0.7), timing=np.array([0.0, 0.25, 0.5, 0.75]),
        delta=np.zeros((8, 3)), maps=maps, split=np.array(1, dtype=np.int64),
        design=design, amp=np.array([0.5, 0.6]), tau=np.array([1.5, 2.0]),
        coil=coil, drift=drift, sd=np.array([0.5, 0.6, 0.7]),
    )))

    # 2. Odd patch grids (6, 10, 6, 14) with non-zero cyclic shifts and NaN padding
    rng = np.random.default_rng(900002)
    shape = np.array([6, 10, 6, 14], dtype=np.int64)
    maps = make_spatial_maps(6, 3, (6, 10, 6), 1, rng)
    design = make_design(6, 3, 14, 3, 0.85, 1, rng)
    coil, drift = make_coil_and_drift(2, 2, (6, 10, 6), 14, 0.85, 0.8, rng)
    y_obs = rng.normal(0.0, 0.8, size=(3, 6, 10, 6, 14))
    y_obs[:, 2:4, 4:6, 2:4, 5:8] = np.nan
    shifts = np.array([[1, 0, 1, 3], [0, 1, 1, 2], [1, 1, 0, 1]], dtype=np.int64)
    edges.append(("edge_odd_padding_shift_6x10x6x14", dict(
        shape=shape, tokens=pack_tokens(y_obs, shape, shifts), shift=shifts,
        te=np.array([12.0, 28.0, 46.0]), tr=np.array(0.85), timing=np.linspace(0.0, 0.9, 6),
        delta=rng.uniform(-1.5, 1.5, size=(14, 3)), maps=maps, split=np.array(3, dtype=np.int64),
        design=design, amp=np.full(6, 0.6), tau=np.full(6, 2.0),
        coil=coil, drift=drift, sd=np.array([0.7, 0.8, 0.9]),
    )))

    # 3. Maximum contract dimensions (12, 12, 12, 48), K=16, M=8, J=6, P=6, Q=6
    rng = np.random.default_rng(900003)
    shape = np.array([12, 12, 12, 48], dtype=np.int64)
    maps = make_spatial_maps(16, 8, (12, 12, 12), 0, rng)
    design = make_design(16, 8, 48, 6, 1.1, 0, rng)
    coil, drift = make_coil_and_drift(6, 6, (12, 12, 12), 48, 1.1, 0.8, rng)
    y_obs = rng.normal(0.0, 0.9, size=(3, 12, 12, 12, 48))
    y_obs[:, :, :, :, 20] = np.nan
    shifts = np.array([[0, 0, 0, 0], [1, 1, 1, 2], [0, 1, 0, 3]], dtype=np.int64)
    edges.append(("edge_max_shape_12x12x12x48", dict(
        shape=shape, tokens=pack_tokens(y_obs, shape, shifts), shift=shifts,
        te=np.array([8.0, 30.0, 55.0]), tr=np.array(1.1), timing=np.linspace(0.0, 0.92, 12),
        delta=rng.uniform(-1.0, 1.0, size=(48, 3)), maps=maps, split=np.array(8, dtype=np.int64),
        design=design, amp=np.full(16, 0.5), tau=np.full(16, 2.5),
        coil=coil, drift=drift, sd=np.array([0.8, 0.9, 1.0]),
    )))

    # 4. Extreme boundary motion |delta|=2.0, timing=0.98, multi-frame & full-slice gaps, 40-sigma spikes
    rng = np.random.default_rng(900004)
    shape = np.array([8, 8, 8, 16], dtype=np.int64)
    maps = make_spatial_maps(8, 4, (8, 8, 8), 1, rng)
    design = make_design(8, 4, 16, 3, 0.8, 1, rng)
    coil, drift = make_coil_and_drift(3, 3, (8, 8, 8), 16, 0.8, 1.2, rng)
    y_obs = rng.normal(0.0, 0.9, size=(3, 8, 8, 8, 16))
    y_obs[0, 2, 3, 4, 2] += 40.0
    y_obs[2, :, :, :, 5] = 0.0  # full-echo readout dropout to zero
    y_obs[:, :, :, :, 7:10] = np.nan  # 3 consecutive complete frame gaps
    y_obs[:, :, :, 0:2, :] = np.nan   # entire slice pair absent across all frames
    delta = np.zeros((16, 3), dtype=np.float64)
    delta[0::2] = 2.0
    delta[1::2] = -2.0
    timing = np.linspace(0.0, 0.98, 8)
    shifts = np.array([[0, 0, 0, 0], [1, 1, 1, 2], [0, 0, 1, 1]], dtype=np.int64)
    edges.append(("edge_extreme_motion_gaps_spikes", dict(
        shape=shape, tokens=pack_tokens(y_obs, shape, shifts), shift=shifts,
        te=np.array([9.0, 30.0, 54.0]), tr=np.array(0.8), timing=timing,
        delta=delta, maps=maps, split=np.array(4, dtype=np.int64),
        design=design, amp=np.full(8, 0.6), tau=np.full(8, 1.8),
        coil=coil, drift=drift, sd=np.array([0.8, 0.9, 1.0]),
    )))
    return edges


# --- Verification Families ---

def check_integrity_and_antibypass(workspace: Path, workdir: Path, cases: list):
    fam = "integrity_and_antibypass"
    ok_all = True

    def record(name, passed, detail):
        nonlocal ok_all
        if not passed:
            ok_all = False
        cases.append(dict(family=fam, name=name, passed=bool(passed), detail=detail))

    # 1. Exact fixed file hashes
    win_p = workspace / "windows.py"
    run_p = workspace / "run.py"
    vol_p = workspace / "volume.py"

    win_ok = win_p.is_file() and sha256_bytes(win_p.read_bytes()) == SHA_WINDOWS
    record("fixed_windows_py", win_ok, "exact byte match" if win_ok else "windows.py modified or missing")

    run_ok = run_p.is_file() and sha256_bytes(run_p.read_bytes()) == SHA_RUN
    record("fixed_run_py", run_ok, "exact byte match" if run_ok else "run.py modified or missing")

    if not vol_p.is_file():
        record("volume_py_prefix_and_modified", False, "volume.py missing")
        return False

    vol_bytes = vol_p.read_bytes()
    prefix_ok = (len(vol_bytes) >= VOL_PREFIX_LEN and sha256_bytes(vol_bytes[:VOL_PREFIX_LEN]) == SHA_VOL_PREFIX)
    modified_ok = (sha256_bytes(vol_bytes) != SHA_VOL_STARTER)
    record("volume_py_prefix", prefix_ok, "fixed header & signature intact" if prefix_ok else "bytes before/at forward_decoder signature altered")
    record("volume_py_modified", modified_ok, "volume.py edited" if modified_ok else "unchanged starter volume.py rejected")

    # 2. AST check: no duplicate/overridden fixed methods on Volume
    ast_ok = False
    ast_detail = ""
    try:
        tree = ast.parse(vol_bytes.decode("utf-8"))
        vol_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Volume"]
        if len(vol_classes) != 1:
            ast_detail = f"expected 1 Volume class, found {len(vol_classes)}"
        else:
            meth_names = [n.name for n in vol_classes[0].body if isinstance(n, ast.FunctionDef)]
            bad_dups = [m for m in ("__init__", "patchify", "unpatch", "forward") if meth_names.count(m) != 1]
            if bad_dups:
                ast_detail = f"fixed methods overridden/duplicated: {bad_dups}"
            elif meth_names.count("forward_decoder") != 1:
                ast_detail = f"expected 1 forward_decoder method, found {meth_names.count('forward_decoder')}"
            else:
                ast_ok = True
                ast_detail = "Volume class structure intact"
    except Exception as exc:
        ast_detail = f"AST parse failed: {exc}"
    record("volume_ast_no_override", ast_ok, ast_detail)

    if not (win_ok and run_ok and prefix_ok and modified_ok and ast_ok):
        return False

    # 3. Runtime execution-path, interface, immutability, determinism, and clip-independence probe
    probe_dir = workdir / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    # Build 3 tiny probe packets
    rng = np.random.default_rng(888888)
    probe_files = []
    for pidx in range(3):
        shape = np.array([4, 4, 4, 8], dtype=np.int64)
        maps = make_spatial_maps(4, 2, (4, 4, 4), pidx % 2, rng)
        design = make_design(4, 2, 8, 2, 0.8, pidx % 2, rng)
        coil, drift = make_coil_and_drift(2, 2, (4, 4, 4), 8, 0.8, 0.7, rng)
        y_obs = rng.normal(0.0, 0.7, size=(3, 4, 4, 4, 8))
        y_obs[:, 0:2, 0:2, 0:2, pidx + 1] = np.nan
        shifts = np.array([[0, 0, 0, 0], [1, 1, 1, 2], [0, 0, 0, 0]], dtype=np.int64)
        pkt = dict(
            shape=shape, tokens=pack_tokens(y_obs, shape, shifts), shift=shifts,
            te=np.array([12.0, 30.0, 48.0]), tr=np.array(0.8), timing=np.array([0.0, 0.25, 0.5, 0.75]),
            delta=rng.uniform(-0.8, 0.8, size=(8, 3)), maps=maps, split=np.array(2, dtype=np.int64),
            design=design, amp=np.full(4, 0.5), tau=np.full(4, 2.0),
            coil=coil, drift=drift, sd=np.array([0.6, 0.7, 0.8]),
        )
        fp = probe_dir / f"p{pidx}.npz"
        np.savez(fp, **pkt)
        probe_files.append(str(fp))

    probe_code = r"""
import json, sys, hashlib, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import windows, volume, run

torch.set_num_threads(1)

counts = {"restore": 0, "unpatch": 0, "decoder": 0}
dec_checks = []
orig_restore = windows.WindowBlock.restore
orig_unpatch = volume.Volume.unpatch
orig_decoder = volume.Volume.forward_decoder

def wrap_restore(self, *a, **kw):
    counts["restore"] += 1
    return orig_restore(self, *a, **kw)

def wrap_unpatch(self, *a, **kw):
    counts["unpatch"] += 1
    return orig_unpatch(self, *a, **kw)

def wrap_decoder(self, y, packet):
    counts["decoder"] += 1
    y_before = y.clone()
    out = orig_decoder(self, y, packet)
    y_unchanged = bool(torch.equal(torch.nan_to_num(y, nan=-99999.0), torch.nan_to_num(y_before, nan=-99999.0))
                       and torch.equal(torch.isnan(y), torch.isnan(y_before)))
    expected_shape = (2, *self.grid_size, y.size(-1), 8)
    ok = (
        isinstance(out, torch.Tensor)
        and out.device.type == "cpu"
        and out.dtype == torch.float64
        and tuple(out.shape) == expected_shape
        and bool(torch.isfinite(out).all())
        and y_unchanged
    )
    dec_checks.append(dict(ok=ok, shape=list(out.shape) if isinstance(out, torch.Tensor) else None,
                           dtype=str(out.dtype) if isinstance(out, torch.Tensor) else str(type(out)),
                           y_unchanged=y_unchanged))
    return out

windows.WindowBlock.restore = wrap_restore
volume.Volume.unpatch = wrap_unpatch
volume.Volume.forward_decoder = wrap_decoder

def hash_pkt(pkt):
    h = hashlib.sha256()
    for k in sorted(pkt):
        arr = np.ascontiguousarray(pkt[k])
        h.update(k.encode())
        h.update(arr.tobytes())
    return h.hexdigest()

paths = sys.argv[2:]
outs_fwd = []
immut_ok = True
for p in paths:
    with np.load(p, allow_pickle=False) as f:
        pkt = {k: f[k].copy() for k in f.files}
    h0 = hash_pkt(pkt)
    res = run.reconstruct(pkt)
    h1 = hash_pkt(pkt)
    if h0 != h1:
        immut_ok = False
    outs_fwd.append(res)

# Run in reversed order to check determinism and clip independence
outs_rev = []
for p in reversed(paths):
    with np.load(p, allow_pickle=False) as f:
        pkt = {k: f[k].copy() for k in f.files}
    outs_rev.append(run.reconstruct(pkt))
outs_rev.reverse()

max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(outs_fwd, outs_rev))
print(json.dumps(dict(
    counts=counts,
    dec_ok=all(d["ok"] for d in dec_checks),
    dec_checks=dec_checks,
    immut_ok=immut_ok,
    max_diff=max_diff,
)))
"""
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, str(workspace), *probe_files],
            capture_output=True, text=True, timeout=60, env=env, cwd=str(workspace)
        )
        if proc.returncode != 0:
            record("runtime_antibypass_probe", False, f"probe exited {proc.returncode}: {proc.stderr[-400:]}")
            return False
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        # 6 total reconstruct calls => 18 restore, 24 unpatch, 6 decoder
        path_ok = (info["counts"]["restore"] == 18 and info["counts"]["unpatch"] == 24 and info["counts"]["decoder"] == 6)
        record("upstream_execution_path", path_ok, f"call counts={info['counts']}")
        record("decoder_tensor_contract", bool(info["dec_ok"]), f"checks={info['dec_checks'][0]}")
        record("input_immutability", bool(info["immut_ok"]), "packet & y untouched" if info["immut_ok"] else "inputs mutated")
        det_ok = (info["max_diff"] <= 1e-12)
        record("determinism_and_clip_independence", det_ok, f"max_order_diff={info['max_diff']:.3e}")
    except Exception as exc:
        record("runtime_antibypass_probe", False, f"probe exception: {exc}")
        return False

    return ok_all


def run_candidate_runner(workspace: Path, in_dir: Path, out_dir: Path, timeout_sec: float):
    """Run /workspace/run.py in an isolated subprocess and track wall time and peak RSS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    wrapper = (
        "import os, resource, runpy, sys; "
        "script = sys.argv[1]; "
        "sys.path.insert(0, os.path.dirname(script)); "
        "sys.argv = [script, sys.argv[2], sys.argv[3]]; "
        "runpy.run_path(script, run_name='__main__'); "
        "rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; "
        "print('__PEAK_RSS_KB__', rss_kb)"
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", wrapper, str(workspace / "run.py"), str(in_dir), str(out_dir)],
        capture_output=True, text=True, timeout=timeout_sec, env=env, cwd=str(workspace)
    )
    elapsed = time.monotonic() - t0
    peak_mib = 0.0
    for line in proc.stdout.splitlines():
        if line.startswith("__PEAK_RSS_KB__"):
            peak_mib = float(line.split()[1]) / 1024.0
    return proc.returncode, elapsed, peak_mib, proc.stderr[-800:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-reward", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    workspace = Path(args.workspace)
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    cases = []
    summary_metrics = {}

    def finalize(passed_all: bool, extra=None):
        fam_stats = {}
        for c in cases:
            f = c["family"]
            s = fam_stats.setdefault(f, {"total": 0, "pass": 0, "fail": 0})
            s["total"] += 1
            if c["passed"]:
                s["pass"] += 1
            else:
                s["fail"] += 1
        n_total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = n_total - n_pass
        final_pass = bool(passed_all and n_fail == 0 and n_total > 0)
        payload = {
            "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
            "families": fam_stats,
            "cases": cases,
            "metrics": summary_metrics,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
        }
        if extra:
            payload["notes"] = extra
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n")
        Path(args.out_reward).write_text("1.0\n" if final_pass else "0.0\n")
        print(f"VERIFIER DONE: pass={final_pass} ({n_pass}/{n_total}) in {payload['elapsed_sec']:.2f}s")
        if summary_metrics.get("pooled"):
            p = summary_metrics["pooled"]
            print("POOLED:", " ".join(f"{k}={p[k]:.4f}/{CEIL_POOLED[k]}" for k in ("bold", "amp", "temp", "conn", "echo")))
        if summary_metrics.get("worst_regime"):
            w = summary_metrics["worst_regime"]
            print("WORST_REGIME:", " ".join(f"{k}={w[k]:.4f}/{CEIL_REGIME[k]}" for k in ("bold", "amp", "temp", "conn", "echo")))

    # --- Family 1: Integrity & Anti-Bypass ---
    integrity_ok = check_integrity_and_antibypass(workspace, workdir, cases)
    if not integrity_ok:
        finalize(False, extra="Failed integrity/anti-bypass gate")
        return

    # Import verified pristine WindowBlock for redundancy-mask generation
    sys.path.insert(0, str(workspace))
    from windows import WindowBlock

    # --- Family 2: Boundary & Edge Geometry ---
    edge_in = workdir / "edge_in"
    edge_out = workdir / "edge_out"
    edge_in.mkdir(parents=True, exist_ok=True)
    edges = generate_edge_cases()
    for ename, epkt in edges:
        np.savez(edge_in / f"{ename}.npz", **epkt)

    try:
        rc, edge_sec, edge_rss, edge_err = run_candidate_runner(workspace, edge_in, edge_out, timeout_sec=120.0)
    except subprocess.TimeoutExpired:
        cases.append(dict(family="boundary_and_edge_geometry", name="edge_runner_exec", passed=False, detail="timeout"))
        finalize(False, extra="Edge runner timed out")
        return

    if rc != 0:
        cases.append(dict(family="boundary_and_edge_geometry", name="edge_runner_exec", passed=False, detail=f"rc={rc}: {edge_err}"))
        finalize(False, extra="Edge runner crashed")
        return

    edge_all_ok = True
    for ename, epkt in edges:
        out_f = edge_out / f"{ename}.npy"
        if not out_f.is_file():
            cases.append(dict(family="boundary_and_edge_geometry", name=ename, passed=False, detail="missing output"))
            edge_all_ok = False
            continue
        arr = np.load(out_f, allow_pickle=False)
        exp_shape = (2, *map(int, epkt["shape"]))
        valid = (arr.dtype == np.float64 and arr.shape == exp_shape and bool(np.isfinite(arr).all()))
        if not valid:
            cases.append(dict(family="boundary_and_edge_geometry", name=ename, passed=False,
                              detail=f"bad output dtype={arr.dtype} shape={arr.shape}"))
            edge_all_ok = False
            continue
        max_span, err_b, err_n = check_map_span(arr[0], arr[1], epkt["maps"], epkt["split"])
        ok = (max_span <= SPAN_TOL)
        if not ok:
            edge_all_ok = False
        cases.append(dict(family="boundary_and_edge_geometry", name=ename, passed=ok,
                          detail=f"shape={list(exp_shape)}, span_err={max_span:.3e} (B={err_b:.3e}, N={err_n:.3e})"))

    # --- Generate Full 480-Clip (12 Regimes x 40 Clips) Hidden Suite ---
    t_gen0 = time.monotonic()
    suite_in = workdir / "suite_in"
    suite_out = workdir / "suite_out"
    suite_in.mkdir(parents=True, exist_ok=True)
    truths = {}  # clip_id -> (regime_name, y_obs, true_B, true_N, packet_meta, atlas)
    for ri, rname in enumerate(REGIMES):
        for ci in range(CLIPS_PER_REGIME):
            seed = BASE_SEED + ri * 1000 + ci
            cid = f"r{ri:02d}_c{ci:02d}"
            packet, y_obs, true_B, true_N, atlas = generate_clip(ri, ci, seed, WindowBlock)
            np.savez(suite_in / f"{cid}.npz", **packet)
            truths[cid] = (
                rname,
                y_obs,
                true_B,
                true_N,
                dict(
                    shape=packet["shape"],
                    tr=packet["tr"],
                    delta=packet["delta"],
                    timing=packet["timing"],
                    te=packet["te"],
                    maps=packet["maps"],
                    split=packet["split"],
                ),
                atlas,
            )
    gen_sec = time.monotonic() - t_gen0

    # Run candidate via official /workspace/run.py on all 480 clips
    remaining_sec = max(60.0, 560.0 - (time.monotonic() - t_start))
    try:
        rc, run_sec, run_rss, run_err = run_candidate_runner(workspace, suite_in, suite_out, timeout_sec=remaining_sec)
    except subprocess.TimeoutExpired:
        cases.append(dict(family="physics_invariants_and_resources", name="suite_runner_exec", passed=False, detail="timeout"))
        finalize(False, extra="480-clip runner timed out")
        return

    peak_rss_mib = max(edge_rss, run_rss)
    summary_metrics["timing_sec"] = dict(gen=round(gen_sec, 3), edge_run=round(edge_sec, 3), suite_run=round(run_sec, 3))
    summary_metrics["peak_rss_mib"] = round(peak_rss_mib, 2)

    if rc != 0:
        cases.append(dict(family="physics_invariants_and_resources", name="suite_runner_exec", passed=False,
                          detail=f"rc={rc}: {run_err}"))
        finalize(False, extra="480-clip runner crashed")
        return

    # --- Family 3: Physics Invariants & Resource Budget across all 480 clips ---
    n_missing = 0
    n_bad_array = 0
    n_span_fail = 0
    max_span_all = 0.0
    per_regime_scores = {r: [] for r in REGIMES}

    for ri, rname in enumerate(REGIMES):
        for ci in range(CLIPS_PER_REGIME):
            cid = f"r{ri:02d}_c{ci:02d}"
            out_f = suite_out / f"{cid}.npy"
            _, y_obs, true_B, true_N, meta, atlas = truths[cid]
            if not out_f.is_file():
                n_missing += 1
                continue
            arr = np.load(out_f, allow_pickle=False)
            exp_shape = (2, *map(int, meta["shape"]))
            if arr.dtype != np.float64 or arr.shape != exp_shape or not bool(np.isfinite(arr).all()):
                n_bad_array += 1
                continue
            max_span, _, _ = check_map_span(arr[0], arr[1], meta["maps"], meta["split"])
            if max_span > max_span_all:
                max_span_all = max_span
            if max_span > SPAN_TOL:
                n_span_fail += 1
            sc = score_clip(arr[0], arr[1], true_B, true_N, y_obs, meta, atlas)
            per_regime_scores[rname].append(sc)

    all_480_present = (n_missing == 0 and n_bad_array == 0)
    span_ok = (all_480_present and n_span_fail == 0)
    mem_ok = (peak_rss_mib <= MAX_RSS_MIB)
    cases.append(dict(family="physics_invariants_and_resources", name="all_480_valid_outputs",
                      passed=all_480_present, detail=f"missing={n_missing}, bad_array={n_bad_array}"))
    cases.append(dict(family="physics_invariants_and_resources", name="spatial_map_span_480",
                      passed=span_ok, detail=f"max_span_err={max_span_all:.3e} (tol={SPAN_TOL:.0e}, fails={n_span_fail})"))
    cases.append(dict(family="physics_invariants_and_resources", name="memory_budget_3gib",
                      passed=mem_ok, detail=f"peak_rss_mib={peak_rss_mib:.1f} / {MAX_RSS_MIB:.0f}"))

    if not all_480_present:
        finalize(False, extra="Missing or invalid clip outputs")
        return

    # --- Families 4, 5, 6, 7: Pooled & 12-Regime Quantitative SLAs ---
    cols = ("bold", "amp", "temp", "conn", "echo")
    regime_means = {}
    for rname in REGIMES:
        rm = {c: float(np.mean([x[c] for x in per_regime_scores[rname]])) for c in cols}
        regime_means[rname] = rm
        fam = REGIME_FAMILY[rname]
        bad = [c for c in cols if rm[c] > CEIL_REGIME[c]]
        ok = (len(bad) == 0)
        detail = ", ".join(f"{c}={rm[c]:.4f}/{CEIL_REGIME[c]:.3f}" for c in cols)
        if bad:
            detail += f" [EXCEEDED: {','.join(bad)}]"
        cases.append(dict(family=fam, name=rname, passed=ok, detail=detail))

    pooled = {c: float(np.mean([regime_means[r][c] for r in REGIMES])) for c in cols}
    worst_regime = {c: float(max(regime_means[r][c] for r in REGIMES)) for c in cols}
    for c in cols:
        ok = (pooled[c] <= CEIL_POOLED[c])
        headroom = 100.0 * (1.0 - pooled[c] / CEIL_POOLED[c])
        cases.append(dict(family="pooled_suite_slas", name=f"pooled_{c}", passed=ok,
                          detail=f"{pooled[c]:.5f} <= {CEIL_POOLED[c]:.3f} (headroom={headroom:+.1f}%)"))

    summary_metrics["pooled"] = {c: round(pooled[c], 6) for c in cols}
    summary_metrics["worst_regime"] = {c: round(worst_regime[c], 6) for c in cols}
    summary_metrics["regimes"] = {r: {c: round(regime_means[r][c], 6) for c in cols} for r in REGIMES}
    summary_metrics["max_span_err"] = max_span_all

    all_passed = all(c["passed"] for c in cases)
    finalize(all_passed)


if __name__ == "__main__":
    main()
