#!/usr/bin/env python3
"""Independent blind verifier for causal masked multi-echo volume reconstruction."""

import argparse
import ast
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path("/workspace")
BASE_SEED = 8421000

EXPECTED_WINDOWS_SHA256 = "474d86b533f3ae5d53586d8fa35d308e5a8c93073f64e1d18835249d9496428a"
EXPECTED_RUN_SHA256 = "05dbc180673cc3cd86c8f32a44c638b33fc003579d19499659da0aaa51fab1fc"
STARTER_VOLUME_SHA256 = "09393ccc573bd23e077ec3252c47f835bac08ace4c6ebd6ff1c7394246f2ca85"
EXPECTED_VOLUME_PREFIX_SHA256 = "43fa6660f8b55b160262aedfca9205d1ba96090e1e29bf75a618c8b6449060a1"
VOLUME_PREFIX_MARKER = b"    def forward_decoder(self, y, packet):"

METRICS = ("bold", "amp", "temp", "conn", "echo", "peak")
POOLED_CEILINGS = {
    "bold": 0.125,
    "amp": 0.142,
    "temp": 0.122,
    "conn": 0.059,
    "echo": 0.130,
    "peak": 0.232,
}
REGIME_CEILINGS = {
    "bold": 0.150,
    "amp": 0.184,
    "temp": 0.146,
    "conn": 0.072,
    "echo": 0.160,
    "peak": 0.296,
}

SPAN_TOL = 1e-7
CAUSAL_TOL = 1e-10
DETERMINISM_TOL = 1e-12
MEM_LIMIT_MIB = 3072.0
CLIPS_PER_REGIME = 28

_WB_CACHE = {}
_GRID_CACHE = {}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_grid_coords(shape):
    coords = _GRID_CACHE.get(shape)
    if coords is None:
        D, H, W = shape
        x = np.linspace(-1.0, 1.0, D)[:, None, None]
        y = np.linspace(-1.0, 1.0, H)[None, :, None]
        z = np.linspace(-1.0, 1.0, W)[None, None, :]
        coords = (x, y, z)
        _GRID_CACHE[shape] = coords
    return coords


def get_window_block(wb_cls, shift_tuple):
    wb = _WB_CACHE.get(shift_tuple)
    if wb is None:
        wb = wb_cls(shift_size=shift_tuple)
        _WB_CACHE[shift_tuple] = wb
    return wb


def gp_cov(T, tr, amp, tau):
    idx = np.arange(T, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * tr
    return (amp ** 2) * (np.exp(-0.5 * (dt / tau) ** 2) + 1e-4 * np.eye(T))


def smooth_3d_field(rng, shape, n_blobs=5, n_harm=2, sigma_range=(0.40, 0.88), k_range=(0.45, 2.0)):
    x, y, z = get_grid_coords(shape)
    f = np.zeros(shape, dtype=np.float64)
    for _ in range(n_blobs):
        cx, cy, cz = rng.uniform(-0.9, 0.9, 3)
        sx, sy, sz = rng.uniform(sigma_range[0], sigma_range[1], 3)
        f += rng.normal() * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2 + ((z - cz) / sz) ** 2))
    for _ in range(n_harm):
        kx, ky, kz = rng.uniform(k_range[0], k_range[1], 3)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        f += 0.35 * rng.normal() * np.cos(np.pi * (kx * x + ky * y + kz * z) + ph)
    return f / (np.sqrt(np.mean(f ** 2)) + 1e-12)


def apply_Se_field(field_dhwt, delta_true, w_dhwt, pe_scale_e, timing):
    D, H, W, T = field_dhwt.shape
    t_idx = np.arange(T, dtype=np.int64)
    t_prev = np.maximum(t_idx - 1, 0)
    wt = timing[None, None, :, None]
    blend = (1.0 - wt) * field_dhwt + wt * field_dhwt[..., t_prev]

    px = np.clip(np.arange(D, dtype=np.float64)[:, None, None, None] + delta_true[:, 0][None, None, None, :], 0.0, D - 1.0)
    py = np.clip(np.arange(H, dtype=np.float64)[None, :, None, None] + delta_true[:, 1][None, None, None, :] + pe_scale_e * w_dhwt, 0.0, H - 1.0)
    pz = np.clip(np.arange(W, dtype=np.float64)[None, None, :, None] + delta_true[:, 2][None, None, None, :], 0.0, W - 1.0)

    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    z0 = np.floor(pz).astype(np.int64)
    x1 = np.minimum(x0 + 1, D - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    z1 = np.minimum(z0 + 1, W - 1)
    fx = px - x0; wx0 = 1.0 - fx; wx1 = fx
    fy = py - y0; wy0 = 1.0 - fy; wy1 = fy
    fz = pz - z0; wz0 = 1.0 - fz; wz1 = fz
    tt = t_idx[None, None, None, :]

    return (
        wx0 * wy0 * wz0 * blend[x0, y0, z0, tt]
        + wx0 * wy0 * wz1 * blend[x0, y0, z1, tt]
        + wx0 * wy1 * wz0 * blend[x0, y1, z0, tt]
        + wx0 * wy1 * wz1 * blend[x0, y1, z1, tt]
        + wx1 * wy0 * wz0 * blend[x1, y0, z0, tt]
        + wx1 * wy0 * wz1 * blend[x1, y0, z1, tt]
        + wx1 * wy1 * wz0 * blend[x1, y1, z0, tt]
        + wx1 * wy1 * wz1 * blend[x1, y1, z1, tt]
    )


def apply_Se_static(anat_dhw, delta_true, w_dhwt, pe_scale_e):
    D, H, W = anat_dhw.shape
    px = np.clip(np.arange(D, dtype=np.float64)[:, None, None, None] + delta_true[:, 0][None, None, None, :], 0.0, D - 1.0)
    py = np.clip(np.arange(H, dtype=np.float64)[None, :, None, None] + delta_true[:, 1][None, None, None, :] + pe_scale_e * w_dhwt, 0.0, H - 1.0)
    pz = np.clip(np.arange(W, dtype=np.float64)[None, None, :, None] + delta_true[:, 2][None, None, None, :], 0.0, W - 1.0)

    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    z0 = np.floor(pz).astype(np.int64)
    x1 = np.minimum(x0 + 1, D - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    z1 = np.minimum(z0 + 1, W - 1)
    fx = px - x0; wx0 = 1.0 - fx; wx1 = fx
    fy = py - y0; wy0 = 1.0 - fy; wy1 = fy
    fz = pz - z0; wz0 = 1.0 - fz; wz1 = fz

    return (
        wx0 * wy0 * wz0 * anat_dhw[x0, y0, z0]
        + wx0 * wy0 * wz1 * anat_dhw[x0, y0, z1]
        + wx0 * wy1 * wz0 * anat_dhw[x0, y1, z0]
        + wx0 * wy1 * wz1 * anat_dhw[x0, y1, z1]
        + wx1 * wy0 * wz0 * anat_dhw[x1, y0, z0]
        + wx1 * wy0 * wz1 * anat_dhw[x1, y0, z1]
        + wx1 * wy1 * wz0 * anat_dhw[x1, y1, z0]
        + wx1 * wy1 * wz1 * anat_dhw[x1, y1, z1]
    )


def pack_tokens(y_np, shift, vol_cls, wb_cls):
    E, D, H, W, T = y_np.shape
    vol = vol_cls((D, H, W, T))
    tokens_list = []
    for e in range(E):
        ye = torch.from_numpy(np.ascontiguousarray(y_np[e], dtype=np.float64)).unsqueeze(0).unsqueeze(0)
        patches = vol.patchify(ye)
        layer = get_window_block(wb_cls, tuple(map(int, shift[e])))
        win, _ = layer.forward_part1(patches)
        tokens_list.append(win.numpy())
    return np.stack(tokens_list, axis=0)


def unpack_tokens(tokens, shift, shape, vol_cls, wb_cls):
    D, H, W, T = map(int, shape)
    vol = vol_cls((D, H, W, T))
    grid = (*vol.grid_size, T)
    dims = [1, *((n + s - 1) // s * s for n, s in zip(grid, (2, 2, 2, 4)))]
    data = []
    for win, offset in zip(tokens, shift):
        layer = get_window_block(wb_cls, tuple(map(int, offset)))
        patches = layer.restore(torch.from_numpy(win), dims, grid)
        data.append(vol.unpatch(patches)[0, 0])
    return torch.stack(data).numpy()


def build_survival_mask(rng, y_clean, shift, keep_frac, vol_cls, wb_cls):
    E, D, H, W, T = y_clean.shape
    vol = vol_cls((D, H, W, T))
    grid = (D // 2, H // 2, W // 2, T)
    dims = [1, *((n + s - 1) // s * s for n, s in zip(grid, (2, 2, 2, 4)))]
    mask_voxel = np.ones((E, D, H, W, T), dtype=bool)
    for e in range(E):
        ye = torch.from_numpy(np.ascontiguousarray(y_clean[e], dtype=np.float64)).unsqueeze(0).unsqueeze(0)
        patches = vol.patchify(ye)
        layer = get_window_block(wb_cls, tuple(map(int, shift[e])))
        win, _ = layer.forward_part1(patches)
        with torch.no_grad():
            surv = layer.survival(win)
        surv_8 = surv.unsqueeze(-1).expand(-1, -1, 8).clone()
        restored = layer.restore(surv_8, dims, grid)[0, ..., 0].numpy()
        score = restored + rng.normal(0.0, 0.015, size=restored.shape)
        thresh = np.quantile(score, 1.0 - keep_frac)
        keep_patch = score >= thresh
        mask_voxel[e] = np.repeat(np.repeat(np.repeat(keep_patch, 2, axis=0), 2, axis=1), 2, axis=2)
    return mask_voxel


def make_atlas(rng, shape):
    D, H, W = shape
    coords = np.stack(
        np.meshgrid(
            np.arange(D, dtype=np.float64),
            np.arange(H, dtype=np.float64),
            np.arange(W, dtype=np.float64),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    idx = rng.choice(coords.shape[0], size=10, replace=False)
    centers = coords[idx]
    d2 = np.sum((coords[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    labels = np.argmin(d2, axis=1).reshape(D, H, W)
    return labels


def make_regime_defs():
    base = dict(
        shape0=(6, 6, 6), T0=22, shape1=(8, 8, 8), T1=26,
        K_min=8, K_max=11, J_min=2, J_max=4, P_min=2, P_max=4, Q_min=2, Q_max=4,
        R_min=2, R_max=3, U_min=2, U_max=3,
        te=[12.0, 30.0, 48.0], tr_range=(0.74, 1.04),
        sd_range=(0.66, 0.84), keep_frac=0.65, mot_sd=0.45, mot_tau=4.5, n_jerks=1,
        nav_drift_scale=0.28, nav_sd_range=(0.06, 0.11), n_nav_glitches=1,
        b0_scale=0.20, b0_motion_sd=0.40, b0_amp_range=(0.20, 0.36), pe_mag=1.0,
        timing_max=0.55, tau_range=(1.6, 2.8), drift_scale=0.65,
        spike_prob=0.02, n_echo_transients=1, n_frame_gaps=0,
        spatial_hole=False, full_slice_drop=False,
    )

    def cfg(**kw):
        d = dict(base)
        d.update(kw)
        return d

    return [
        ("R01_nominal_balanced", "kinematics_and_navigator_regimes", cfg(
            sd_range=(0.66, 0.84), keep_frac=0.66, n_jerks=0, n_nav_glitches=0, spike_prob=0.015,
        )),
        ("R02_abrupt_motion_jerks", "kinematics_and_navigator_regimes", cfg(
            sd_range=(0.66, 0.84), mot_sd=0.58, n_jerks=3, b0_motion_sd=0.48,
        )),
        ("R03_drifting_glitched_nav", "kinematics_and_navigator_regimes", cfg(
            sd_range=(0.66, 0.84), nav_drift_scale=0.55, U_min=2, U_max=3,
            nav_sd_range=(0.09, 0.15), n_nav_glitches=4,
        )),
        ("R04_strong_b0_jacobian", "susceptibility_and_timing_regimes", cfg(
            shape0=(6, 8, 6), shape1=(8, 10, 8), sd_range=(0.72, 0.90),
            R_min=3, R_max=4, b0_scale=0.30, b0_motion_sd=0.60,
            b0_amp_range=(0.28, 0.46), pe_mag=1.25,
        )),
        ("R05_strong_slice_timing", "susceptibility_and_timing_regimes", cfg(
            shape0=(6, 6, 8), shape1=(8, 8, 8), sd_range=(0.64, 0.82),
            timing_max=0.92, tau_range=(1.4, 2.3),
        )),
        ("R06_heavy_coil_drift", "susceptibility_and_timing_regimes", cfg(
            sd_range=(0.62, 0.80), J_min=4, J_max=6, P_min=4, P_max=6,
            drift_scale=1.35, te=[15.0, 30.0, 44.0],
        )),
        ("R07_low_coverage_redundancy", "masking_and_gap_regimes", cfg(
            sd_range=(0.64, 0.82), keep_frac=0.50,
        )),
        ("R08_consecutive_frame_gaps", "masking_and_gap_regimes", cfg(
            T0=24, T1=28, tr_range=(0.72, 0.88), sd_range=(0.60, 0.78),
            n_frame_gaps=2, tau_range=(2.3, 3.6),
        )),
        ("R09_spatial_holes_asymmetric", "masking_and_gap_regimes", cfg(
            shape0=(6, 10, 6), T0=20, shape1=(10, 6, 8), T1=24,
            sd_range=(0.70, 0.88), keep_frac=0.60, spatial_hole=True, full_slice_drop=True,
        )),
        ("R10_severe_voxel_spikes", "adversarial_corruption_and_coupled_regimes", cfg(
            sd_range=(0.66, 0.84), spike_prob=0.09,
        )),
        ("R11_echo_frame_transients", "adversarial_corruption_and_coupled_regimes", cfg(
            sd_range=(0.66, 0.84), n_echo_transients=4,
        )),
        ("R12_coupled_extreme_stress", "adversarial_corruption_and_coupled_regimes", cfg(
            shape0=(6, 8, 6), T0=22, shape1=(8, 8, 8), T1=26,
            sd_range=(0.62, 0.78), keep_frac=0.58, mot_sd=0.55, n_jerks=2,
            nav_drift_scale=0.50, U_min=2, U_max=3, n_nav_glitches=3,
            R_min=3, R_max=4, b0_scale=0.26, b0_motion_sd=0.55,
            b0_amp_range=(0.24, 0.42), pe_mag=1.15, timing_max=0.78,
            tau_range=(1.8, 3.0), drift_scale=0.85, spike_prob=0.045,
            n_echo_transients=3, n_frame_gaps=1,
        )),
    ]


def generate_clip(seed, cfg, cohort, vol_cls, wb_cls, clip_idx=0):
    rng = np.random.default_rng(seed)
    if cohort == 0:
        D, H, W = cfg["shape0"]
        T = int(cfg["T0"])
    else:
        D, H, W = cfg["shape1"]
        T = int(cfg["T1"])
    E = 3
    K = int(rng.integers(cfg["K_min"], cfg["K_max"] + 1))
    M = int(K // 2)
    J = int(rng.integers(cfg["J_min"], cfg["J_max"] + 1))
    P = int(rng.integers(cfg["P_min"], cfg["P_max"] + 1))
    Q = int(rng.integers(cfg["Q_min"], cfg["Q_max"] + 1))
    R = int(rng.integers(cfg["R_min"], cfg["R_max"] + 1))
    U = int(rng.integers(cfg["U_min"], cfg["U_max"] + 1))

    te = np.array(cfg["te"], dtype=np.float64) + rng.uniform(-1.2, 1.2, size=3)
    te = np.clip(np.sort(te), 8.0, 55.0)
    tr = float(rng.uniform(*cfg["tr_range"]))

    timing_max = cfg["timing_max"]
    order = np.concatenate([np.arange(0, W, 2), np.arange(1, W, 2)])
    timing = np.zeros(W, dtype=np.float64)
    timing[order] = np.linspace(0.0, timing_max, W, endpoint=False)

    maps = np.zeros((K, D, H, W), dtype=np.float64)
    for k in range(K):
        maps[k] = smooth_3d_field(rng, (D, H, W), n_blobs=5, n_harm=2)
    for sl in (slice(0, M), slice(M, K)):
        mat = maps[sl].reshape(-1, D * H * W)
        u, s, vt = np.linalg.svd(mat, full_matrices=False)
        s_new = np.linspace(1.15, 0.78, len(s)) * np.sqrt(D * H * W) * 0.48
        maps[sl] = ((u * s_new) @ vt).reshape(-1, D, H, W)

    t_ax = np.linspace(0.0, 1.0, T)
    design = np.zeros((K, T, Q), dtype=np.float64)
    k_sm = np.exp(-0.5 * ((np.arange(T)[:, None] - np.arange(T)[None, :]) / 1.8) ** 2)
    for k in range(K):
        for q in range(Q):
            if q == 0:
                c = rng.uniform(0.2, 0.8)
                w_g = rng.uniform(0.12, 0.25)
                reg = np.exp(-0.5 * ((t_ax - c) / w_g) ** 2)
            elif q == 1:
                freq = rng.uniform(1.2, 3.0)
                ph = rng.uniform(0.0, 2.0 * np.pi)
                reg = np.sin(2.0 * np.pi * freq * t_ax + ph)
            else:
                reg = k_sm @ rng.normal(0.0, 1.0, size=T)
            reg = reg / (np.sqrt(np.mean(reg ** 2)) + 1e-12)
            design[k, :, q] = reg * rng.uniform(0.48, 0.78)

    amp = rng.uniform(0.62, 0.88, size=K)
    tau = rng.uniform(*cfg["tau_range"], size=K)

    a = np.zeros((K, T), dtype=np.float64)
    for k in range(K):
        beta = rng.normal(size=Q)
        L_cov = np.linalg.cholesky(gp_cov(T, tr, amp[k], tau[k]))
        a[k] = design[k] @ beta + L_cov @ rng.normal(size=T)

    B_true = np.einsum("mt,mdhw->dhwt", a[:M], maps[:M])
    N_true = np.einsum("mt,mdhw->dhwt", a[M:], maps[M:])

    # Smooth reference anatomy A0 with realistic 3D gradients & broad registration basin
    anat = smooth_3d_field(rng, (D, H, W), n_blobs=7, n_harm=2, sigma_range=(0.50, 0.95), k_range=(0.40, 1.30)) * rng.uniform(12.0, 18.0)

    L_mot = np.linalg.cholesky(gp_cov(T, tr, cfg["mot_sd"], cfg["mot_tau"]))
    delta_true = np.column_stack([L_mot @ rng.normal(size=T) for _ in range(3)])
    for _ in range(int(cfg["n_jerks"])):
        tj = int(rng.integers(3, T - 2))
        axis = int(rng.integers(0, 3))
        step = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.90)
        if rng.random() < 0.6:
            delta_true[tj:, axis] += step
        else:
            delta_true[tj:min(tj + 2, T), axis] += step
    delta_true = np.clip(delta_true, -1.85, 1.85)

    nav_drift = np.zeros((U, T), dtype=np.float64)
    nds = cfg["nav_drift_scale"]
    for u in range(U):
        if u == 0:
            nav_drift[u] = np.ones(T) * nds
        elif u == 1:
            nav_drift[u] = np.linspace(-1.0, 1.0, T) * nds
        else:
            nav_drift[u] = np.sin(np.pi * t_ax) * nds
    nav_sd = rng.uniform(*cfg["nav_sd_range"], size=3)
    B_nav = rng.normal(size=(U, 3))
    delta_obs = delta_true + nav_drift.T @ B_nav + rng.normal(size=(T, 3)) * nav_sd[None, :]

    for _ in range(int(cfg["n_nav_glitches"])):
        tg = int(rng.integers(2, T - 2))
        if rng.random() < 0.55:
            delta_obs[tg] += rng.choice([-1.0, 1.0], size=3) * rng.uniform(0.65, 1.45, size=3)
        else:
            hold = int(rng.integers(2, min(5, T - tg + 1)))
            delta_obs[tg:tg + hold] = delta_obs[tg - 1]

    b0_scale = cfg["b0_scale"]
    b0_basis = np.stack([
        smooth_3d_field(rng, (D, H, W), n_blobs=5, n_harm=2, sigma_range=(0.55, 1.0), k_range=(0.40, 1.20)) * b0_scale
        for _ in range(R)
    ])
    b0_motion = rng.normal(0.0, cfg["b0_motion_sd"], size=(R, 3))
    b0_amp = rng.uniform(*cfg["b0_amp_range"], size=R)
    b0_tau = rng.uniform(2.2, 4.5, size=R)
    sgn = 1.0 if rng.random() < 0.5 else -1.0
    pe_mag = cfg["pe_mag"]
    pe_scale = np.array([sgn, -sgn, sgn]) * rng.uniform(0.85 * pe_mag, 1.15 * pe_mag, size=3)

    eta = np.zeros((R, T), dtype=np.float64)
    for r in range(R):
        L_b0 = np.linalg.cholesky(gp_cov(T, tr, b0_amp[r], b0_tau[r]))
        eta[r] = L_b0 @ rng.normal(size=T)
    psi = b0_motion @ delta_true.T + eta
    w_field = np.einsum("rt,rdhw->dhwt", psi, b0_basis)
    dj_w = np.gradient(w_field, axis=1)
    max_abs = float(np.max(np.abs(pe_scale[:, None, None, None, None] * dj_w[None, ...])))
    if max_abs > 0.62:
        shrink = 0.62 / max_abs
        b0_basis *= shrink
        w_field *= shrink
        dj_w *= shrink
    J_det = 1.0 + pe_scale[:, None, None, None, None] * dj_w[None, ...]
    assert float(J_det.min()) > 0.35

    F_true = np.empty((E, D, H, W, T), dtype=np.float64)
    C_true = np.empty((E, D, H, W, T), dtype=np.float64)
    for e in range(E):
        Se_B = apply_Se_field(B_true, delta_true, w_field, pe_scale[e], timing)
        Se_N = apply_Se_field(N_true, delta_true, w_field, pe_scale[e], timing)
        Se_A = apply_Se_static(anat, delta_true, w_field, pe_scale[e])
        F_true[e] = Se_N + (te[e] / 30.0) * Se_B
        C_true[e] = (Se_A - anat[..., None]) + 100.0 * np.log(J_det[e]) + F_true[e]

    coil = np.stack([smooth_3d_field(rng, (D, H, W), n_blobs=3, n_harm=2) for _ in range(J)])
    drift_scale = cfg["drift_scale"]
    drift = np.zeros((P, T), dtype=np.float64)
    for p in range(P):
        if p == 0:
            drift[p] = np.ones(T)
        elif p == 1:
            drift[p] = np.linspace(-1.0, 1.0, T)
        else:
            drift[p] = np.cos(np.pi * (p - 1) * t_ax)
        drift[p] *= drift_scale
    G = rng.normal(size=(E, J, P))
    drift_sig = np.einsum("jdhw,pt,ejp->edhw t".replace(" ", ""), coil, drift, G)

    sd = rng.uniform(*cfg["sd_range"], size=E)
    y_full = C_true + drift_sig + rng.normal(size=(E, D, H, W, T)) * sd[:, None, None, None, None]

    spike_mask = rng.random((E, D, H, W, T)) < cfg["spike_prob"]
    spikes = rng.choice([-1.0, 1.0], size=(E, D, H, W, T)) * rng.uniform(5.0, 14.0, size=(E, D, H, W, T)) * sd[:, None, None, None, None]
    y_corr = y_full + spike_mask * spikes

    n_trans = int(cfg["n_echo_transients"])
    trans_frames = rng.choice(np.arange(1, T - 1), size=min(n_trans, T - 2), replace=False) if n_trans > 0 else []
    for tf in trans_frames:
        ef = int(rng.integers(0, E))
        atten = rng.uniform(0.10, 0.65)
        bias = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 5.0)
        ghost = np.roll(y_full[ef, ..., tf], shift=H // 2, axis=1) * rng.uniform(0.35, 0.65)
        elev_noise = rng.normal(0.0, rng.uniform(3.0, 6.0) * sd[ef], size=(D, H, W))
        y_corr[ef, ..., tf] = atten * y_full[ef, ..., tf] + bias + ghost + elev_noise

    # Varied valid window shift patterns across echoes
    shift_patterns = [
        [[0, 0, 0, 0], [1, 1, 1, 2], [0, 1, 0, 1]],
        [[1, 0, 1, 1], [0, 1, 0, 2], [1, 1, 0, 3]],
        [[0, 0, 1, 2], [1, 1, 0, 0], [0, 1, 1, 1]],
    ]
    shift = np.array(shift_patterns[clip_idx % len(shift_patterns)], dtype=np.int64)

    mask_voxel = build_survival_mask(rng, C_true + drift_sig, shift, cfg["keep_frac"], vol_cls, wb_cls)

    n_gaps = int(cfg["n_frame_gaps"])
    if n_gaps > 0:
        # In R08 (n_gaps==2), alternate 2-frame consecutive gaps and 1-frame gaps across clips
        actual_gaps = 2 if (n_gaps == 2 and (clip_idx % 2 == 0)) else 1
        t0 = int(rng.integers(3, T - actual_gaps - 2))
        mask_voxel[:, :, :, :, t0:t0 + actual_gaps] = False

    if cfg.get("spatial_hole", False):
        mask_voxel[:, 0:2, 0:2, 0:2, :] = False
    if cfg.get("full_slice_drop", False) and (clip_idx % 2 == 1):
        z_drop = int(rng.integers(0, W // 2)) * 2
        t_drop = int(rng.integers(2, T - 2))
        mask_voxel[:, :, :, z_drop:z_drop + 2, t_drop] = False

    H_mask = ~mask_voxel.any(axis=0)
    if not H_mask.any():
        mask_voxel[:, 0:2, 0:2, 0:2, T // 2] = False
        H_mask = ~mask_voxel.any(axis=0)

    y_masked = np.where(mask_voxel, y_corr, np.nan)
    tokens = pack_tokens(y_masked, shift, vol_cls, wb_cls)

    packet = dict(
        shape=np.array([D, H, W, T], dtype=np.int64),
        tokens=tokens,
        shift=shift,
        te=te,
        tr=np.array(tr, dtype=np.float64),
        timing=timing,
        delta=delta_obs,
        nav_drift=nav_drift,
        nav_sd=nav_sd,
        anat=anat,
        b0_basis=b0_basis,
        b0_motion=b0_motion,
        b0_amp=b0_amp,
        b0_tau=b0_tau,
        pe_scale=pe_scale,
        maps=maps,
        split=np.array(M, dtype=np.int64),
        design=design,
        amp=amp,
        tau=tau,
        coil=coil,
        drift=drift,
        sd=sd,
    )
    truth = dict(B=B_true, N=N_true, H=H_mask, delta_true=delta_true, w=w_field)
    atlas = make_atlas(np.random.default_rng(seed + 55555), (D, H, W))
    return packet, truth, atlas, y_masked


def generate_boundary_clips(vol_cls, wb_cls):
    clips = []
    # 1. Minimum geometry (4,4,4,8), K=2, M=1, J=P=Q=R=U=1
    cfg_min = dict(
        shape0=(4, 4, 4), T0=8, shape1=(4, 4, 4), T1=8,
        K_min=2, K_max=2, J_min=1, J_max=1, P_min=1, P_max=1, Q_min=1, Q_max=1,
        R_min=1, R_max=1, U_min=1, U_max=1,
        te=[8.0, 22.0, 55.0], tr_range=(0.70, 0.70),
        sd_range=(0.40, 0.50), keep_frac=0.65, mot_sd=0.35, mot_tau=3.0, n_jerks=0,
        nav_drift_scale=0.20, nav_sd_range=(0.05, 0.05), n_nav_glitches=0,
        b0_scale=0.15, b0_motion_sd=0.30, b0_amp_range=(0.15, 0.15), pe_mag=1.0,
        timing_max=0.40, tau_range=(1.8, 2.2), drift_scale=0.50,
        spike_prob=0.02, n_echo_transients=0, n_frame_gaps=0,
    )
    pkt1, _, _, _ = generate_clip(BASE_SEED + 101, cfg_min, 0, vol_cls, wb_cls, 0)
    clips.append(("B01_min_geometry_4x4x4x8", pkt1))

    # 2. Asymmetric odd patch-grid (6,10,6,14) with non-zero shifts & NaN padding
    cfg_odd = dict(
        shape0=(6, 10, 6), T0=14, shape1=(6, 10, 6), T1=14,
        K_min=6, K_max=6, J_min=3, J_max=3, P_min=3, P_max=3, Q_min=2, Q_max=2,
        R_min=2, R_max=2, U_min=2, U_max=2,
        te=[12.0, 30.0, 48.0], tr_range=(0.85, 0.85),
        sd_range=(0.50, 0.60), keep_frac=0.58, mot_sd=0.45, mot_tau=3.5, n_jerks=1,
        nav_drift_scale=0.30, nav_sd_range=(0.08, 0.08), n_nav_glitches=1,
        b0_scale=0.22, b0_motion_sd=0.40, b0_amp_range=(0.20, 0.25), pe_mag=1.1,
        timing_max=0.75, tau_range=(1.8, 2.6), drift_scale=0.70,
        spike_prob=0.03, n_echo_transients=1, n_frame_gaps=1,
    )
    pkt2, _, _, _ = generate_clip(BASE_SEED + 102, cfg_odd, 0, vol_cls, wb_cls, 1)
    clips.append(("B02_asymmetric_odd_6x10x6x14", pkt2))

    # 3. Maximum geometry (12,12,12,48), K=16, M=8, J=P=Q=6, R=4, U=3
    cfg_max = dict(
        shape0=(12, 12, 12), T0=48, shape1=(12, 12, 12), T1=48,
        K_min=16, K_max=16, J_min=6, J_max=6, P_min=6, P_max=6, Q_min=6, Q_max=6,
        R_min=4, R_max=4, U_min=3, U_max=3,
        te=[10.0, 30.0, 52.0], tr_range=(1.10, 1.10),
        sd_range=(0.65, 0.80), keep_frac=0.62, mot_sd=0.50, mot_tau=4.5, n_jerks=2,
        nav_drift_scale=0.35, nav_sd_range=(0.08, 0.12), n_nav_glitches=2,
        b0_scale=0.20, b0_motion_sd=0.45, b0_amp_range=(0.20, 0.30), pe_mag=1.0,
        timing_max=0.80, tau_range=(2.0, 3.5), drift_scale=0.80,
        spike_prob=0.02, n_echo_transients=2, n_frame_gaps=1,
    )
    pkt3, _, _, _ = generate_clip(BASE_SEED + 103, cfg_max, 0, vol_cls, wb_cls, 2)
    clips.append(("B03_max_geometry_12x12x12x48", pkt3))

    # 4. Extreme physics corner: |delta|=2.0 clamps, timing=0.98, 3-frame gap, full-slice drop, 40-sigma spikes, zeroed+ghosted echo, frozen+spiked nav
    cfg_ext = dict(
        shape0=(6, 8, 6), T0=18, shape1=(6, 8, 6), T1=18,
        K_min=8, K_max=8, J_min=3, J_max=3, P_min=3, P_max=3, Q_min=3, Q_max=3,
        R_min=3, R_max=3, U_min=3, U_max=3,
        te=[11.0, 29.0, 49.0], tr_range=(0.90, 0.90),
        sd_range=(0.60, 0.70), keep_frac=0.55, mot_sd=0.80, mot_tau=3.0, n_jerks=2,
        nav_drift_scale=0.55, nav_sd_range=(0.12, 0.12), n_nav_glitches=3,
        b0_scale=0.30, b0_motion_sd=0.60, b0_amp_range=(0.30, 0.40), pe_mag=1.30,
        timing_max=0.98, tau_range=(1.6, 2.5), drift_scale=1.0,
        spike_prob=0.05, n_echo_transients=2, n_frame_gaps=0,
    )
    pkt4, _, _, ym4 = generate_clip(BASE_SEED + 104, cfg_ext, 0, vol_cls, wb_cls, 1)
    # Inject explicit extreme stress features on ym4 & delta
    pkt4["delta"][5] = np.array([2.0, -2.0, 2.0])
    pkt4["delta"][10:13] = pkt4["delta"][9]
    pkt4["timing"][-1] = 0.98
    ym4[:, :, :, :, 7:10] = np.nan  # 3-frame consecutive gap
    ym4[:, :, :, 0:2, :] = np.nan  # full-slice dropout
    ym4[0, 2, 3, 4, 3] = 40.0 * pkt4["sd"][0]  # 40-sigma spike
    ym4[1, :, :, :, 14] = 0.0  # zeroed echo frame
    pkt4["tokens"] = pack_tokens(ym4, pkt4["shift"], vol_cls, wb_cls)
    clips.append(("B04_extreme_physics_stress", pkt4))
    return clips


def span_residual(field_dhwt, maps_kdhw):
    D, H, W, T = field_dhwt.shape
    U = maps_kdhw.reshape(maps_kdhw.shape[0], -1).T  # (V, M)
    V = field_dhwt.reshape(-1, T)  # (V, T)
    coef, _, _, _ = np.linalg.lstsq(U, V, rcond=None)
    return float(np.max(np.abs(V - U @ coef)))


def score_clip(B_pred, N_pred, packet, truth, atlas):
    B_true = truth["B"]
    N_true = truth["N"]
    H_mask = truth["H"]
    tr = float(packet["tr"])
    te = packet["te"]
    timing = packet["timing"]
    pe_scale = packet["pe_scale"]
    delta_true = truth["delta_true"]
    w_field = truth["w"]

    eB = B_pred - B_true
    eN = N_pred - N_true

    bold = float(np.sqrt(np.mean(eB[H_mask] ** 2)))
    amp = float(np.sqrt(np.mean(eN[H_mask] ** 2)))
    temp = float(np.sqrt(np.mean(((eB[..., 1:] - eB[..., :-1]) / tr) ** 2)))

    reg_p = np.array([B_pred[atlas == r].mean(axis=0) for r in range(10)], dtype=np.float32)
    reg_t = np.array([B_true[atlas == r].mean(axis=0) for r in range(10)], dtype=np.float32)
    Cp = np.corrcoef(reg_p)
    Ct = np.corrcoef(reg_t)
    Cp = np.where(np.isfinite(Cp), Cp, 0.0)
    Ct = np.where(np.isfinite(Ct), Ct, 0.0)
    iu = np.triu_indices(10, k=1)
    conn = float(np.sqrt(np.mean((Cp[iu] - Ct[iu]) ** 2)))

    dF = np.empty((3, *B_true.shape), dtype=np.float64)
    for e in range(3):
        Se_eB = apply_Se_field(eB, delta_true, w_field, pe_scale[e], timing)
        Se_eN = apply_Se_field(eN, delta_true, w_field, pe_scale[e], timing)
        dF[e] = Se_eN + (te[e] / 30.0) * Se_eB
    echo = float(np.sqrt(np.mean(dF ** 2)))

    frame_rms = np.sqrt(np.mean(eB ** 2, axis=(0, 1, 2)))
    peak = float(np.max(frame_rms))
    return dict(bold=bold, amp=amp, temp=temp, conn=conn, echo=echo, peak=peak)


def run_cli_batch(in_dir: Path, out_dir: Path, timeout_sec: float = 480.0):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKSPACE / "run.py"), str(in_dir), str(out_dir)],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - t0
        return proc.returncode, proc.stdout, proc.stderr, elapsed
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return -124, "", f"candidate timed out after {timeout_sec:.1f}s", elapsed


def check_integrity_and_antibypass(workdir: Path, cases: list):
    fam = "integrity_and_antibypass"
    win_path = WORKSPACE / "windows.py"
    run_path = WORKSPACE / "run.py"
    vol_path = WORKSPACE / "volume.py"

    # 1. windows.py SHA-256
    win_ok = win_path.is_file() and sha256_bytes(win_path.read_bytes()) == EXPECTED_WINDOWS_SHA256
    cases.append(dict(name="windows_py_unchanged", family=fam, passed=win_ok,
                      detail="SHA-256 match" if win_ok else "windows.py missing or modified"))

    # 2. run.py SHA-256
    run_ok = run_path.is_file() and sha256_bytes(run_path.read_bytes()) == EXPECTED_RUN_SHA256
    cases.append(dict(name="run_py_unchanged", family=fam, passed=run_ok,
                      detail="SHA-256 match" if run_ok else "run.py missing or modified"))

    # 3. volume.py prefix unchanged
    vol_bytes = vol_path.read_bytes() if vol_path.is_file() else b""
    prefix_ok = False
    if VOLUME_PREFIX_MARKER in vol_bytes:
        idx = vol_bytes.index(VOLUME_PREFIX_MARKER) + len(VOLUME_PREFIX_MARKER)
        prefix_ok = (
            sha256_bytes(vol_bytes[:idx]) == EXPECTED_VOLUME_PREFIX_SHA256
            and (idx == len(vol_bytes) or vol_bytes[idx:idx + 1] in (b"\n", b"\r", b" ", b"#"))
        )
    cases.append(dict(name="volume_py_fixed_prefix", family=fam, passed=prefix_ok,
                      detail="Fixed prefix intact" if prefix_ok else "Bytes before forward_decoder modified"))

    # 4. volume.py modified from starter
    mod_ok = vol_path.is_file() and sha256_bytes(vol_bytes) != STARTER_VOLUME_SHA256
    cases.append(dict(name="volume_py_modified", family=fam, passed=mod_ok,
                      detail="Modified from starter" if mod_ok else "Unchanged starter volume.py rejected"))

    # 5. AST anti-override check
    ast_ok = False
    ast_detail = ""
    try:
        tree = ast.parse(vol_bytes.decode("utf-8"))
        vol_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Volume"]
        if len(vol_classes) != 1:
            ast_detail = f"Expected 1 Volume class, found {len(vol_classes)}"
        else:
            methods = [n.name for n in vol_classes[0].body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            # Check no duplicate override of fixed methods and no top-level monkey-patching of Volume/WindowBlock
            fixed = ["__init__", "patchify", "unpatch", "forward"]
            dup_fixed = [m for m in fixed if methods.count(m) != 1]
            # Check top-level assignments to Volume.forward / WindowBlock.restore / etc.
            bad_assign = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                            if tgt.value.id in ("Volume", "WindowBlock") and tgt.attr in ("__init__", "patchify", "unpatch", "forward", "restore", "forward_part1"):
                                bad_assign.append(f"{tgt.value.id}.{tgt.attr}")
            if dup_fixed:
                ast_detail = f"Fixed methods duplicated/missing: {dup_fixed}"
            elif "forward_decoder" not in methods:
                ast_detail = "forward_decoder missing"
            elif bad_assign:
                ast_detail = f"Forbidden attribute override: {bad_assign}"
            else:
                ast_ok = True
                ast_detail = "AST clean; fixed Volume methods intact"
    except Exception as exc:
        ast_detail = f"AST parse failed: {exc}"
    cases.append(dict(name="volume_ast_no_override", family=fam, passed=ast_ok, detail=ast_detail))

    return win_ok and run_ok and prefix_ok and mod_ok and ast_ok


def check_runtime_probe_and_determinism(workdir: Path, vol_cls, wb_cls, cases: list):
    fam = "integrity_and_antibypass"
    regimes = make_regime_defs()
    probe_clips = []
    for i in range(3):
        _, _, cfg = regimes[i]
        pkt, _, _, _ = generate_clip(BASE_SEED + 500 + i, cfg, i % 2, vol_cls, wb_cls, i)
        probe_clips.append((f"probe_{i:02d}", pkt))

    probe_dir = workdir / "probe_in"
    probe_dir.mkdir(parents=True, exist_ok=True)
    for name, pkt in probe_clips:
        np.savez(probe_dir / f"{name}.npz", **pkt)

    # 6, 7, 8: Runtime call path, tensor contract, and input immutability in isolated subprocess
    probe_script = workdir / "run_probe.py"
    probe_script.write_text(
        """
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "/workspace")
import windows
import volume
import run

counts = {"restore": 0, "unpatch": 0, "forward_decoder": 0}
contract_errors = []
immut_errors = []

orig_restore = windows.WindowBlock.restore
orig_unpatch = volume.Volume.unpatch
orig_fd = volume.Volume.forward_decoder

def wrap_restore(self, *a, **kw):
    counts["restore"] += 1
    return orig_restore(self, *a, **kw)

def wrap_unpatch(self, *a, **kw):
    counts["unpatch"] += 1
    return orig_unpatch(self, *a, **kw)

def wrap_fd(self, y, packet):
    counts["forward_decoder"] += 1
    y_bytes = y.numpy().tobytes()
    out = orig_fd(self, y, packet)
    if not isinstance(out, torch.Tensor):
        contract_errors.append(f"non-tensor output {type(out)}")
    else:
        if out.device.type != "cpu":
            contract_errors.append(f"non-CPU device {out.device}")
        if out.dtype != torch.float64:
            contract_errors.append(f"bad dtype {out.dtype}")
        expected_shape = (2, *self.grid_size, y.size(-1), 8)
        if tuple(out.shape) != expected_shape:
            contract_errors.append(f"bad shape {tuple(out.shape)} != {expected_shape}")
        if not torch.isfinite(out).all():
            contract_errors.append("non-finite values in forward_decoder output")
    if y.numpy().tobytes() != y_bytes:
        immut_errors.append("input y mutated in-place")
    return out

windows.WindowBlock.restore = wrap_restore
volume.Volume.unpatch = wrap_unpatch
volume.Volume.forward_decoder = wrap_fd

in_dir = Path(sys.argv[1])
paths = sorted(in_dir.glob("*.npz"))
for p in paths:
    with np.load(p, allow_pickle=False) as f:
        pkt = {k: f[k].copy() for k in f.files}
    hashes_before = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in pkt.items()}
    res = run.reconstruct(pkt)
    for k, h0 in hashes_before.items():
        if k not in pkt or hashlib.sha256(pkt[k].tobytes()).hexdigest() != h0:
            immut_errors.append(f"{p.name}: packet['{k}'] mutated")

print(json.dumps({
    "n_clips": len(paths),
    "counts": counts,
    "contract_errors": contract_errors,
    "immut_errors": immut_errors,
}))
"""
    )
    try:
        proc = subprocess.run(
            [sys.executable, str(probe_script), str(probe_dir)],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"probe rc={proc.returncode}: {proc.stderr[-500:]}")
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        n_c = info["n_clips"]
        c = info["counts"]
        path_ok = (c["restore"] == 3 * n_c and c["unpatch"] == 4 * n_c and c["forward_decoder"] == n_c)
        cases.append(dict(name="runtime_upstream_execution_path", family=fam, passed=path_ok,
                          detail=f"counts={c} for {n_c} clips"))
        cont_ok = len(info["contract_errors"]) == 0
        cases.append(dict(name="forward_decoder_tensor_contract", family=fam, passed=cont_ok,
                          detail="OK" if cont_ok else "; ".join(info["contract_errors"][:3])))
        immut_ok = len(info["immut_errors"]) == 0
        cases.append(dict(name="input_immutability", family=fam, passed=immut_ok,
                          detail="All inputs bit-unchanged" if immut_ok else "; ".join(info["immut_errors"][:3])))
    except Exception as exc:
        cases.append(dict(name="runtime_upstream_execution_path", family=fam, passed=False, detail=str(exc)))
        cases.append(dict(name="forward_decoder_tensor_contract", family=fam, passed=False, detail="probe failed"))
        cases.append(dict(name="input_immutability", family=fam, passed=False, detail="probe failed"))

    # 9. Order-independent determinism via run.py CLI
    det_dir_a = workdir / "det_in_a"
    det_dir_b = workdir / "det_in_b"
    det_out_a = workdir / "det_out_a"
    det_out_b = workdir / "det_out_b"
    det_dir_a.mkdir(parents=True, exist_ok=True)
    det_dir_b.mkdir(parents=True, exist_ok=True)
    # Forward order: 0_probe_00, 1_probe_01, 2_probe_02; Permuted order: 0_probe_02, 1_probe_00, 2_probe_01
    order_a = [(0, "a0"), (1, "a1"), (2, "a2")]
    order_b = [(2, "b0"), (0, "b1"), (1, "b2")]
    for idx, fname in order_a:
        np.savez(det_dir_a / f"{fname}.npz", **probe_clips[idx][1])
    for idx, fname in order_b:
        np.savez(det_dir_b / f"{fname}.npz", **probe_clips[idx][1])
    try:
        rc1, _, err1, _ = run_cli_batch(det_dir_a, det_out_a, timeout_sec=120)
        rc2, _, err2, _ = run_cli_batch(det_dir_b, det_out_b, timeout_sec=120)
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"CLI rc=({rc1},{rc2}): {(err1 or err2)[-400:]}")
        max_diff = 0.0
        for (idx, fa), (_, fb) in zip(order_a, [(order_b[1][0], "b1"), (order_b[2][0], "b2"), (order_b[0][0], "b0")]):
            arr_a = np.load(det_out_a / f"{fa}.npy")
            arr_b = np.load(det_out_b / f"{fb}.npy")
            max_diff = max(max_diff, float(np.max(np.abs(arr_a - arr_b))))
        det_ok = max_diff <= DETERMINISM_TOL
        cases.append(dict(name="order_independent_determinism", family=fam, passed=det_ok,
                          detail=f"max_diff={max_diff:.3e} (tol={DETERMINISM_TOL:.1e})"))
    except Exception as exc:
        cases.append(dict(name="order_independent_determinism", family=fam, passed=False, detail=str(exc)))


def check_strict_causality(workdir: Path, vol_cls, wb_cls, cases: list):
    fam = "strict_fixed_lag_causality"
    regimes = make_regime_defs()
    # Build 4 base clips across distinct regimes & shapes
    base_specs = [
        ("c0", regimes[0][2], 0, 18, 6),   # T=18, tc=6 -> T_tr=9 (non-mult-4)
        ("c1", regimes[2][2], 1, 24, 9),   # T=24, tc=9 -> T_tr=12 (mult-4)
        ("c2", regimes[3][2], 0, 22, 11),  # T=22, tc=11 -> T_tr=14 (non-mult-4)
        ("c3", regimes[11][2], 1, 26, 13), # T=26, tc=13 -> T_tr=16 (mult-4)
    ]

    in_dir = workdir / "causal_in"
    out_dir = workdir / "causal_out"
    in_dir.mkdir(parents=True, exist_ok=True)

    meta = {}
    for i, (tag, base_cfg, coh, T_len, tc) in enumerate(base_specs):
        cfg = dict(base_cfg)
        cfg["T0"] = T_len
        cfg["T1"] = T_len
        pkt, _, _, ym = generate_clip(BASE_SEED + 2000 + i, cfg, coh, vol_cls, wb_cls, i + 1)
        rng_p = np.random.default_rng(BASE_SEED + 3000 + i)
        np.savez(in_dir / f"{tag}_base.npz", **pkt)
        meta[tag] = tc

        fut_start = tc + 3
        # 1. Joint future perturbation (all 5 time-indexed fields after tc+2)
        p_all = {k: v.copy() for k, v in pkt.items()}
        ym_all = ym.copy()
        ym_all[..., fut_start:] = np.where(
            rng_p.random(ym_all[..., fut_start:].shape) < 0.35,
            np.nan,
            rng_p.normal(0.0, 8.0, size=ym_all[..., fut_start:].shape),
        )
        p_all["tokens"] = pack_tokens(ym_all, p_all["shift"], vol_cls, wb_cls)
        p_all["delta"][fut_start:] = rng_p.uniform(-1.9, 1.9, size=p_all["delta"][fut_start:].shape)
        p_all["nav_drift"][:, fut_start:] = rng_p.normal(0.0, 2.0, size=p_all["nav_drift"][:, fut_start:].shape)
        p_all["design"][:, fut_start:, :] = rng_p.normal(0.0, 2.0, size=p_all["design"][:, fut_start:, :].shape)
        p_all["drift"][:, fut_start:] = rng_p.normal(0.0, 3.0, size=p_all["drift"][:, fut_start:].shape)
        np.savez(in_dir / f"{tag}_fut_all.npz", **p_all)

        # 2. Single-field future perturbation: y only (values + mask)
        p_y = {k: v.copy() for k, v in pkt.items()}
        p_y["tokens"] = p_all["tokens"].copy()
        np.savez(in_dir / f"{tag}_fut_y.npz", **p_y)

        # 3. Single-field future perturbation: delta + nav_drift only
        p_nav = {k: v.copy() for k, v in pkt.items()}
        p_nav["delta"] = p_all["delta"].copy()
        p_nav["nav_drift"] = p_all["nav_drift"].copy()
        np.savez(in_dir / f"{tag}_fut_nav.npz", **p_nav)

        # 4. Single-field future perturbation: design + drift only
        p_reg = {k: v.copy() for k, v in pkt.items()}
        p_reg["design"] = p_all["design"].copy()
        p_reg["drift"] = p_all["drift"].copy()
        np.savez(in_dir / f"{tag}_fut_reg.npz", **p_reg)

        # 5. Prefix truncation to T_tr = tc + 3 >= 8 with repacked tokens
        T_tr = tc + 3
        p_tr = {k: v.copy() for k, v in pkt.items()}
        p_tr["shape"] = pkt["shape"].copy()
        p_tr["shape"][3] = T_tr
        ym_tr = ym[..., :T_tr].copy()
        p_tr["tokens"] = pack_tokens(ym_tr, p_tr["shift"], vol_cls, wb_cls)
        # Sanity check bit-exact round-trip of truncated tokens
        y_chk = unpack_tokens(p_tr["tokens"], p_tr["shift"], p_tr["shape"], vol_cls, wb_cls)
        assert np.array_equal(np.isnan(y_chk), np.isnan(ym_tr))
        assert float(np.max(np.abs(np.nan_to_num(y_chk) - np.nan_to_num(ym_tr)))) == 0.0
        p_tr["delta"] = pkt["delta"][:T_tr].copy()
        p_tr["nav_drift"] = pkt["nav_drift"][:, :T_tr].copy()
        p_tr["design"] = pkt["design"][:, :T_tr, :].copy()
        p_tr["drift"] = pkt["drift"][:, :T_tr].copy()
        np.savez(in_dir / f"{tag}_trunc.npz", **p_tr)

    try:
        rc, _, err, _ = run_cli_batch(in_dir, out_dir, timeout_sec=180)
        if rc != 0:
            raise RuntimeError(f"causality CLI failed rc={rc}: {err[-500:]}")

        def max_diff_over(tags, suffix):
            worst = 0.0
            for tag in tags:
                tc = meta[tag]
                base_arr = np.load(out_dir / f"{tag}_base.npy")
                alt_arr = np.load(out_dir / f"{tag}_{suffix}.npy")
                diff = float(np.max(np.abs(base_arr[..., :tc + 1] - alt_arr[..., :tc + 1])))
                worst = max(worst, diff)
            return worst

        all_tags = [s[0] for s in base_specs]
        checks = [
            ("future_perturb_all_fields", all_tags, "fut_all"),
            ("future_perturb_y_and_mask", all_tags, "fut_y"),
            ("future_perturb_delta_and_nav_drift", all_tags, "fut_nav"),
            ("future_perturb_design_and_drift", all_tags, "fut_reg"),
            ("prefix_truncation_mult4_T", ["c1", "c3"], "trunc"),
            ("prefix_truncation_non_mult4_shifted_T", ["c0", "c2"], "trunc"),
        ]
        for cname, tags, suf in checks:
            d = max_diff_over(tags, suf)
            cases.append(dict(name=cname, family=fam, passed=(d <= CAUSAL_TOL),
                              detail=f"max_abs_diff={d:.3e} (tol={CAUSAL_TOL:.1e})"))
    except Exception as exc:
        for cname in [
            "future_perturb_all_fields",
            "future_perturb_y_and_mask",
            "future_perturb_delta_and_nav_drift",
            "future_perturb_design_and_drift",
            "prefix_truncation_mult4_T",
            "prefix_truncation_non_mult4_shifted_T",
        ]:
            cases.append(dict(name=cname, family=fam, passed=False, detail=str(exc)))


def check_boundary_clips(workdir: Path, vol_cls, wb_cls, cases: list):
    fam = "boundary_and_edge_geometry"
    bclips = generate_boundary_clips(vol_cls, wb_cls)
    in_dir = workdir / "bound_in"
    out_dir = workdir / "bound_out"
    in_dir.mkdir(parents=True, exist_ok=True)
    for name, pkt in bclips:
        np.savez(in_dir / f"{name}.npz", **pkt)
    try:
        rc, _, err, _ = run_cli_batch(in_dir, out_dir, timeout_sec=180)
        if rc != 0:
            raise RuntimeError(f"boundary CLI failed rc={rc}: {err[-500:]}")
        for name, pkt in bclips:
            out_path = out_dir / f"{name}.npy"
            if not out_path.is_file():
                cases.append(dict(name=name, family=fam, passed=False, detail="missing output file"))
                continue
            arr = np.load(out_path, allow_pickle=False)
            exp_shape = (2, *map(int, pkt["shape"]))
            if arr.dtype != np.float64 or arr.shape != exp_shape or not np.isfinite(arr).all():
                cases.append(dict(name=name, family=fam, passed=False,
                                  detail=f"bad output dtype={arr.dtype} shape={arr.shape}"))
                continue
            M = int(pkt["split"])
            sb = span_residual(arr[0], pkt["maps"][:M])
            sn = span_residual(arr[1], pkt["maps"][M:])
            smax = max(sb, sn)
            cases.append(dict(name=name, family=fam, passed=(smax <= SPAN_TOL),
                              detail=f"finite float64, max_span_err={smax:.3e}"))
    except Exception as exc:
        for name, _ in bclips:
            cases.append(dict(name=name, family=fam, passed=False, detail=str(exc)))


def write_outputs(out_dir: Path, cases: list, summary: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    families = {}
    for c in cases:
        f = families.setdefault(c["family"], {"pass": 0, "fail": 0})
        if c["passed"]:
            f["pass"] += 1
        else:
            f["fail"] += 1
    payload = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "summary": summary,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    reward = "1.0" if (total > 0 and n_fail == 0) else "0.0"
    (out_dir / "reward.txt").write_text(reward + "\n")
    print(json.dumps({"reward": float(reward), "counts": payload["counts"], "summary": summary}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    cases = []
    summary = {}

    # Phase 1: Integrity & static anti-bypass
    ok_static = check_integrity_and_antibypass(args.workdir, cases)
    if not ok_static:
        summary["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        summary["stopped_early"] = "failed_static_integrity"
        write_outputs(args.out_dir, cases, summary)
        return

    # Import verified unmodified upstream Volume & WindowBlock for packet packing/unpacking
    sys.path.insert(0, str(WORKSPACE))
    from volume import Volume
    from windows import WindowBlock

    # Phase 2: Runtime anti-bypass probe & order-independent determinism
    check_runtime_probe_and_determinism(args.workdir, Volume, WindowBlock, cases)

    # Phase 3: Strict L=2 fixed-lag causality (future perturbations & prefix truncations)
    t_c0 = time.perf_counter()
    check_strict_causality(args.workdir, Volume, WindowBlock, cases)
    summary["causality_sec"] = round(time.perf_counter() - t_c0, 3)

    # Phase 4: Boundary & edge-geometry stability
    t_b0 = time.perf_counter()
    check_boundary_clips(args.workdir, Volume, WindowBlock, cases)
    summary["boundary_sec"] = round(time.perf_counter() - t_b0, 3)

    # Phase 5: Full 336-clip hidden suite (12 regimes x 28 clips, 2 cohorts of 14 each)
    t_g0 = time.perf_counter()
    regimes = make_regime_defs()
    suite_in = args.workdir / "suite_in"
    suite_out = args.workdir / "suite_out"
    suite_in.mkdir(parents=True, exist_ok=True)

    clip_meta = []
    for r_idx, (r_name, r_fam, r_cfg) in enumerate(regimes):
        for c_idx in range(CLIPS_PER_REGIME):
            cohort = c_idx % 2  # 14 clips in cohort 0, 14 clips in cohort 1
            seed = BASE_SEED + 100000 + r_idx * 1000 + c_idx
            pkt, truth, atlas, _ = generate_clip(seed, r_cfg, cohort, Volume, WindowBlock, c_idx)
            cid = f"r{r_idx + 1:02d}_c{c_idx:02d}"
            np.savez(suite_in / f"{cid}.npz", **pkt)
            clip_meta.append((cid, r_name, r_fam, pkt, truth, atlas))
    summary["suite_gen_sec"] = round(time.perf_counter() - t_g0, 3)

    # Run candidate via unmodified run.py CLI
    t_r0 = time.perf_counter()
    rc, _, err, run_sec = run_cli_batch(suite_in, suite_out, timeout_sec=450.0)
    summary["suite_run_sec"] = round(run_sec, 3)

    # Check peak RSS across parent & child processes (Linux ru_maxrss is in KiB)
    rss_self_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rss_child_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    peak_rss_mib = max(rss_self_mib, rss_child_mib)
    summary["peak_rss_mib"] = round(peak_rss_mib, 2)

    fam_inv = "physics_invariants_and_resources"
    if rc != 0:
        cases.append(dict(name="suite_outputs_valid", family=fam_inv, passed=False,
                          detail=f"run.py exited rc={rc}: {err[-400:]}"))
        cases.append(dict(name="suite_spatial_map_span", family=fam_inv, passed=False, detail="suite run failed"))
        cases.append(dict(name="resource_memory_budget", family=fam_inv, passed=(peak_rss_mib <= MEM_LIMIT_MIB),
                          detail=f"peak_rss={peak_rss_mib:.1f} MiB (limit {MEM_LIMIT_MIB:.0f} MiB)"))
        summary["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        write_outputs(args.out_dir, cases, summary)
        return

    # Score all 336 clips
    t_s0 = time.perf_counter()
    valid_all = True
    valid_err = ""
    max_span = 0.0
    regime_scores = {r_name: {m: [] for m in METRICS} for r_name, _, _ in regimes}

    for cid, r_name, r_fam, pkt, truth, atlas in clip_meta:
        out_path = suite_out / f"{cid}.npy"
        if not out_path.is_file():
            valid_all = False
            valid_err = f"missing {cid}.npy"
            break
        arr = np.load(out_path, allow_pickle=False)
        exp_shape = (2, *map(int, pkt["shape"]))
        if arr.dtype != np.float64 or arr.shape != exp_shape or not np.isfinite(arr).all():
            valid_all = False
            valid_err = f"invalid array for {cid}: dtype={arr.dtype} shape={arr.shape}"
            break
        M = int(pkt["split"])
        sb = span_residual(arr[0], pkt["maps"][:M])
        sn = span_residual(arr[1], pkt["maps"][M:])
        max_span = max(max_span, sb, sn)
        sc = score_clip(arr[0], arr[1], pkt, truth, atlas)
        for m in METRICS:
            regime_scores[r_name][m].append(sc[m])

    summary["suite_score_sec"] = round(time.perf_counter() - t_s0, 3)
    summary["max_span_err"] = max_span

    cases.append(dict(name="suite_outputs_valid", family=fam_inv, passed=valid_all,
                      detail="All 336 outputs valid float64" if valid_all else valid_err))
    cases.append(dict(name="suite_spatial_map_span", family=fam_inv, passed=(valid_all and max_span <= SPAN_TOL),
                      detail=f"max_span_err={max_span:.3e} (tol={SPAN_TOL:.1e})"))
    cases.append(dict(name="resource_memory_budget", family=fam_inv, passed=(peak_rss_mib <= MEM_LIMIT_MIB),
                      detail=f"peak_rss={peak_rss_mib:.1f} MiB (limit {MEM_LIMIT_MIB:.0f} MiB)"))

    if not valid_all:
        summary["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        write_outputs(args.out_dir, cases, summary)
        return

    # Per-regime checks (12 regimes)
    regime_means = {}
    for r_name, r_fam, _ in regimes:
        means = {m: float(np.mean(regime_scores[r_name][m])) for m in METRICS}
        regime_means[r_name] = means
        failed_m = [f"{m}={means[m]:.4f}>{REGIME_CEILINGS[m]:.3f}" for m in METRICS if means[m] > REGIME_CEILINGS[m]]
        cases.append(dict(
            name=r_name,
            family=r_fam,
            passed=(len(failed_m) == 0),
            detail=("PASS " + " ".join(f"{m}={means[m]:.4f}" for m in METRICS)) if not failed_m else ("FAIL: " + ", ".join(failed_m)),
            metrics=means,
        ))

    # Pooled SLA checks (6 metrics)
    pooled_means = {m: float(np.mean([regime_means[r_name][m] for r_name, _, _ in regimes])) for m in METRICS}
    for m in METRICS:
        ok_m = pooled_means[m] <= POOLED_CEILINGS[m]
        cases.append(dict(
            name=f"pooled_{m}",
            family="pooled_suite_slas",
            passed=ok_m,
            detail=f"{m}={pooled_means[m]:.5f} <= {POOLED_CEILINGS[m]:.3f}",
        ))

    summary["pooled"] = pooled_means
    summary["regimes"] = regime_means
    summary["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
    write_outputs(args.out_dir, cases, summary)


if __name__ == "__main__":
    main()
