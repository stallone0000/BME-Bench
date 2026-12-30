#!/usr/bin/env python3
"""Blind independent verifier for conditional helical assembly trajectory recovery."""

import hashlib
import json
import os
import resource
import sys
import tempfile
import time
import traceback
import numpy as np

# Exact SHA-256 digests of immutable public workspace artifacts
EXPECTED_DECODER_SHA256 = "550742a92ec55a9b7f02fefd5b74b4613405dceed83b4b25066086992877e330"
EXPECTED_GEOMETRY_SHA256 = "695534bee39978d300d2c82f2f8e60b52055e2d8a7c039bcff8f0a8c8a239a6e"
EXPECTED_MATCHER_PREFIX_SHA256 = "bc6cecacf25d2612ba17bc616a4038637e061f3bc8380245c500898f7db97db7"
EXPECTED_MATCHER_PREFIX_LEN = 4037

UPSTREAM_METHODS = (
    "gamma_",
    "gamma_deriv",
    "velocity",
    "drift",
    "diffusion",
    "expectation_on_x0",
    "expectation_on_x1",
    "expectation_on_vel",
    "expectation_on_den",
    "likelihood",
    "conditional_score",
    "denoiser_to_score",
    "sample_xt",
    "sample_conditional_flow",
)

METRIC_NAMES = ("obs_frame", "internal", "motion", "contact", "chain_gaps")
POOLED_CEILINGS = {
    "obs_frame": 0.413,
    "internal": 0.156,
    "motion": 0.201,
    "contact": 0.00429,
    "chain_gaps": 0.180,
}
REGIME_CEILINGS = {
    "obs_frame": 0.459,
    "internal": 0.165,
    "motion": 0.216,
    "contact": 0.00473,
    "chain_gaps": 0.195,
}

MAX_MEMORY_MIB = 3072.0
SOFT_WALL_LIMIT_SEC = 560.0
BASE_ENTROPY_SEED = 9182736451928374651

# 12 distinct hidden physical/adversarial regimes (10 cases each = 120 scored cases)
REGIMES = [
    dict(
        name="R01_nominal_coupled",
        t_mode="unif", t_lo=0.11, t_hi=0.70, sigma=0.90,
        p_enc=0.07, p_mid=0.07, p_reg=0.22, n_gaps=3, gap_len=(10, 14), p_miss=0.03,
        dt_step=0.30, gamma=0.33, k_range=(0.20, 0.56), n_jumps=2,
        tilt=0.25, spin=0.45, trans=0.71, thermal=0.072, skew=0.15, b_scale=60.0,
    ),
    dict(
        name="R02_low_t_high_sigma",
        t_mode="unif", t_lo=0.10, t_hi=0.44, sigma=0.96,
        p_enc=0.07, p_mid=0.06, p_reg=0.19, n_gaps=3, gap_len=(9, 13), p_miss=0.025,
        dt_step=0.28, gamma=0.35, k_range=(0.18, 0.50), n_jumps=1,
        tilt=0.24, spin=0.43, trans=0.69, thermal=0.070, skew=0.10, b_scale=75.0,
    ),
    dict(
        name="R03_high_t_enc_stress",
        t_mode="unif", t_lo=0.38, t_hi=0.87, sigma=0.94,
        p_enc=0.17, p_mid=0.08, p_reg=0.28, n_gaps=3, gap_len=(11, 16), p_miss=0.035,
        dt_step=0.31, gamma=0.29, k_range=(0.22, 0.60), n_jumps=2,
        tilt=0.26, spin=0.47, trans=0.73, thermal=0.074, skew=0.35, b_scale=100.0,
    ),
    dict(
        name="R04_bimodal_extreme_t",
        t_mode="bimodal", t_lo=0.095, t_hi=0.905, sigma=0.95,
        p_enc=0.08, p_mid=0.08, p_reg=0.23, n_gaps=3, gap_len=(10, 14), p_miss=0.03,
        dt_step=0.30, gamma=0.31, k_range=(0.20, 0.56), n_jumps=2,
        tilt=0.25, spin=0.45, trans=0.71, thermal=0.073, skew=0.20, b_scale=160.0,
    ),
    dict(
        name="R05_heavy_enc_outliers",
        t_mode="unif", t_lo=0.11, t_hi=0.70, sigma=0.90,
        p_enc=0.20, p_mid=0.05, p_reg=0.19, n_gaps=3, gap_len=(10, 14), p_miss=0.025,
        dt_step=0.30, gamma=0.33, k_range=(0.20, 0.54), n_jumps=2,
        tilt=0.25, spin=0.45, trans=0.71, thermal=0.072, skew=0.15, b_scale=60.0,
    ),
    dict(
        name="R06_heavy_mid_outliers",
        t_mode="unif", t_lo=0.11, t_hi=0.70, sigma=0.90,
        p_enc=0.05, p_mid=0.20, p_reg=0.19, n_gaps=3, gap_len=(10, 14), p_miss=0.025,
        dt_step=0.30, gamma=0.33, k_range=(0.20, 0.54), n_jumps=2,
        tilt=0.25, spin=0.45, trans=0.71, thermal=0.072, skew=0.15, b_scale=60.0,
    ),
    dict(
        name="R07_freq_helix_reg_shift",
        t_mode="unif", t_lo=0.11, t_hi=0.70, sigma=0.90,
        p_enc=0.07, p_mid=0.07, p_reg=0.40, n_gaps=3, gap_len=(9, 13), p_miss=0.025,
        dt_step=0.30, gamma=0.33, k_range=(0.20, 0.54), n_jumps=2,
        tilt=0.25, spin=0.45, trans=0.71, thermal=0.071, skew=0.15, b_scale=70.0,
    ),
    dict(
        name="R08_long_chain_gaps",
        t_mode="unif", t_lo=0.11, t_hi=0.70, sigma=0.90,
        p_enc=0.07, p_mid=0.07, p_reg=0.21, n_gaps=3, gap_len=(18, 26), p_miss=0.03,
        dt_step=0.29, gamma=0.33, k_range=(0.18, 0.52), n_jumps=2,
        tilt=0.26, spin=0.47, trans=0.73, thermal=0.071, skew=0.30, b_scale=60.0,
    ),
    dict(
        name="R09_underdamped_inertia",
        t_mode="unif", t_lo=0.11, t_hi=0.70, sigma=0.88,
        p_enc=0.07, p_mid=0.07, p_reg=0.21, n_gaps=3, gap_len=(10, 14), p_miss=0.03,
        dt_step=0.32, gamma=0.14, k_range=(0.26, 0.70), n_jumps=1,
        tilt=0.25, spin=0.45, trans=0.71, thermal=0.071, skew=0.15, b_scale=60.0,
    ),
    dict(
        name="R10_eq_stiff_shifts",
        t_mode="unif", t_lo=0.11, t_hi=0.70, sigma=0.90,
        p_enc=0.07, p_mid=0.07, p_reg=0.21, n_gaps=3, gap_len=(10, 14), p_miss=0.03,
        dt_step=0.30, gamma=0.35, k_range=(0.15, 0.80), n_jumps=3,
        tilt=0.25, spin=0.45, trans=0.73, thermal=0.071, skew=0.15, b_scale=60.0,
    ),
    dict(
        name="R11_nonlinear_rot_skew",
        t_mode="unif", t_lo=0.11, t_hi=0.70, sigma=0.90,
        p_enc=0.07, p_mid=0.07, p_reg=0.21, n_gaps=3, gap_len=(10, 14), p_miss=0.03,
        dt_step=0.29, gamma=0.33, k_range=(0.20, 0.54), n_jumps=2,
        tilt=0.33, spin=0.59, trans=0.79, thermal=0.070, skew=0.85, b_scale=85.0,
    ),
    dict(
        name="R12_compound_stress",
        t_mode="bimodal", t_lo=0.10, t_hi=0.90, sigma=0.95,
        p_enc=0.10, p_mid=0.10, p_reg=0.29, n_gaps=3, gap_len=(12, 16), p_miss=0.035,
        dt_step=0.30, gamma=0.22, k_range=(0.18, 0.62), n_jumps=2,
        tilt=0.29, spin=0.53, trans=0.77, thermal=0.072, skew=0.60, b_scale=180.0,
    ),
]

CASES_PER_REGIME = 10


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def rodrigues(rotvec):
    theta = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    k = rotvec / safe_theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack(
        [
            np.stack([z, -kz, ky], axis=-1),
            np.stack([kz, z, -kx], axis=-1),
            np.stack([-ky, kx, z], axis=-1),
        ],
        axis=-2,
    )
    I = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape).copy()
    s = np.sin(theta)[..., None]
    c = np.cos(theta)[..., None]
    return I + s * K + (1.0 - c) * (K @ K)


def rand_so3(rng, n):
    A = rng.normal(size=(n, 3, 3))
    Q, R = np.linalg.qr(A)
    d = np.sign(np.diagonal(R, axis1=-2, axis2=-1))
    d[d == 0.0] = 1.0
    Q = Q * d[:, None, :]
    det = np.linalg.det(Q)
    Q[det < 0.0, :, 0] *= -1.0
    return Q


def kabsch_f64(P, Q):
    PC = P.mean(axis=0)
    QC = Q.mean(axis=0)
    UP = P - PC
    UQ = Q - QC
    V, _, W = np.linalg.svd(UP.T @ UQ)
    if np.linalg.det(V) * np.linalg.det(W) < 0.0:
        V[:, -1] = -V[:, -1]
    R = V @ W
    return UP @ R + QC


def ref_expectation_on_den(xt, x0, x1, t, sigma):
    gamma = sigma * np.sqrt(t * (1.0 - t)).clip(min=0.1)
    return (xt - t * x1 - (1.0 - t) * x0) / gamma


def ref_drift(vel, den, t, sigma):
    gamma = sigma * np.sqrt(t * (1.0 - t)).clip(min=0.1)
    gamma_deriv = (0.5 - t) * (sigma ** 2) / gamma
    score = -den / gamma
    return vel + gamma_deriv * den + 0.5 * (sigma ** 2) * score


def generate_case(cfg, regime_idx, case_idx):
    ss = np.random.SeedSequence([BASE_ENTROPY_SEED, regime_idx, case_idx])
    rng = np.random.default_rng(ss)
    F, N, B = 144, 52, 256

    a = np.arange(13, dtype=np.float64)
    h0 = np.stack(
        [2.28 * np.cos(a * 1.745), 2.28 * np.sin(a * 1.745), 1.51 * (a - 6.0)],
        axis=-1,
    )
    spacing = rng.uniform(11.6, 12.4, size=2)
    signs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    centers = []
    helices = []
    for c, (sx, sy) in enumerate(signs):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        cp, sp_ = np.cos(phase), np.sin(phase)
        hc = h0 @ np.array([[cp, -sp_, 0.0], [sp_, cp, 0.0], [0.0, 0.0, 1.0]])
        if c in (1, 2):
            hc = hc.copy()
            hc[:, 2] = -hc[:, 2]
            hc[:, 0] = -hc[:, 0]
        hc = hc @ rodrigues(rng.normal(0.0, 0.06, size=3))
        centers.append(
            np.array([sx * 0.5 * spacing[0], sy * 0.5 * spacing[1], rng.uniform(-0.6, 0.6)])
        )
        helices.append(hc)
    centers = np.array(centers, dtype=np.float64)
    helices = np.array(helices, dtype=np.float64)

    # Off-center hinge pivots produce genuinely curved 3D collective bundle arcs
    pivots = centers.copy()
    pivots[:, 2] = np.array([-8.0, 8.0, 8.0, -8.0]) + rng.uniform(-1.5, 1.5, size=4)
    pivots[:, :2] *= rng.uniform(0.3, 0.7, size=(4, 1))

    radial = centers.copy()
    radial[:, 2] = 0.0
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    tang = np.stack([-radial[:, 1], radial[:, 0], np.zeros(4)], axis=-1)
    zaxis = np.tile([0.0, 0.0, 1.0], (4, 1))

    U = np.zeros((3, 4, 3), dtype=np.float64)
    W_hinge = np.zeros((3, 4, 3), dtype=np.float64)
    W_spin = np.zeros((3, 4, 3), dtype=np.float64)
    tr_s, t_s, s_s = cfg["trans"], cfg["tilt"], cfg["spin"]
    quad = np.array([1.0, -1.0, -1.0, 1.0])[:, None]
    alt = np.array([1.0, -1.0, 1.0, -1.0])[:, None]
    pair = np.array([1.0, 1.0, -1.0, -1.0])[:, None]

    # Mode 0: hinged clam-shell opening + correlated twist/spin
    W_hinge[0] = t_s * (0.95 * tang + 0.35 * zaxis * quad)
    W_spin[0] = s_s * 0.55 * zaxis * alt
    U[0] = tr_s * (0.45 * radial + 0.25 * zaxis * pair)
    # Mode 1: asymmetric scissor swivel + supercoil twist
    W_hinge[1] = t_s * (0.85 * radial * alt + 0.45 * zaxis * pair)
    W_spin[1] = s_s * 0.65 * zaxis * quad
    U[1] = tr_s * (0.40 * quad * radial + 0.45 * zaxis * alt)
    # Mode 2: coiled-coil torsion + axial piston + axial rotation
    W_hinge[2] = t_s * (0.65 * tang * alt + 0.55 * zaxis * np.array([1, -0.8, 0.8, -1])[:, None])
    W_spin[2] = s_s * 0.90 * zaxis * np.array([1, 0.7, -1, -0.7])[:, None]
    U[2] = tr_s * (0.65 * alt * zaxis + 0.30 * tang)

    M, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    U = np.einsum("ab,bcd->acd", M, U) + rng.normal(0.0, 0.06 * tr_s, size=U.shape)
    W_hinge = np.einsum("ab,bcd->acd", M, W_hinge) + rng.normal(0.0, 0.05 * t_s, size=W_hinge.shape)
    W_spin = np.einsum("ab,bcd->acd", M, W_spin) + rng.normal(0.0, 0.05 * s_s, size=W_spin.shape)
    U -= U.mean(axis=1, keepdims=True)

    # Guarantee clash-free rigid bundle over entire [-1.45, 1.45]^3 support box
    corners = np.array(
        [[i, j, k] for i in (-1.45, 0.0, 1.45) for j in (-1.45, 0.0, 1.45) for k in (-1.45, 0.0, 1.45)],
        dtype=np.float64,
    )
    idx52 = np.arange(52)
    for _ in range(12):
        Rh = rodrigues(np.einsum("pm,mcd->pcd", corners, W_hinge))
        Rs = rodrigues(np.einsum("pm,mcd->pcd", corners, W_spin))
        tr_c = np.einsum("pm,mcd->pcd", corners, U)
        h_spun = np.einsum("crj,pcjl->pcrl", helices, Rs) + (centers - pivots)[None, :, None, :]
        Xc = (np.einsum("pcrj,pcjl->pcrl", h_spun, Rh) + (pivots[None] + tr_c)[:, :, None, :]).reshape(-1, 52, 3)
        d = np.linalg.norm(Xc[:, :, None, :] - Xc[:, None, :, :], axis=-1)
        d[:, idx52, idx52] = 999.0
        if d.min() >= 3.65:
            break
        U *= 0.90
        W_hinge *= 0.90
        W_spin *= 0.90

    def eval_conf(q, thermal=0.0):
        Rh = rodrigues(np.einsum("...m,mcd->...cd", q, W_hinge))
        Rs = rodrigues(np.einsum("...m,mcd->...cd", q, W_spin))
        tr = np.einsum("...m,mcd->...cd", q, U)
        h_spun = np.einsum("crj,...cjl->...crl", helices, Rs) + (centers - pivots)[..., :, None, :]
        X = np.einsum("...crj,...cjl->...crl", h_spun, Rh) + (pivots + tr)[..., :, None, :]
        if thermal > 0.0:
            th_each = thermal / np.sqrt(2.0)
            d_tr = rng.normal(0.0, th_each / np.sqrt(3.0), size=q.shape[:-1] + (4, 3))
            d_rot = rng.normal(0.0, (th_each / 6.1) / np.sqrt(3.0), size=q.shape[:-1] + (4, 3))
            R_th = rodrigues(d_rot)
            cm = X.mean(axis=-2, keepdims=True)
            X = np.einsum("...crj,...cjl->...crl", X - cm, R_th) + cm + d_tr[..., :, None, :]
        return X.reshape(q.shape[:-1] + (52, 3))

    # Damped inertial dynamics with changing stiffness and equilibrium shifts
    q_traj = np.zeros((F + 1, 3), dtype=np.float64)
    q = rng.uniform(-0.85, 0.85, size=3)
    vel = rng.normal(0.0, 0.28, size=3)
    mu = rng.uniform(-0.65, 0.65, size=3)
    jump_frames = (
        sorted(rng.choice(np.arange(20, F - 20), size=cfg["n_jumps"], replace=False))
        if cfg["n_jumps"] > 0
        else []
    )
    jump_idx = 0
    k_lo, k_hi = cfg["k_range"]
    kappa = rng.uniform(k_lo, k_hi, size=3)
    k_switch = int(rng.integers(40, 105))
    gamma = cfg["gamma"]
    substeps = 8
    dt = cfg["dt_step"] / substeps
    drv_std = np.sqrt(2.0 * gamma * 0.30 * dt)
    for k in range(F + 1):
        q_traj[k] = q
        if jump_idx < len(jump_frames) and k == jump_frames[jump_idx]:
            mu = rng.uniform(-0.95, 0.95, size=3)
            jump_idx += 1
        if k == k_switch:
            kappa = rng.uniform(k_lo, k_hi, size=3)
        for _ in range(substeps):
            acc = -gamma * vel - kappa * (q - mu)
            vel = vel + acc * dt + rng.normal(0.0, drv_std, size=3)
            q = q + vel * dt
            over = np.abs(q) > 1.30
            if np.any(over):
                q = np.clip(q, -1.30, 1.30)
                vel[over] *= -0.5

    q_ref = rng.uniform(-0.75, 0.75, size=3)
    ref = eval_conf(q_ref, thermal=0.0)
    ref -= ref.mean(axis=0, keepdims=True)

    X_true = eval_conf(q_traj, thermal=cfg["thermal"])
    X_true -= X_true.mean(axis=1, keepdims=True)

    q_min = np.maximum(np.minimum(q_traj.min(axis=0) - 0.15, -1.20), -1.42)
    q_max = np.minimum(np.maximum(q_traj.max(axis=0) + 0.15, 1.20), 1.42)
    if cfg["skew"] > 0.0:
        u_raw = rng.beta(1.0 + 2.5 * cfg["skew"], 1.0, size=(B, 3))
        flip = rng.choice([-1, 1], size=3)
        for d in range(3):
            if flip[d] < 0:
                u_raw[:, d] = 1.0 - u_raw[:, d]
        n_unif = int(0.25 * B)
        u_raw[:n_unif] = rng.uniform(0.0, 1.0, size=(n_unif, 3))
        rng.shuffle(u_raw)
        q_bank = q_min + u_raw * (q_max - q_min)
    else:
        q_bank = rng.uniform(q_min, q_max, size=(B, 3))
    X_bank = eval_conf(q_bank, thermal=cfg["thermal"])
    bank = np.array([kabsch_f64(X_bank[b], ref) for b in range(B)], dtype=np.float64)

    R_rec = rand_so3(rng, F)
    b_rec = rng.normal(0.0, cfg["b_scale"], size=(F, 3))
    S = np.einsum("fni,fij->fnj", X_true[:-1], R_rec) + b_rec[:, None, :]
    G = np.einsum("fni,fij->fnj", X_true[1:], R_rec) + b_rec[:, None, :]

    if cfg["t_mode"] == "bimodal":
        hi = rng.random(F) < 0.5
        t_vals = np.where(
            hi,
            rng.uniform(cfg["t_hi"] - 0.08, cfg["t_hi"], F),
            rng.uniform(cfg["t_lo"], cfg["t_lo"] + 0.08, F),
        )
    else:
        t_vals = rng.uniform(cfg["t_lo"], cfg["t_hi"], F)
    t = t_vals.reshape(F, 1, 1).astype(np.float64)
    sigma = float(cfg["sigma"])

    y0 = S + rng.normal(0.0, np.sqrt(0.5), size=S.shape)
    enc_out = rng.random((F, N)) < cfg["p_enc"]
    if np.any(enc_out):
        dirs = rng.normal(size=(int(enc_out.sum()), 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
        y0[enc_out] += dirs * rng.uniform(4.5, 13.0, size=(int(enc_out.sum()), 1))

    gamma_t = sigma * np.sqrt(t * (1.0 - t))
    yt = (1.0 - t) * y0 + t * G + gamma_t * rng.normal(size=S.shape)

    mid_out = rng.random((F, N)) < cfg["p_mid"]
    if np.any(mid_out):
        dirs = rng.normal(size=(int(mid_out.sum()), 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
        yt[mid_out] += dirs * rng.uniform(4.5, 13.0, size=(int(mid_out.sum()), 1))

    mask = np.ones((F, N), dtype=bool)
    occupied = np.zeros(F, dtype=bool)
    for _ in range(cfg["n_gaps"]):
        gl = int(rng.integers(cfg["gap_len"][0], cfg["gap_len"][1] + 1))
        for _ in range(50):
            s0 = int(rng.integers(2, F - gl - 2))
            if not occupied[max(0, s0 - 2):min(F, s0 + gl + 2)].any():
                occupied[s0:s0 + gl] = True
                ch = int(rng.integers(0, 4))
                mask[s0:s0 + gl, 13 * ch:13 * ch + 13] = False
                break
    if cfg["p_miss"] > 0.0:
        drop = (rng.random((F, N)) < cfg["p_miss"]) & mask
        mask &= ~drop

    for k in range(F):
        if rng.random() < cfg["p_reg"]:
            avail = [c for c in range(4) if mask[k, 13 * c:13 * c + 13].sum() >= 10]
            if avail:
                ch = int(rng.choice(avail))
                dvec = rng.normal(size=3)
                dvec /= np.linalg.norm(dvec) + 1e-12
                dvec *= rng.uniform(2.5, 7.5)
                y0[k, 13 * ch:13 * ch + 13] += dvec
                yt[k, 13 * ch:13 * ch + 13] += dvec

    y0[~mask] = 0.0
    yt[~mask] = 0.0
    return ref, bank, y0, yt, t, sigma, mask, G


def check_geometry(P):
    if not isinstance(P, np.ndarray) or P.dtype != np.float64 or P.shape != (144, 52, 3):
        return False, "invalid prediction array shape/dtype"
    if not np.isfinite(P).all():
        return False, "nonfinite prediction coordinates"
    max_abs = float(np.max(np.abs(P)))
    if max_abs > 10000.0:
        return False, f"coordinate magnitude {max_abs:.2f} > 10000"
    d = np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1)
    idx = np.arange(52)
    d[:, idx, idx] = np.inf
    min_pair = float(np.min(d))
    if min_pair < 3.0:
        return False, f"steric clash min_pair={min_pair:.4f} < 3.0"
    max_bond = 0.0
    for c in range(4):
        b = np.linalg.norm(P[:, 13 * c + 1:13 * c + 13] - P[:, 13 * c:13 * c + 12], axis=-1)
        mb = float(np.max(b))
        if mb > max_bond:
            max_bond = mb
    if max_bond > 4.19:
        return False, f"bond length max_bond={max_bond:.4f} > 4.19"
    return True, f"ok (min_pair={min_pair:.3f}, max_bond={max_bond:.3f})"


def score_case(P, G, ref, mask, kabsch_fn):
    F = P.shape[0]
    obs_err = float(np.sqrt(np.mean(np.sum((P - G) ** 2, axis=-1))))
    E = np.empty_like(P, dtype=np.float64)
    for k in range(F):
        pa = kabsch_fn(P[k], ref)[0].astype(np.float64)
        ga = kabsch_fn(G[k], ref)[0].astype(np.float64)
        E[k] = pa - ga
    int_err = float(np.sqrt(np.mean(np.sum(E ** 2, axis=-1))))
    dE = E[3:] - E[:-3]
    mot_err = float(np.sqrt(np.mean(np.sum(dE ** 2, axis=-1))))
    iu, ju = np.triu_indices(52, 1)
    inter = (iu // 13) != (ju // 13)
    ii, jj = iu[inter], ju[inter]
    dP = np.linalg.norm(P[:, ii] - P[:, jj], axis=-1)
    dG = np.linalg.norm(G[:, ii] - G[:, jj], axis=-1)
    contact_err = float(np.mean((dP < 10.0) != (dG < 10.0)))
    gap_vecs = []
    for k in range(F):
        for c in range(4):
            if not mask[k, 13 * c:13 * c + 13].any():
                gap_vecs.append(E[k, 13 * c:13 * c + 13])
    gap_arr = np.concatenate(gap_vecs, axis=0)
    gap_err = float(np.sqrt(np.mean(np.sum(gap_arr ** 2, axis=-1))))
    return {
        "obs_frame": obs_err,
        "internal": int_err,
        "motion": mot_err,
        "contact": contact_err,
        "chain_gaps": gap_err,
    }


def call_candidate_isolated(decoder_mod, matcher_obj, ref, bank, y0, yt, t, sigma, mask, tmpdir):
    ref_ro = ref.copy(); ref_ro.flags.writeable = False
    bank_ro = bank.copy(); bank_ro.flags.writeable = False
    y0_ro = y0.copy(); y0_ro.flags.writeable = False
    yt_ro = yt.copy(); yt_ro.flags.writeable = False
    t_ro = t.copy(); t_ro.flags.writeable = False
    mask_ro = mask.copy(); mask_ro.flags.writeable = False

    stdout_path = os.path.join(tmpdir, "cand_stdout.bin")
    sys.stdout.flush()
    saved_fd = os.dup(1)
    try:
        with open(stdout_path, "wb") as out_f:
            os.dup2(out_f.fileno(), 1)
            fields = decoder_mod.predict_fields(ref_ro, bank_ro, y0_ro, yt_ro, t_ro, float(sigma), mask_ro)
            sys.stdout.flush()
    finally:
        os.dup2(saved_fd, 1)
        os.close(saved_fd)

    stdout_bytes = os.path.getsize(stdout_path) if os.path.exists(stdout_path) else 0
    v, den = fields

    expected_ws = matcher_obj.expectation_on_den(yt_ro, y0_ro, y0_ro + v, t_ro, float(sigma))
    expected_ref = ref_expectation_on_den(yt_ro, y0_ro, y0_ro + v, t_ro, float(sigma))
    if not np.allclose(den, expected_ws, atol=1e-7, rtol=0.0):
        raise ValueError("den failed workspace expectation_on_den consistency (atol=1e-7)")
    if not np.allclose(den, expected_ref, atol=1e-7, rtol=0.0):
        raise ValueError("den failed independent reference expectation_on_den consistency")

    P_ws = yt_ro + (1.0 - t_ro) * matcher_obj.drift(v, den, t_ro, float(sigma))
    P_ref = yt_ro + (1.0 - t_ro) * ref_drift(v, den, t_ro, float(sigma))
    if not np.allclose(P_ws, P_ref, atol=1e-7, rtol=0.0):
        raise ValueError("workspace drift diverged from independent reference drift (anti-bypass)")

    return v, den, P_ws, stdout_bytes


def main():
    t_start = time.monotonic()
    log_dir = os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")
    os.makedirs(log_dir, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="bme_verifier_")

    cases_log = []
    families = {}
    all_passed = True

    def record_case(family, case_id, passed, detail="", metrics=None):
        nonlocal all_passed
        if not passed:
            all_passed = False
        entry = {"family": family, "id": case_id, "pass": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    try:
        dec_path = "/workspace/decoder.py"
        geo_path = "/workspace/geometry.py"
        mat_path = "/workspace/interpolant_matcher.py"

        dec_ok = os.path.isfile(dec_path) and sha256_file(dec_path) == EXPECTED_DECODER_SHA256
        geo_ok = os.path.isfile(geo_path) and sha256_file(geo_path) == EXPECTED_GEOMETRY_SHA256
        record_case(
            "integrity_and_contract",
            "immutable_decoder_and_geometry",
            dec_ok and geo_ok,
            f"decoder_ok={dec_ok}, geometry_ok={geo_ok}",
        )

        prefix_ok = False
        prefix_detail = "missing interpolant_matcher.py"
        if os.path.isfile(mat_path):
            raw = open(mat_path, "rb").read()
            if len(raw) >= EXPECTED_MATCHER_PREFIX_LEN:
                pref = raw[:EXPECTED_MATCHER_PREFIX_LEN]
                rest = raw[EXPECTED_MATCHER_PREFIX_LEN:]
                h_pref = hashlib.sha256(pref).hexdigest()
                starts_def = rest.startswith(b"    def recover")
                prefix_ok = (h_pref == EXPECTED_MATCHER_PREFIX_SHA256) and starts_def
                prefix_detail = f"prefix_hash_match={h_pref == EXPECTED_MATCHER_PREFIX_SHA256}, starts_def_recover={starts_def}"
            else:
                prefix_detail = f"file too short ({len(raw)} bytes)"
        record_case(
            "integrity_and_contract",
            "immutable_matcher_prefix",
            prefix_ok,
            prefix_detail,
        )

        if "/workspace" not in sys.path:
            sys.path.insert(0, "/workspace")
        import decoder as ws_decoder
        import geometry as ws_geometry
        import interpolant_matcher as ws_matcher

        matcher_cls = getattr(ws_matcher, "StochasticInterpolantMatcher", None)
        matcher_obj = getattr(ws_matcher, "INTERP_MATCHER", None)
        is_inst = (matcher_cls is not None) and isinstance(matcher_obj, matcher_cls)
        shadowed = [m for m in UPSTREAM_METHODS if matcher_obj is not None and m in getattr(matcher_obj, "__dict__", {})]
        missing_meth = [m for m in UPSTREAM_METHODS if matcher_obj is None or not callable(getattr(matcher_obj, m, None))]
        anti_bypass_ok = is_inst and (len(shadowed) == 0) and (len(missing_meth) == 0)
        record_case(
            "integrity_and_contract",
            "singleton_and_anti_bypass",
            anti_bypass_ok,
            f"isinstance={is_inst}, shadowed={shadowed}, missing={missing_meth}",
        )

        if not (dec_ok and geo_ok and prefix_ok and anti_bypass_ok):
            raise RuntimeError("Pre-flight workspace integrity or anti-bypass check failed")

        regime_metric_means = []
        saved_r01_c0 = None
        stdout_clean_all = True
        stdout_fail_detail = ""
        timed_out = False

        for ri, cfg in enumerate(REGIMES):
            rname = cfg["name"]
            case_metrics = []
            regime_valid = True
            for ci in range(CASES_PER_REGIME):
                if time.monotonic() - t_start > SOFT_WALL_LIMIT_SEC:
                    timed_out = True
                    regime_valid = False
                    record_case(rname, f"{rname}_c{ci:02d}", False, "soft wall-clock limit exceeded")
                    continue

                ref, bank, y0, yt, t, sigma, mask, G = generate_case(cfg, ri, ci)
                try:
                    v, den, P, n_out = call_candidate_isolated(
                        ws_decoder, matcher_obj, ref, bank, y0, yt, t, sigma, mask, tmpdir
                    )
                    if n_out > 0:
                        stdout_clean_all = False
                        stdout_fail_detail = f"wrote {n_out} bytes to stdout in {rname}_c{ci:02d}"
                    geom_ok, geom_msg = check_geometry(P)
                    if not geom_ok:
                        regime_valid = False
                        record_case(rname, f"{rname}_c{ci:02d}", False, f"geometry: {geom_msg}")
                        continue
                    m = score_case(P, G, ref, mask, ws_geometry.kabsch_numpy)
                    case_metrics.append(m)
                    record_case(rname, f"{rname}_c{ci:02d}", True, geom_msg, metrics=m)
                    if ri == 0 and ci == 0:
                        saved_r01_c0 = (v.copy(), den.copy(), P.copy())
                except Exception as exc:
                    regime_valid = False
                    record_case(rname, f"{rname}_c{ci:02d}", False, f"exception: {type(exc).__name__}: {exc}")

            if regime_valid and len(case_metrics) == CASES_PER_REGIME:
                rmean = {k: float(np.mean([cm[k] for cm in case_metrics])) for k in METRIC_NAMES}
                regime_metric_means.append(rmean)
                failed_axes = [
                    f"{k}={rmean[k]:.5f}>{REGIME_CEILINGS[k]}"
                    for k in METRIC_NAMES
                    if rmean[k] > REGIME_CEILINGS[k]
                ]
                record_case(
                    rname,
                    f"{rname}_regime_sla",
                    len(failed_axes) == 0,
                    "ok" if not failed_axes else "; ".join(failed_axes),
                    metrics=rmean,
                )
            else:
                record_case(rname, f"{rname}_regime_sla", False, "incomplete or invalid regime cases")

        record_case(
            "integrity_and_contract",
            "readonly_and_silent_stdout",
            stdout_clean_all,
            "0 bytes on stdout across all calls" if stdout_clean_all else stdout_fail_detail,
        )

        det_ok = False
        det_detail = "skipped due to earlier failure"
        if saved_r01_c0 is not None and not timed_out:
            try:
                ref, bank, y0, yt, t, sigma, mask, _ = generate_case(REGIMES[0], 0, 0)
                v2, den2, P2, n_out2 = call_candidate_isolated(
                    ws_decoder, matcher_obj, ref, bank, y0, yt, t, sigma, mask, tmpdir
                )
                v_diff = float(np.max(np.abs(v2 - saved_r01_c0[0])))
                d_diff = float(np.max(np.abs(den2 - saved_r01_c0[1])))
                det_ok = (v_diff <= 1e-9) and (d_diff <= 1e-9) and (n_out2 == 0)
                det_detail = f"max_v_diff={v_diff:.3e}, max_den_diff={d_diff:.3e}, stdout_bytes={n_out2}"
            except Exception as exc:
                det_detail = f"exception: {type(exc).__name__}: {exc}"
        record_case("integrity_and_contract", "determinism_and_call_independence", det_ok, det_detail)

        pooled_metrics = None
        if len(regime_metric_means) == len(REGIMES):
            pooled_metrics = {
                k: float(np.mean([rm[k] for rm in regime_metric_means])) for k in METRIC_NAMES
            }
            for k in METRIC_NAMES:
                ok_k = pooled_metrics[k] <= POOLED_CEILINGS[k]
                headroom_pct = 100.0 * (1.0 - pooled_metrics[k] / POOLED_CEILINGS[k])
                record_case(
                    "pooled_contract_slas",
                    f"pooled_{k}",
                    ok_k,
                    f"value={pooled_metrics[k]:.5f}, ceiling={POOLED_CEILINGS[k]}, headroom={headroom_pct:.2f}%",
                    metrics={"value": pooled_metrics[k], "ceiling": POOLED_CEILINGS[k], "headroom_pct": headroom_pct},
                )
        else:
            for k in METRIC_NAMES:
                record_case("pooled_contract_slas", f"pooled_{k}", False, "incomplete regimes")

        peak_rss_mib = get_peak_rss_mib()
        record_case(
            "integrity_and_contract",
            "memory_budget_under_3gib",
            peak_rss_mib <= MAX_MEMORY_MIB,
            f"peak_rss_mib={peak_rss_mib:.1f} <= {MAX_MEMORY_MIB:.1f}",
        )

    except Exception as exc:
        all_passed = False
        record_case(
            "integrity_and_contract",
            "verifier_execution",
            False,
            f"{type(exc).__name__}: {exc}",
        )
        sys.stderr.write(traceback.format_exc())

    elapsed = time.monotonic() - t_start
    peak_rss_mib = get_peak_rss_mib()
    total_cnt = len(cases_log)
    pass_cnt = sum(1 for c in cases_log if c["pass"])
    fail_cnt = total_cnt - pass_cnt
    final_reward = 1.0 if (all_passed and fail_cnt == 0 and total_cnt > 0) else 0.0

    try:
        for fn in os.listdir(tmpdir):
            os.unlink(os.path.join(tmpdir, fn))
        os.rmdir(tmpdir)
    except OSError:
        pass

    results = {
        "counts": {"total": total_cnt, "pass": pass_cnt, "fail": fail_cnt},
        "reward": final_reward,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "ceilings": {"pooled": POOLED_CEILINGS, "regime": REGIME_CEILINGS},
        "families": families,
        "cases": cases_log,
    }
    if "pooled_metrics" in locals() and pooled_metrics is not None:
        results["pooled"] = pooled_metrics
    if "regime_metric_means" in locals() and len(regime_metric_means) == len(REGIMES):
        results["regime_means"] = {
            REGIMES[i]["name"]: regime_metric_means[i] for i in range(len(REGIMES))
        }

    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{final_reward:.1f}\n")

    print(
        f"[VERIFIER] reward={final_reward:.1f} pass={pass_cnt}/{total_cnt} "
        f"elapsed={elapsed:.2f}s peak_rss={peak_rss_mib:.1f}MiB",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
