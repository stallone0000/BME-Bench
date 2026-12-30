"""Independent hidden verifier for local atlas transfer and edge audit."""
import argparse
import hashlib
import importlib
import itertools
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch


# Expected SHA-256 of immutable file prefixes up to and including '# EDIT BELOW\n'
EXPECTED_PREFIX_SHA256 = {
    "transfer.py": "76b2ef898a5aaab07d05387256bf011d30f0b468c16621b1a844d3636a092d94",
    "edges.py": "b4bb98446a34fb780fc7078ad0667d5c4568b5a9f8ca7453b24b789b44cb08fa",
}

PERMS = np.array([
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
], dtype=np.int64)

READOUT_NAMES = ("transfer", "binding", "tf", "re", "expression")
CAPS_POOLED = np.array([0.480, 0.498, 0.427, 0.438, 0.389], dtype=np.float64)
CAPS_HIGH_AMB = np.array([0.680, 0.720, 0.654, 0.699, 0.571], dtype=np.float64)
CAPS_OTHER = np.array([0.580, 0.600, 0.654, 0.699, 0.571], dtype=np.float64)
HIGH_AMB_REGIMES = {3, 6, 7}
A_STAB = np.array([1.0, 0.05, 0.06, 0.06, 0.5], dtype=np.float64)

HARD_COORD_TOL = 1.0 + 1e-8
HARD_ALLOC_TOL = 2e-6
MAX_RSS_MIB = 3072.0
GENES_PER_REGIME = 128

BASE_CFG = dict(
    w_col_norm=1.8,
    dir_col_norm=0.95,
    b_scale=0.12,
    b_shift=0.15,
    v_row_norm=1.6,
    c_scale=0.12,
    c_shift=0.15,
    u_norm=2.0,
    prec_scale=1.45,
    prec_hetero=True,
)


def _rc(**kw):
    cfg = dict(BASE_CFG)
    cfg.update(kw)
    if "dropout_eval" not in cfg:
        cfg["dropout_eval"] = cfg.get("dropout_obs", 0.15)
    return cfg


# Twelve distinct hidden statistical & biological regimes (128 genes each = 1,536 genes)
# Regimes 3, 6, 7 form the higher-ambiguity group per contract.
REGIMES = [
    _rc(id=1, name="balanced_multiome", d=6, k=2, n=6, n_act=6,
        sigma=0.27, rho_cov=0.60, burst=0.18, smooth=7.0,
        hmm_mode="sticky", rho_tf=0.35, rho_cross=0.52, dropout_obs=0.15, motif_mode="sparse", dir_aligned=True),
    _rc(id=2, name="sticky_scrambled", d=7, k=2, n=7, n_act=6,
        sigma=0.285, rho_cov=0.55, burst=0.18, smooth=7.0,
        hmm_mode="strong_sticky_scrambled", rho_tf=0.40, rho_cross=0.55, dropout_obs=0.15, motif_mode="sparse", dir_aligned=True),
    _rc(id=3, name="high_amb_collinear", d=8, k=3, n=5, n_act=7,
        sigma=0.205, rho_cov=0.55, burst=0.18, smooth=8.5,
        hmm_mode="near_uniform", rho_tf=0.52, rho_cross=0.68, dropout_obs=0.20, motif_mode="dense", dir_aligned=True),
    _rc(id=4, name="severe_burst_damage", d=6, k=2, n=8, n_act=6,
        sigma=0.275, rho_cov=0.75, burst=0.38, smooth=6.5,
        hmm_mode="sticky", rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode="sparse", dir_aligned=True),
    _rc(id=5, name="isolated_motif_ewc", d=8, k=2, n=6, n_act=6,
        sigma=0.255, rho_cov=0.50, burst=0.18, smooth=7.5, prec_scale=2.2,
        hmm_mode="block_zero", rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode="isolated", dir_aligned=True),
    _rc(id=6, name="high_amb_dropout_low_n", d=7, k=3, n=3, n_act=6,
        sigma=0.17, rho_cov=0.55, burst=0.18, smooth=8.5,
        hmm_mode="strong_sticky_scrambled", rho_tf=0.45, rho_cross=0.60, dropout_obs=0.35, motif_mode="block", dir_aligned=True),
    _rc(id=7, name="high_amb_max_dim", d=11, k=4, n=7, n_act=8,
        sigma=0.28, rho_cov=0.55, burst=0.20, smooth=8.5,
        hmm_mode="sticky", rho_tf=0.45, rho_cross=0.60, dropout_obs=0.20, motif_mode="sparse", dir_aligned=True),
    _rc(id=8, name="strong_cov_cyclic", d=7, k=2, n=6, n_act=6,
        sigma=0.34, rho_cov=0.93, cov_hetero=True, burst=0.20, smooth=7.0,
        hmm_mode="cyclic_drift", rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode="block", dir_aligned=True),
    _rc(id=9, name="dense_motif_antagonism", d=9, k=3, n=9, n_act=7,
        sigma=0.31, rho_cov=0.55, burst=0.18, smooth=12.0,
        hmm_mode="sticky", rho_tf=0.40, rho_cross=0.55, dropout_obs=0.18, motif_mode="dense", dir_aligned=True, dir_mixed_sign=True),
    _rc(id=10, name="short_panel_switch", d=5, k=2, n=2, n_act=5,
        sigma=0.105, rho_cov=0.50, burst=0.14, smooth=7.5,
        hmm_mode="antidiag_switch", rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode="sparse", dir_aligned=True),
    _rc(id=11, name="min_dim_relu_gating", d=4, k=1, n=4, n_act=6,
        b_scale=0.16, b_shift=0.12, c_scale=0.16, c_shift=0.12, sigma=0.135, rho_cov=0.60, burst=0.22, smooth=7.5,
        hmm_mode="strong_sticky_scrambled", rho_tf=0.35, rho_cross=0.55, dropout_obs=0.15, motif_mode="dense", dir_aligned=True),
    _rc(id=12, name="long_nonstationary", d=10, k=3, n=10, n_act=8,
        sigma=0.285, rho_cov=0.65, cov_hetero=True, burst=0.26, smooth=8.0,
        hmm_mode="nonstationary", rho_tf=0.40, rho_cross=0.55, dropout_obs=0.20, motif_mode="sparse", dir_aligned=True),
]


# ---------------------------------------------------------------------------
# Independent Reference Math (Exact Allocation, Penalty, Readouts)
# ---------------------------------------------------------------------------
_ALLOC_CACHE = {}
_CAND_CACHE = {}


def _alloc_tables(d):
    if d in _ALLOC_CACHE:
        return _ALLOC_CACHE[d]
    n_masks = 1 << d
    masks = np.arange(n_masks, dtype=np.int32)
    bits = ((masks[:, None] >> np.arange(d, dtype=np.int32)[None, :]) & 1).astype(np.float64)
    pop = bits.sum(axis=1).astype(np.int32)
    fact = [math.factorial(i) for i in range(d + 1)]
    denom = float(fact[d])
    w_by_s = np.array([fact[s] * fact[d - s - 1] / denom for s in range(d)], dtype=np.float64)
    W = np.zeros((d, n_masks), dtype=np.float64)
    for j in range(d):
        bit = 1 << j
        s_without = masks[(masks & bit) == 0]
        s_with = s_without | bit
        wts = w_by_s[pop[s_without]]
        W[j, s_with] = wts
        W[j, s_without] = -wts
    _ALLOC_CACHE[d] = (bits, W)
    return bits, W


def exact_allocation(w, b, v, c, u, h, query):
    """Exact uniform-order marginal allocation at query (Q, d) in float64."""
    q_arr = np.asarray(query, dtype=np.float64)
    Q, d = q_arr.shape
    bits, W = _alloc_tables(d)
    X = (bits[None, :, :] * q_arr[:, None, :]).reshape(-1, d)
    h1 = X @ w.T + b[None, :]
    np.maximum(h1, 0.0, out=h1)
    h2 = h1 @ v.T + c[None, :]
    np.maximum(h2, 0.0, out=h2)
    out = (h2 @ u.T + h[None, :]).reshape(Q, -1)
    return out @ W.T


def forward_np(w, b, v, c, u, h, X):
    h1 = np.maximum(X @ w.T + b[None, :], 0.0)
    h2 = np.maximum(h1 @ v.T + c[None, :], 0.0)
    return (h2 @ u.T + h[None, :])[:, 0]


def get_candidates(d, k):
    key = (int(d), int(k))
    if key in _CAND_CACHE:
        return _CAND_CACHE[key]
    rows = []
    for idxs in itertools.combinations(range(d), k):
        for signs in itertools.product((-1.0, 1.0), repeat=k):
            z = np.zeros(d, dtype=np.float64)
            for idx, s in zip(idxs, signs):
                z[idx] = s
            rows.append(z)
    Z = np.asarray(rows, dtype=np.float64)
    _CAND_CACHE[key] = Z
    return Z


def penalty_quad_matrix(case):
    direction = case["direction"]
    precision = case["precision"]
    motif = case["motif"]
    smooth = float(case["smooth"])
    r, t = motif.shape
    d = t + r
    adj = np.zeros((d, d), dtype=np.float64)
    adj[:t, -r:] = motif.T
    adj[-r:, :t] = motif
    deg_raw = adj.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(deg_raw + 1e-12)
    L = (np.diag(deg_raw) - adj) * (inv_sqrt[:, None] * inv_sqrt[None, :])
    G = direction.T @ direction
    diag_ewc = np.sum(precision * (direction ** 2), axis=0)
    return np.diag(diag_ewc) + smooth * (G * L)


def ref_cosine_similarity_0(X):
    norms = (X ** 2).sum(axis=1) ** 0.5
    A = X.T / (norms + norms.mean() / 1000000.0)
    return np.dot(A.T, A)


def compute_readouts(case, z, probes):
    w = case["w"] + case["direction"] * z[None, :]
    b, v, c, u, h = case["b"], case["v"], case["c"], case["u"], case["h"]
    t = case["tf"].shape[2]
    corr = ref_cosine_similarity_0(w.T)[:t, t:]
    A = exact_allocation(w, b, v, c, u, h, case["query"])
    A_tf = A[:, :t]
    A_re = A[:, t:]
    r_tf = np.vstack([A_tf, 2.0 * np.abs(A_tf).mean(axis=0, keepdims=True)])
    r_re = np.vstack([A_re, 2.0 * np.abs(A_re).mean(axis=0, keepdims=True)])
    r_expr = forward_np(w, b, v, c, u, h, probes)
    return (z, corr, r_tf, r_re, r_expr), A


# ---------------------------------------------------------------------------
# Independent Hidden Workload Generators
# ---------------------------------------------------------------------------
def make_paired_profiles(rng, n_samples, t, r, motif, rho_tf=0.35, rho_cross=0.50, dropout=0.0):
    tf_raw = rng.standard_normal((n_samples, t))
    if rho_tf > 0.0:
        z_shared = rng.standard_normal((n_samples, 1))
        tf = math.sqrt(rho_tf) * z_shared + math.sqrt(1.0 - rho_tf) * tf_raw
    else:
        tf = tf_raw

    row_sums = motif.sum(axis=1, keepdims=True)
    if np.any(row_sums > 0):
        M_norm = np.where(row_sums > 0, motif / np.maximum(row_sums, 1e-12), 0.0)
        re_from_tf = tf @ M_norm.T
        row_var = np.sum(M_norm ** 2, axis=1)
        if rho_tf > 0.0:
            row_var = (1.0 - rho_tf) * row_var + rho_tf * (M_norm.sum(axis=1) ** 2)
        scale = np.where(row_var > 1e-12, 1.0 / np.sqrt(np.maximum(row_var, 1e-12)), 0.0)
        re_from_tf = re_from_tf * scale[None, :]
        has_motif = (row_sums[:, 0] > 0).astype(np.float64)
    else:
        re_from_tf = np.zeros((n_samples, r), dtype=np.float64)
        has_motif = np.zeros(r, dtype=np.float64)

    re_ind = rng.standard_normal((n_samples, r))
    z_glob = rng.standard_normal((n_samples, 1))
    re_iso = math.sqrt(0.3 * rho_cross) * z_glob + math.sqrt(1.0 - 0.3 * rho_cross) * re_ind
    re_conn = math.sqrt(rho_cross) * re_from_tf + math.sqrt(1.0 - rho_cross) * re_ind
    re = has_motif[None, :] * re_conn + (1.0 - has_motif[None, :]) * re_iso

    if dropout > 0.0:
        mask = rng.random((n_samples, r)) < dropout
        re = np.where(mask, 0.0, re)
    return tf.astype(np.float64), re.astype(np.float64)


def make_hmm(rng, n, mode):
    if mode == "sticky":
        start = np.array([0.22, 0.16, 0.16, 0.16, 0.15, 0.15], dtype=np.float64)
        stay = 0.90
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "strong_sticky_scrambled":
        start = np.array([0.03, 0.25, 0.24, 0.16, 0.16, 0.16], dtype=np.float64)
        stay = 0.93
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "near_uniform":
        start = np.array([0.18, 0.18, 0.16, 0.16, 0.16, 0.16], dtype=np.float64)
        stay = 0.35
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "cyclic_drift":
        start = np.array([0.08, 0.32, 0.20, 0.20, 0.10, 0.10], dtype=np.float64)
        move_one = np.full((6, 6), 0.01, dtype=np.float64)
        for i in range(6):
            move_one[i, i] = 0.20
            move_one[i, (i + 1) % 6] = 0.76
        move_one /= move_one.sum(axis=1, keepdims=True)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "antidiag_switch":
        start = np.array([0.12, 0.22, 0.22, 0.16, 0.14, 0.14], dtype=np.float64)
        move_one = np.full((6, 6), 0.015, dtype=np.float64)
        for i in range(6):
            move_one[i, 5 - i] = 0.925
        move_one /= move_one.sum(axis=1, keepdims=True)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "nonstationary":
        start = rng.dirichlet(np.array([1.0, 2.2, 2.2, 1.6, 1.5, 1.5]))
        move = np.empty((n - 1, 6, 6), dtype=np.float64)
        for g in range(n - 1):
            if g % 2 == 0:
                m = np.full((6, 6), 0.015)
                np.fill_diagonal(m, 0.925)
            else:
                m = np.full((6, 6), 0.015)
                for i in range(6):
                    m[i, (i + 2) % 6] = 0.925
            move[g] = m / m.sum(axis=1, keepdims=True)
    elif mode == "block_zero":
        start = np.array([0.0, 0.4, 0.3, 0.3, 0.0, 0.0], dtype=np.float64)
        move_one = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            move_one[i, i] = 0.80
            move_one[i, (i + 1) % 6] = 0.20
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "deterministic":
        start = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        move_one = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            move_one[i, (i + 1) % 6] = 1.0
        move = np.tile(move_one, (n - 1, 1, 1))
    else:
        raise ValueError(f"Unknown HMM mode: {mode}")
    return start, move


def make_cov(rng, n, sigma, rho_cov=0.0, hetero=False):
    cov = np.empty((n, 3, 3), dtype=np.float64)
    for g in range(n):
        scales = sigma * rng.uniform(0.6, 1.5, size=3) if hetero else np.full(3, sigma, dtype=np.float64)
        if rho_cov != 0.0:
            r_g = rho_cov if not hetero else rng.uniform(0.5 * rho_cov, rho_cov)
            C = np.full((3, 3), r_g, dtype=np.float64)
            np.fill_diagonal(C, 1.0)
        else:
            C = np.eye(3, dtype=np.float64)
        cov[g] = C * np.outer(scales, scales)
    return cov


def generate_gene(rng, cfg):
    d = cfg["d"]
    t = d // 2
    r = d - t
    k = cfg["k"]
    n = cfg["n"]
    n_act = cfg.get("n_act", 6)

    w = rng.standard_normal((64, d))
    w = w / np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-12) * (
        cfg.get("w_col_norm", 1.8) * rng.uniform(0.88, 1.12, size=(1, d))
    )
    b = rng.standard_normal(64) * cfg.get("b_scale", 0.12) + cfg.get("b_shift", 0.15)
    v = rng.standard_normal((16, 64))
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12) * cfg.get("v_row_norm", 1.6)
    c = rng.standard_normal(16) * cfg.get("c_scale", 0.12) + cfg.get("c_shift", 0.15)
    u = rng.standard_normal((1, 16))
    u = u / np.maximum(np.linalg.norm(u), 1e-12) * cfg.get("u_norm", 2.0)
    h = rng.standard_normal(1) * 0.1

    direction = np.zeros((64, d), dtype=np.float64)
    if n_act > 0:
        act_rows = rng.choice(64, size=n_act, replace=False)
        dir_col_norm = cfg.get("dir_col_norm", 0.95)
        if cfg.get("dir_aligned", False):
            base_vec = rng.standard_normal((n_act, 1))
            signs = rng.choice([-1.0, 1.0], size=(1, d)) if cfg.get("dir_mixed_sign", False) else np.ones((1, d))
            raw = 0.72 * (base_vec * signs) + 0.69 * rng.standard_normal((n_act, d))
        else:
            base_vec = rng.standard_normal((n_act, 1))
            raw = 0.45 * base_vec + 0.89 * rng.standard_normal((n_act, d))
        raw = raw / np.maximum(np.linalg.norm(raw, axis=0, keepdims=True), 1e-12) * dir_col_norm
        direction[act_rows] = raw

    if cfg.get("prec_hetero", False):
        col_prec = np.exp(rng.uniform(-0.9, 1.1, size=(1, d)))
        precision = col_prec * rng.uniform(0.75, 1.25, size=(64, d)) * cfg.get("prec_scale", 1.45)
    else:
        precision = rng.uniform(0.7, 1.3, size=(64, d)) * cfg.get("prec_scale", 0.60)

    motif_mode = cfg.get("motif_mode", "sparse")
    if motif_mode == "zero":
        motif = np.zeros((r, t), dtype=np.float64)
    elif motif_mode == "sparse":
        motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < 0.55)
        if np.all(motif == 0):
            motif[0, 0] = 1.0
    elif motif_mode == "isolated":
        motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < 0.65)
        motif[0, :] = 0.0
        motif[:, 0] = 0.0
    elif motif_mode == "dense":
        motif = np.abs(rng.standard_normal((r, t))) + 0.3
    elif motif_mode == "block":
        motif = np.zeros((r, t), dtype=np.float64)
        for i in range(r):
            motif[i, i % t] = rng.uniform(0.8, 2.0)
            if t > 1 and rng.random() < 0.4:
                motif[i, (i + 1) % t] = rng.uniform(0.3, 1.0)
    else:
        motif = np.abs(rng.standard_normal((r, t)))

    smooth = float(cfg.get("smooth", 5.0))
    case = dict(
        w=w, b=b, v=v, c=c, u=u, h=h,
        direction=direction, precision=precision,
        motif=motif, smooth=smooth,
        k=np.array(k, dtype=np.int64),
    )

    Z = get_candidates(d, k)
    Q = penalty_quad_matrix(case)
    log_p = -0.5 * np.einsum("mi,ij,mj->m", Z, Q, Z)
    log_p -= np.max(log_p)
    probs = np.exp(log_p)
    probs /= probs.sum()
    z_star = Z[int(rng.choice(len(Z), p=probs))].copy()

    rho_tf = cfg.get("rho_tf", 0.35)
    rho_cross = cfg.get("rho_cross", 0.50)
    dropout_obs = cfg.get("dropout_obs", 0.15)
    dropout_eval = cfg.get("dropout_eval", dropout_obs)

    tf_true, re_true = make_paired_profiles(rng, n * 3, t, r, motif, rho_tf, rho_cross, dropout_obs)
    tf_true = tf_true.reshape(n, 3, t)
    re_true = re_true.reshape(n, 3, r)

    q_tf, q_re = make_paired_profiles(rng, 4, t, r, motif, rho_tf, rho_cross, dropout_eval)
    query = np.concatenate([q_tf, q_re], axis=1)

    p_tf, p_re = make_paired_profiles(rng, 20, t, r, motif, rho_tf, rho_cross, dropout_eval)
    probes = np.concatenate([p_tf, p_re], axis=1)

    start, move = make_hmm(rng, n, cfg.get("hmm_mode", "sticky"))
    states = np.empty(n, dtype=np.int64)
    states[0] = int(rng.choice(6, p=start))
    for g in range(n - 1):
        states[g + 1] = int(rng.choice(6, p=move[g, states[g]]))

    tf_rec = tf_true.copy()
    re_rec = np.empty_like(re_true)
    for g in range(n):
        perm = PERMS[states[g]]
        for a in range(3):
            re_rec[g, perm[a]] = re_true[g, a]

    w_star = w + direction * z_star[None, :]
    X_true = np.concatenate([tf_true, re_true], axis=-1).reshape(n * 3, d)
    y_clean = forward_np(w_star, b, v, c, u, h, X_true).reshape(n, 3)

    cov = make_cov(rng, n, cfg["sigma"], cfg.get("rho_cov", 0.4), cfg.get("cov_hetero", False))
    burst = float(cfg.get("burst", 0.15))
    y = np.empty((n, 3), dtype=np.float64)
    for g in range(n):
        damaged = rng.random() < burst
        c_g = cov[g] * (16.0 if damaged else 1.0)
        y[g] = y_clean[g] + rng.multivariate_normal(np.zeros(3), c_g)

    case.update(
        tf=tf_rec, re=re_rec, y=y, cov=cov,
        burst=np.array(burst, dtype=np.float64),
        start=start, move=move, query=query,
    )
    return case, dict(z_star=z_star, probes=probes)


# ---------------------------------------------------------------------------
# Case Recording & Immutability Helpers
# ---------------------------------------------------------------------------
def snapshot_case(case):
    snap = {}
    for k, v in case.items():
        if isinstance(v, np.ndarray):
            snap[k] = v.tobytes()
        else:
            snap[k] = v
    return snap


def check_unmodified(case, snap):
    for k, expected in snap.items():
        if k not in case:
            return f"missing key {k}"
        val = case[k]
        if isinstance(expected, bytes):
            if not isinstance(val, np.ndarray) or val.tobytes() != expected:
                return f"mutated array key {k}"
        else:
            if val != expected:
                return f"mutated scalar key {k}"
    return None


def validate_z(z_raw, d, k):
    try:
        z = np.asarray(z_raw, dtype=np.float64)
    except Exception as exc:
        return None, f"cannot convert infer output to float64: {exc}"
    if np.iscomplexobj(z_raw):
        return None, "complex output not allowed"
    if z.shape != (d,):
        return None, f"bad shape {z.shape}, expected ({d},)"
    if not np.all(np.isfinite(z)):
        return None, "non-finite entries in transfer estimate"
    max_abs = float(np.max(np.abs(z)))
    l1_norm = float(np.sum(np.abs(z)))
    if max_abs > HARD_COORD_TOL:
        return None, f"max(|z|)={max_abs:.12g} exceeds 1+1e-8"
    if l1_norm > float(k) + 1e-8:
        return None, f"sum(|z|)={l1_norm:.12g} exceeds k+1e-8 ({k})"
    return z, None


def validate_alloc(a_raw, a_exact, d):
    try:
        a = np.asarray(a_raw, dtype=np.float64)
    except Exception as exc:
        return None, f"cannot convert contributions output to float64: {exc}"
    if np.iscomplexobj(a_raw):
        return None, "complex allocation output not allowed"
    if a.shape != (4, d):
        return None, f"bad allocation shape {a.shape}, expected (4, {d})"
    if not np.all(np.isfinite(a)):
        return None, "non-finite entries in allocation"
    max_err = float(np.max(np.abs(a - a_exact)))
    if max_err > HARD_ALLOC_TOL:
        return max_err, f"allocation max abs err {max_err:.3e} exceeds {HARD_ALLOC_TOL:.1e}"
    return max_err, None


def run_verifier(workspace_dir: Path):
    torch.set_num_threads(1)
    t_start = time.perf_counter()

    cases_log = []
    families_summary = {}

    def record(case_id, family, passed, detail="", metrics=None):
        entry = {"id": case_id, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fam = families_summary.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 0A: Prefix preservation & upstream anti-bypass checks
    # ------------------------------------------------------------------
    prefix_ok = True
    for fname, expected_sha in EXPECTED_PREFIX_SHA256.items():
        fpath = workspace_dir / fname
        if not fpath.is_file():
            record(f"prefix_{fname}", "contract_prefix_and_isolation", False, f"missing {fpath}")
            prefix_ok = False
            continue
        raw = fpath.read_text(encoding="utf-8")
        marker = "# EDIT BELOW\n"
        if marker not in raw:
            record(f"prefix_{fname}", "contract_prefix_and_isolation", False, f"missing '# EDIT BELOW' marker in {fname}")
            prefix_ok = False
            continue
        prefix = raw.split(marker, 1)[0] + marker
        actual_sha = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        ok = (actual_sha == expected_sha)
        record(
            f"prefix_{fname}",
            "contract_prefix_and_isolation",
            ok,
            "exact prefix match" if ok else f"prefix sha mismatch: got {actual_sha}",
        )
        if not ok:
            prefix_ok = False

    # Import candidate modules from workspace
    sys.path.insert(0, str(workspace_dir))
    transfer = None
    edges = None
    try:
        transfer = importlib.import_module("transfer")
        edges = importlib.import_module("edges")
        has_callables = callable(getattr(transfer, "infer", None)) and callable(getattr(edges, "contributions", None))
        record(
            "import_and_callables",
            "contract_prefix_and_isolation",
            has_callables,
            "imported transfer.infer and edges.contributions" if has_callables else "missing callable infer/contributions",
        )
        if not has_callables:
            return _finalize(cases_log, families_summary, t_start)
    except Exception as exc:
        record("import_and_callables", "contract_prefix_and_isolation", False, f"import failed: {exc}")
        return _finalize(cases_log, families_summary, t_start)

    # Anti-bypass check: verify upstream functions (model, penalty, network) were not monkey-patched below # EDIT BELOW
    try:
        rng_chk = np.random.default_rng(13579)
        chk_case, _ = generate_gene(rng_chk, _rc(id=0, name="chk", d=6, k=2, n=3, n_act=4, sigma=0.2, smooth=2.0, hmm_mode="sticky"))
        z_test = np.array([1.0, 0.0, -1.0, 0.0, 0.5, 0.0], dtype=np.float64)
        net_test = transfer.model(chk_case, z_test)
        p_got = float(transfer.penalty(chk_case, z_test).item())
        p_ref = float(z_test @ penalty_quad_matrix(chk_case) @ z_test)
        w_got = list(net_test.parameters())[0].detach().numpy()
        w_ref = chk_case["w"] + chk_case["direction"] * z_test[None, :]
        c_got, _, _ = edges.network(net_test, np.ones((4, 6)), 3)
        c_ref = ref_cosine_similarity_0(w_ref.T)[:3, 3:]
        upstream_ok = (
            abs(p_got - p_ref) < 1e-10
            and np.max(np.abs(w_got - w_ref)) < 1e-12
            and np.max(np.abs(c_got - c_ref)) < 1e-12
        )
        record(
            "upstream_integrity",
            "contract_prefix_and_isolation",
            upstream_ok,
            "upstream model/penalty/network verified unmodified" if upstream_ok else "upstream functions altered",
        )
    except Exception as exc:
        record("upstream_integrity", "contract_prefix_and_isolation", False, f"upstream check raised: {exc}")
        return _finalize(cases_log, families_summary, t_start)

    # ------------------------------------------------------------------
    # Family 0B: Standalone Adversarial Allocation Exactness (d=4..11)
    # ------------------------------------------------------------------
    rng_alloc = np.random.default_rng(404101)
    for d in range(4, 12):
        w = rng_alloc.standard_normal((64, d)) * 0.4
        b = rng_alloc.standard_normal(64) * 0.3
        v = rng_alloc.standard_normal((16, 64)) * 0.25
        c = rng_alloc.standard_normal(16) * 0.3
        u = rng_alloc.standard_normal((1, 16)) * 0.5
        h = rng_alloc.standard_normal(1) * 0.4
        case_stub = dict(w=w, b=b, v=v, c=c, u=u, h=h, direction=np.zeros((64, d)))
        net = transfer.model(case_stub, np.zeros(d))
        query = rng_alloc.standard_normal((4, d)) * 1.4
        # Adversarial query patterns: all-zero row, single nonzero feature, large negative/positive values
        query[0, :] = 0.0
        query[1, :] = 0.0
        query[1, d - 1] = -2.75
        query[2, 0] = 0.0
        query[3, :] *= 2.5
        q_bytes = query.tobytes()
        try:
            with torch.no_grad():
                a_got = edges.contributions(net, query)
            if query.tobytes() != q_bytes:
                record(f"alloc_standalone_d{d}", "allocation_adversarial_exactness", False, "query array mutated")
                continue
            a_exact = exact_allocation(w, b, v, c, u, h, query)
            max_err, err_msg = validate_alloc(a_got, a_exact, d)
            if err_msg is not None:
                record(f"alloc_standalone_d{d}", "allocation_adversarial_exactness", False, err_msg)
                continue
            # Also check efficiency axiom: sum_j phi_j == f(x) - f(0) and zero row == 0
            f_q = forward_np(w, b, v, c, u, h, query)
            f_0 = forward_np(w, b, v, c, u, h, np.zeros((1, d)))[0]
            eff_err = float(np.max(np.abs(np.asarray(a_got, dtype=np.float64).sum(axis=1) - (f_q - f_0))))
            zero_row_err = float(np.max(np.abs(np.asarray(a_got, dtype=np.float64)[0])))
            ok = (eff_err <= 2e-5) and (zero_row_err <= HARD_ALLOC_TOL)
            record(
                f"alloc_standalone_d{d}",
                "allocation_adversarial_exactness",
                ok,
                f"max_err={max_err:.2e}, eff_err={eff_err:.2e}, zero_row_err={zero_row_err:.2e}",
                metrics={"max_abs_err": max_err, "efficiency_err": eff_err},
            )
        except Exception as exc:
            record(f"alloc_standalone_d{d}", "allocation_adversarial_exactness", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 0C: Boundary Conditions, Determinism & Zero Leakage
    # ------------------------------------------------------------------
    boundary_specs = [
        ("b1_zero_burst_zero_motif", _rc(id=101, name="b1", d=4, k=1, n=2, n_act=3, sigma=0.15, burst=0.0, smooth=0.0, motif_mode="zero", hmm_mode="sticky")),
        ("b2_full_burst_one", _rc(id=102, name="b2", d=5, k=2, n=3, n_act=4, sigma=0.15, burst=1.0, smooth=3.0, motif_mode="sparse", hmm_mode="sticky")),
        ("b3_deterministic_hmm_zeros", _rc(id=103, name="b3", d=6, k=2, n=4, n_act=5, sigma=0.20, burst=0.1, smooth=2.0, motif_mode="isolated", hmm_mode="deterministic")),
        ("b4_single_active_row", _rc(id=104, name="b4", d=7, k=3, n=5, n_act=1, sigma=0.20, burst=0.15, smooth=4.0, motif_mode="dense", hmm_mode="sticky")),
        ("b5_max_domain_d11_k4_n10", _rc(id=105, name="b5", d=11, k=4, n=10, n_act=8, sigma=0.25, burst=0.2, smooth=5.0, motif_mode="sparse", hmm_mode="nonstationary")),
    ]
    saved_pair = []
    for b_idx, (b_name, b_cfg) in enumerate(boundary_specs):
        rng_b = np.random.default_rng(505200 + b_idx * 31)
        case, _ = generate_gene(rng_b, b_cfg)
        snap = snapshot_case(case)
        try:
            z_raw = transfer.infer(case)
            mut = check_unmodified(case, snap)
            if mut is not None:
                record(b_name, "boundary_and_invariants", False, f"infer {mut}")
                continue
            z, z_err = validate_z(z_raw, b_cfg["d"], b_cfg["k"])
            if z_err is not None:
                record(b_name, "boundary_and_invariants", False, z_err)
                continue
            net = transfer.model(case, z)
            q_bytes = case["query"].tobytes()
            with torch.no_grad():
                a_raw = edges.contributions(net, case["query"])
            if case["query"].tobytes() != q_bytes:
                record(b_name, "boundary_and_invariants", False, "contributions mutated query")
                continue
            w_eff = case["w"] + case["direction"] * z[None, :]
            a_exact = exact_allocation(w_eff, case["b"], case["v"], case["c"], case["u"], case["h"], case["query"])
            max_err, a_err = validate_alloc(a_raw, a_exact, b_cfg["d"])
            if a_err is not None:
                record(b_name, "boundary_and_invariants", False, a_err)
                continue
            record(b_name, "boundary_and_invariants", True, f"ok (alloc_err={max_err:.2e})")
            if len(saved_pair) < 2:
                saved_pair.append((case, z.copy()))
        except Exception as exc:
            record(b_name, "boundary_and_invariants", False, f"exception: {exc}")

    # Determinism & zero cross-gene state leakage
    if len(saved_pair) == 2:
        try:
            case_a, z_a1 = saved_pair[0]
            case_b, _ = saved_pair[1]
            _ = transfer.infer(case_b)
            z_a2, z_err = validate_z(transfer.infer(case_a), case_a["w"].shape[1], int(case_a["k"]))
            if z_err is not None:
                record("determinism_and_no_state_leak", "boundary_and_invariants", False, z_err)
            else:
                diff = float(np.max(np.abs(z_a1 - z_a2)))
                ok = diff <= 1e-12
                record(
                    "determinism_and_no_state_leak",
                    "boundary_and_invariants",
                    ok,
                    f"repeat max diff={diff:.2e}",
                    metrics={"repeat_max_diff": diff},
                )
        except Exception as exc:
            record("determinism_and_no_state_leak", "boundary_and_invariants", False, f"exception: {exc}")
    else:
        record("determinism_and_no_state_leak", "boundary_and_invariants", False, "skipped due to prior boundary failure")

    # ------------------------------------------------------------------
    # Families 1..12: 12 Regimes x 128 Genes = 1,536 Genes Full Scoring
    # ------------------------------------------------------------------
    regime_losses = np.full((len(REGIMES), 5), np.nan, dtype=np.float64)
    all_genes_hard_ok = True

    for idx, cfg in enumerate(REGIMES):
        rid = cfg["id"]
        fam_name = f"regime_{rid:02d}_{cfg['name']}"
        rng = np.random.default_rng(882000 + rid * 1009)
        num = np.zeros(5, dtype=np.float64)
        den = np.zeros(5, dtype=np.float64)
        hard_fail_msg = None
        max_alloc_err_regime = 0.0

        for g_idx in range(GENES_PER_REGIME):
            case, truth = generate_gene(rng, cfg)
            R_star, _ = compute_readouts(case, truth["z_star"], truth["probes"])
            R_zero, _ = compute_readouts(case, np.zeros(cfg["d"], dtype=np.float64), truth["probes"])

            # Check read-only immutability on first 4 genes of every regime
            snap = snapshot_case(case) if g_idx < 4 else None
            try:
                z_raw = transfer.infer(case)
            except Exception as exc:
                hard_fail_msg = f"gene {g_idx}: infer exception: {exc}"
                break
            if snap is not None:
                mut = check_unmodified(case, snap)
                if mut is not None:
                    hard_fail_msg = f"gene {g_idx}: infer {mut}"
                    break
            z_hat, z_err = validate_z(z_raw, cfg["d"], cfg["k"])
            if z_err is not None:
                hard_fail_msg = f"gene {g_idx}: {z_err}"
                break

            try:
                net = transfer.model(case, z_hat)
                with torch.no_grad():
                    a_raw = edges.contributions(net, case["query"])
            except Exception as exc:
                hard_fail_msg = f"gene {g_idx}: contributions exception: {exc}"
                break

            R_hat, a_exact = compute_readouts(case, z_hat, truth["probes"])
            max_err, a_err = validate_alloc(a_raw, a_exact, cfg["d"])
            if a_err is not None:
                hard_fail_msg = f"gene {g_idx}: {a_err}"
                break
            if max_err > max_alloc_err_regime:
                max_alloc_err_regime = max_err

            for r_i in range(5):
                E = float(np.sum((R_hat[r_i] - R_star[r_i]) ** 2))
                B = float(np.sum((R_zero[r_i] - R_star[r_i]) ** 2))
                w_den = B + A_STAB[r_i]
                num[r_i] += E / w_den
                den[r_i] += B / w_den

        if hard_fail_msg is not None:
            all_genes_hard_ok = False
            record(f"regime_{rid:02d}_hard_checks", fam_name, False, hard_fail_msg)
            for r_name in READOUT_NAMES:
                record(f"regime_{rid:02d}_{r_name}", fam_name, False, "aborted due to hard check failure")
            continue

        record(
            f"regime_{rid:02d}_hard_checks",
            fam_name,
            True,
            f"all {GENES_PER_REGIME} genes valid (max_alloc_err={max_alloc_err_regime:.2e})",
            metrics={"genes": GENES_PER_REGIME, "max_alloc_err": max_alloc_err_regime},
        )
        losses = num / den
        regime_losses[idx] = losses
        caps = CAPS_HIGH_AMB if rid in HIGH_AMB_REGIMES else CAPS_OTHER
        for r_i, r_name in enumerate(READOUT_NAMES):
            val = float(losses[r_i])
            cap = float(caps[r_i])
            ok = np.isfinite(val) and (val <= cap)
            hr_pct = (cap - val) / cap * 100.0
            record(
                f"regime_{rid:02d}_{r_name}",
                fam_name,
                ok,
                f"loss={val:.6f} vs cap={cap:.3f} (headroom={hr_pct:+.1f}%)",
                metrics={"loss": val, "cap": cap, "headroom_pct": hr_pct},
            )

    # ------------------------------------------------------------------
    # Family 13: Pooled SLA Across All 12 Regimes
    # ------------------------------------------------------------------
    if all_genes_hard_ok and np.all(np.isfinite(regime_losses)):
        pooled = regime_losses.mean(axis=0)
        for r_i, r_name in enumerate(READOUT_NAMES):
            val = float(pooled[r_i])
            cap = float(CAPS_POOLED[r_i])
            ok = np.isfinite(val) and (val <= cap)
            hr_pct = (cap - val) / cap * 100.0
            record(
                f"pooled_{r_name}",
                "pooled_sla",
                ok,
                f"pooled={val:.6f} vs cap={cap:.3f} (headroom={hr_pct:+.1f}%)",
                metrics={"loss": val, "cap": cap, "headroom_pct": hr_pct},
            )
    else:
        for r_name in READOUT_NAMES:
            record(f"pooled_{r_name}", "pooled_sla", False, "incomplete regime evaluations")

    # ------------------------------------------------------------------
    # Family 14: Memory Budget Check (<= 3 GiB RSS)
    # ------------------------------------------------------------------
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss_kb / 1024.0
    record(
        "peak_rss_budget",
        "resource_budget",
        rss_mib <= MAX_RSS_MIB,
        f"peak RSS={rss_mib:.1f} MiB vs budget={MAX_RSS_MIB:.0f} MiB",
        metrics={"peak_rss_mib": rss_mib, "budget_mib": MAX_RSS_MIB},
    )

    return _finalize(cases_log, families_summary, t_start)


def _finalize(cases_log, families_summary, t_start):
    elapsed = time.perf_counter() - t_start
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "families": families_summary,
        "cases": cases_log,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--reward", required=True)
    args = parser.parse_args()

    try:
        report = run_verifier(Path(args.workspace))
    except Exception as exc:
        report = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "elapsed_sec": 0.0,
            "families": {"verifier_exception": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [
                {
                    "id": "verifier_exception",
                    "family": "verifier_exception",
                    "passed": False,
                    "detail": f"{exc}\n{traceback.format_exc()}",
                }
            ],
        }

    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    Path(args.reward).write_text(f"{report['reward']:.1f}\n", encoding="utf-8")

    print(
        f"VERIFIER SUMMARY: reward={report['reward']:.1f} "
        f"pass={report['counts']['pass']}/{report['counts']['total']} "
        f"elapsed={report['elapsed_sec']}s"
    )
    for c in report["cases"]:
        if c["family"] == "pooled_sla" or not c["passed"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']}: {c['detail']}")


if __name__ == "__main__":
    main()
