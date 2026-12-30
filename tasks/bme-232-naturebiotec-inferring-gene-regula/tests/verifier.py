#!/usr/bin/env python3
"""Independent hidden verifier for causal transfer and signed edge attribution."""
import ast
import hashlib
import itertools
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback

T_START = time.perf_counter()

import numpy as np
import torch

# Contract: worker persists with one PyTorch thread.
torch.set_num_threads(1)

WORKSPACE = pathlib.Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
LOG_DIR = pathlib.Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_PREFIXES = {
    "transfer.py": (2008, "76b5b205db467a74bb72375e5fddcc0202475f783399eb4998f5e759aabb8751"),
    "edges.py": (526, "c3a7ed70f7f1151b92f0de548d335dec82470f7427a717a8d55558ebafe53b45"),
}

FORBIDDEN_IMPORTS = {
    "subprocess", "socket", "urllib", "http", "requests", "ftplib", "smtplib",
    "ssl", "inspect", "ctypes", "multiprocessing", "concurrent",
}
FORBIDDEN_ATTRS = {
    "system", "popen", "spawn", "fork", "execv", "execve", "_getframe", "open",
}

PERMS = np.array([
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
], dtype=np.int64)

LIMITS = np.array([
    [0.516, 0.547, 0.482, 0.500, 0.500],  # Regime 1
    [0.512, 0.538, 0.461, 0.505, 0.498],  # Regime 2
    [0.382, 0.411, 0.359, 0.353, 0.366],  # Regime 3
    [0.390, 0.418, 0.378, 0.389, 0.393],  # Regime 4
    [0.440, 0.468, 0.410, 0.427, 0.429],  # Pooled
], dtype=np.float64)

READOUT_NAMES = ("transfer", "binding", "tf", "re", "expression")
STABILIZERS = np.array([1.0, 0.05, 0.16, 0.16, 0.5], dtype=np.float64)

REGIME_CFGS = [
    # Regime 1: High outlet carryover + very strong correlated delayed echo + bursty noise + alternate retention
    dict(
        family="F5_regime1_carryover_echo_burst",
        seed=810011,
        n_streams=1280,
        d=4, k=1, n_list=[5, 5, 5, 5, 5, 5],
        noise_std=0.68, w_std=0.20, dir_std=0.68,
        ret_a_lo=0.45, ret_a_hi=0.75, ret_b_lo=0.72, ret_b_hi=0.92,
        alt_a_lo=0.05, alt_a_hi=0.35, alt_b_lo=0.15, alt_b_hi=0.45,
        burst=0.32, scale_lo=0.70, scale_hi=1.15, rho_abs_lo=0.96, rho_abs_hi=0.992,
        drop_lo=0.30, drop_hi=0.50, load_std=1.3, scat_lo=0.18, scat_hi=0.36,
        drive_std=3.0, shift_std=1.10, tap_shift_std=1.10, keep_lo=0.88, keep_hi=0.98, reg_stay=0.84,
    ),
    # Regime 2: Odd d=5 + heavy RE dropout + persistent polarity shifts + strong binding-driven exposure
    dict(
        family="F6_regime2_registration_polarity_exposure",
        seed=810022,
        n_streams=1280,
        d=5, k=1, n_list=[5, 5, 5, 5, 5, 5],
        noise_std=0.59, w_std=0.20, dir_std=0.68,
        ret_a_lo=0.35, ret_a_hi=0.65, ret_b_lo=0.55, ret_b_hi=0.85,
        alt_a_lo=0.55, alt_a_hi=0.85, alt_b_lo=0.15, alt_b_hi=0.45,
        burst=0.25, scale_lo=0.70, scale_hi=1.15, rho_abs_lo=0.96, rho_abs_hi=0.992,
        drop_lo=0.35, drop_hi=0.55, load_std=1.4, scat_lo=0.16, scat_hi=0.32,
        drive_std=3.4, shift_std=1.25, tap_shift_std=1.25, keep_lo=0.90, keep_hi=0.98, reg_stay=0.86,
    ),
    # Regime 3: Strong EWC+motif Laplacian prior + signed block permutations + sharp echo cancellation
    dict(
        family="F7_regime3_prior_reassignment_sharp_echo",
        seed=810033,
        n_streams=1280,
        d=4, k=1, n_list=[5, 5, 5, 5, 5, 5],
        noise_std=0.52, w_std=0.20, dir_std=0.68,
        prec_lo=0.4, prec_hi=2.4, smooth_lo=0.8, smooth_hi=2.6,
        ret_a_lo=0.35, ret_a_hi=0.68, ret_b_lo=0.58, ret_b_hi=0.86,
        alt_a_lo=0.10, alt_a_hi=0.40, alt_b_lo=0.15, alt_b_hi=0.45,
        burst=0.28, scale_lo=0.70, scale_hi=1.15, rho_abs_lo=0.96, rho_abs_hi=0.992,
        drop_lo=0.30, drop_hi=0.50, load_std=1.3, scat_lo=0.18, scat_hi=0.35,
        drive_std=3.2, shift_std=1.15, tap_shift_std=1.15, keep_lo=0.88, keep_hi=0.98, reg_stay=0.84,
    ),
    # Regime 4: Cross-release pending start (n=2 at epoch 0) + coupled multi-mechanism stress
    dict(
        family="F8_regime4_coupled_multimechanism_and_pooled",
        seed=810044,
        n_streams=1280,
        d=5, k=1, n_list=[2, 5, 5, 5, 5, 5],
        noise_std=0.37, w_std=0.20, dir_std=0.68, nz_min=4, nz_max=8,
        ret_a_lo=0.45, ret_a_hi=0.75, ret_b_lo=0.65, ret_b_hi=0.90,
        alt_a_lo=0.10, alt_a_hi=0.40, alt_b_lo=0.15, alt_b_hi=0.45,
        burst=0.28, scale_lo=0.70, scale_hi=1.15, rho_abs_lo=0.96, rho_abs_hi=0.992,
        drop_lo=0.30, drop_hi=0.50, load_std=1.3, scat_lo=0.16, scat_hi=0.34,
        drive_std=3.2, shift_std=1.15, tap_shift_std=1.15, keep_lo=0.88, keep_hi=0.98, reg_stay=0.84,
    ),
]

_SHAPLEY_CACHE = {}
_PROGS_CACHE = {}


def _shapley_tables(d):
    if d not in _SHAPLEY_CACHE:
        n_sub = 1 << d
        bits = ((np.arange(n_sub, dtype=np.int64)[:, None] >> np.arange(d, dtype=np.int64)[None, :]) & 1)
        sizes = bits.sum(axis=1)
        fact = [math.factorial(i) for i in range(d + 1)]
        w_add = np.array([fact[s] * fact[d - s - 1] / fact[d] for s in range(d)], dtype=np.float64)
        idx0, idx1, wts = [], [], []
        for j in range(d):
            m0 = np.where(bits[:, j] == 0)[0]
            idx0.append(m0)
            idx1.append(m0 | (1 << j))
            wts.append(w_add[sizes[m0]])
        _SHAPLEY_CACHE[d] = (bits.astype(np.float64), idx0, idx1, wts)
    return _SHAPLEY_CACHE[d]


def exact_shapley_np(w, b, v, c, u, h, query):
    """Independent reference exact Shapley attribution for ReLU Net."""
    Q, d = query.shape
    bits, idx0, idx1, wts = _shapley_tables(d)
    X = (query[:, None, :] * bits[None, :, :]).reshape(-1, d)
    h1 = np.maximum(0.0, X @ w.T + b)
    h2 = np.maximum(0.0, h1 @ v.T + c)
    out = (h2 @ u.T + h).reshape(Q, -1)
    phi = np.empty((Q, d), dtype=np.float64)
    for j in range(d):
        phi[:, j] = (out[:, idx1[j]] - out[:, idx0[j]]) @ wts[j]
    f_x = out[:, -1]
    f_0 = out[:, 0]
    return phi, f_x - f_0


def enumerate_programs(d, k):
    key = (d, k)
    if key not in _PROGS_CACHE:
        progs = []
        for cols in itertools.combinations(range(d), k):
            for signs in itertools.product((-1.0, 1.0), repeat=k):
                z = np.zeros(d, dtype=np.float64)
                for c_i, s_i in zip(cols, signs):
                    z[c_i] = s_i
                progs.append(z)
        arr = np.array(progs, dtype=np.float64)
        pmap = {tuple(p.tolist()): idx for idx, p in enumerate(arr)}
        _PROGS_CACHE[key] = (arr, pmap)
    return _PROGS_CACHE[key]


def ref_graph_laplacian(motif):
    r, t = motif.shape
    d = t + r
    A = np.zeros((d, d), dtype=np.float64)
    A[:t, t:] = motif.T
    A[t:, :t] = motif
    deg = A.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(deg + 1e-12)
    return (np.diag(deg) - A) * (inv_sqrt[:, None] * inv_sqrt[None, :])


def ref_penalty_all(fixed, progs):
    direction = fixed["direction"]
    precision = fixed["precision"]
    L = ref_graph_laplacian(fixed["motif"])
    smooth = float(fixed["smooth"])
    diag_ewc = (precision * (direction ** 2)).sum(axis=0)
    G = (direction.T @ direction) * L
    Q = np.diag(diag_ewc) + smooth * G
    return np.einsum("mi,ij,mj->m", progs, Q, progs)


def ref_penalty_single(fixed, z):
    D = fixed["direction"] * z
    ewc = float(np.sum(fixed["precision"] * (D ** 2)))
    L = ref_graph_laplacian(fixed["motif"])
    graph_term = float(np.trace(D @ L @ D.T))
    return ewc + float(fixed["smooth"]) * graph_term


def ref_binding(w, direction, z, t):
    W = w + direction * z
    norms = np.sqrt((W ** 2).sum(axis=0))
    A = W / (norms + norms.mean() / 1e6)
    return (A.T @ A)[:t, t:]


def eval_net_batch(w, b, v, c, u, h, direction, progs, X):
    base_pre = X @ w.T + b
    nz_rows = np.where(np.any(direction != 0.0, axis=1))[0]
    if len(nz_rows) == 0:
        h1 = np.maximum(0.0, base_pre)
        h2 = np.maximum(0.0, h1 @ v.T + c)
        out = (h2 @ u.T + h)[:, 0]
        return np.broadcast_to(out[None, :], (len(progs), len(X))).copy()
    base_h1 = np.maximum(0.0, base_pre)
    base_h2_pre = base_h1 @ v.T + c
    v_nz = v[:, nz_rows]
    base_h2_pre_rest = base_h2_pre - base_h1[:, nz_rows] @ v_nz.T
    dir_nz = direction[nz_rows]
    M, N, R = len(progs), len(X), len(nz_rows)
    WD = (progs[:, None, :] * dir_nz[None, :, :]).reshape(M * R, -1)
    delta = (WD @ X.T).reshape(M, R, N).transpose(0, 2, 1)
    h1_nz = np.maximum(0.0, base_pre[None, :, nz_rows] + delta)
    h2_pre = base_h2_pre_rest[None, :, :] + h1_nz @ v_nz.T
    return (np.maximum(0.0, h2_pre) @ u.T + h)[..., 0]


def random_signed_perm(rng, t, r):
    d = t + r
    P = np.zeros((d, d), dtype=np.float64)
    pt = rng.permutation(t)
    st = rng.choice([-1.0, 1.0], size=t)
    for i in range(t):
        P[i, pt[i]] = st[i]
    pr = rng.permutation(r)
    sr = rng.choice([-1.0, 1.0], size=r)
    for j in range(r):
        P[t + j, t + pr[j]] = sr[j]
    return P


def generate_stream(rng, cfg):
    d = cfg["d"]
    t = d // 2
    r = d - t
    k = cfg["k"]
    n_list = cfg["n_list"]
    if isinstance(n_list, int):
        n_list = [n_list] * 6

    w = rng.normal(0.0, cfg.get("w_std", 0.38), size=(64, d))
    b = rng.normal(0.0, 0.12, size=(64,))
    v = rng.normal(0.0, 0.25, size=(16, 64))
    c = rng.normal(0.0, 0.08, size=(16,))
    u = rng.normal(0.0, 0.45, size=(1, 16))
    h = rng.normal(0.0, 0.05, size=(1,))

    n_nz = int(rng.integers(cfg.get("nz_min", 4), cfg.get("nz_max", 8) + 1))
    nz_idx = rng.choice(64, size=n_nz, replace=False)
    direction = np.zeros((64, d), dtype=np.float64)
    direction[nz_idx] = rng.normal(0.0, cfg.get("dir_std", 0.68), size=(n_nz, d))

    precision = rng.uniform(cfg.get("prec_lo", 0.2), cfg.get("prec_hi", 1.8), size=(64, d))
    if cfg.get("zero_motif", False):
        motif = np.zeros((r, t), dtype=np.float64)
    else:
        motif = rng.uniform(0.0, 1.0, size=(r, t)) * (rng.random((r, t)) < cfg.get("motif_density", 0.75))
    smooth = float(cfg["smooth_exact"]) if "smooth_exact" in cfg else float(rng.uniform(cfg.get("smooth_lo", 0.2), cfg.get("smooth_hi", 1.8)))

    load = rng.normal(0.0, cfg.get("load_std", 1.3), size=(t, r))
    scatter = rng.uniform(cfg.get("scat_lo", 0.18), cfg.get("scat_hi", 0.36), size=(r,))

    fixed = dict(
        w=w, b=b, v=v, c=c, u=u, h=h,
        direction=direction, precision=precision, motif=motif,
        smooth=smooth, k=np.array(k, dtype=np.int64),
        load=load, scatter=scatter,
    )

    if cfg.get("random_pure_draw", False):
        # Fast draw for huge (d=11, k=4) boundary cases without full M^2 prior scan
        def draw_pure():
            z = np.zeros(d, dtype=np.float64)
            cols = rng.choice(d, size=k, replace=False)
            z[cols] = rng.choice([-1.0, 1.0], size=k)
            return z
        Z = [draw_pure(), draw_pure()]
    else:
        progs, _ = enumerate_programs(d, k)
        M = len(progs)
        pen = ref_penalty_all(fixed, progs)
        log_p0 = -0.5 * pen
        log_p0 -= log_p0.max()
        p0 = np.exp(log_p0)
        p0 /= p0.sum()
        Z = [progs[int(rng.choice(M, p=p0))], progs[int(rng.choice(M, p=p0))]]

    m_hist = [0, 0]
    H = np.zeros(6, dtype=np.float64)
    O = np.zeros(6, dtype=np.float64)
    H[0] = 1.0
    O[0] = 1.0

    A_history = []
    global_j = 0
    prev_reg = None
    prev_S = None
    releases = []

    for epoch in range(6):
        n = n_list[epoch]
        source = epoch % 2
        P1 = random_signed_perm(rng, t, r)
        P2 = P1.copy() if cfg.get("duplicate_programs", False) else random_signed_perm(rng, t, r)
        programs = np.stack([np.eye(d, dtype=np.float64), P1, P2], axis=0)
        bias = rng.normal(0.0, cfg.get("bias_std", 1.2), size=(3, 3))
        drive = rng.normal(0.0, cfg.get("drive_std", 3.0), size=(3, t, r))

        if "retain_exact" in cfg:
            retain = np.full((n, 2), cfg["retain_exact"], dtype=np.float64)
            alternate = np.full((2, n, 2), cfg.get("alt_exact", cfg["retain_exact"]), dtype=np.float64)
        else:
            a0 = rng.uniform(cfg["ret_a_lo"], cfg["ret_a_hi"], size=(n,))
            b0 = rng.uniform(cfg["ret_b_lo"], cfg["ret_b_hi"], size=(n,))
            retain = np.stack([a0, b0], axis=1)
            alt_a = rng.uniform(cfg["alt_a_lo"], cfg["alt_a_hi"], size=(2, n))
            alt_b = rng.uniform(cfg["alt_b_lo"], cfg["alt_b_hi"], size=(2, n))
            alternate = np.stack([alt_a, alt_b], axis=2)

        if epoch >= 2:
            z_ret = Z[epoch - 2]
            B_ret = ref_binding(w, direction, z_ret, t)
            logits = bias[m_hist[epoch - 1]] + np.einsum("jab,ab->j", drive, B_ret)
            logits -= logits.max()
            pm = np.exp(logits)
            pm /= pm.sum()
            m_e = int(rng.choice(3, p=pm))
            m_hist.append(m_e)
            Z.append(programs[m_e] @ z_ret)

        if cfg.get("deterministic_reg", False):
            start = np.zeros(6, dtype=np.float64)
            start[int(rng.integers(0, 6))] = 1.0
            bridge = np.eye(6, dtype=np.float64)[rng.permutation(6)]
            move = np.stack([np.eye(6, dtype=np.float64)[rng.permutation(6)] for _ in range(n - 1)], axis=0)
        else:
            start = rng.dirichlet(np.full(6, cfg.get("start_alpha", 1.0)))
            stay_p = cfg.get("reg_stay", 0.82)
            bridge = np.full((6, 6), (1.0 - stay_p) / 5.0)
            np.fill_diagonal(bridge, stay_p)
            move = np.zeros((n - 1, 6, 6), dtype=np.float64)
            for g in range(n - 1):
                sp = rng.uniform(max(0.20, stay_p - 0.10), min(0.96, stay_p + 0.10))
                mat = np.full((6, 6), (1.0 - sp) / 5.0)
                np.fill_diagonal(mat, sp)
                move[g] = mat

        if "keep_exact" in cfg:
            keep = np.full(n, cfg["keep_exact"], dtype=np.float64)
        else:
            keep = rng.uniform(cfg.get("keep_lo", 0.88), cfg.get("keep_hi", 0.98), size=(n,))
        shift = rng.normal(0.0, cfg.get("shift_std", 1.05), size=(n, 3))
        tap_shift = rng.normal(0.0, cfg.get("tap_shift_std", 1.05), size=(n, 3))

        cov = np.zeros((n, 3, 3), dtype=np.float64)
        sigma = cfg["noise_std"]
        for g in range(n):
            L_c = rng.normal(0.0, 0.35, size=(3, 3))
            C = L_c @ L_c.T + np.eye(3)
            C = C / np.mean(np.diag(C)) * (sigma ** 2)
            cov[g] = C
        burst = np.array(cfg.get("burst", 0.25), dtype=np.float64)
        scale = rng.uniform(cfg.get("scale_lo", 0.45), cfg.get("scale_hi", 0.85), size=(n,))
        signs_r = rng.choice([-1.0, 1.0], size=(n,))
        rho = signs_r * rng.uniform(cfg.get("rho_abs_lo", 0.91), cfg.get("rho_abs_hi", 0.97), size=(n,))

        drop_p = float(cfg["drop_exact"]) if "drop_exact" in cfg else float(rng.uniform(cfg.get("drop_lo", 0.30), cfg.get("drop_hi", 0.50)))
        A_tf = rng.normal(0.0, 0.5, size=(t, t)) + np.eye(t)
        tf_raw = rng.normal(0.0, 1.0, size=(n, 3, t)) @ A_tf.T
        tf_raw /= (np.std(tf_raw, axis=(0, 1), keepdims=True) + 1e-6)
        re_paired = tf_raw @ load + rng.normal(0.0, 1.0, size=(n, 3, r)) * scatter
        re_paired[rng.random((n, 3, r)) < drop_p] = 0.0

        re_rec = np.zeros_like(re_paired)
        y = np.zeros((n, 3), dtype=np.float64)
        echo = np.zeros((n, 3), dtype=np.float64)

        m_e = m_hist[epoch]
        for g in range(n):
            if global_j == 0:
                reg = int(rng.choice(6, p=start))
                S = 1.0 if rng.random() < 0.5 else -1.0
            else:
                trans = bridge[prev_reg] if g == 0 else move[g - 1, prev_reg]
                reg = int(rng.choice(6, p=trans))
                if reg != prev_reg:
                    S = 1.0 if rng.random() < 0.5 else -1.0
                else:
                    S = prev_S if rng.random() < keep[g] else -prev_S
            prev_reg = reg
            prev_S = S

            perm = PERMS[reg]
            for s_idx in range(3):
                re_rec[g, perm[s_idx]] = re_paired[g, s_idx]

            if m_e == 0:
                a_g, b_g = retain[g, 0], retain[g, 1]
            else:
                a_g, b_g = alternate[m_e - 1, g, 0], alternate[m_e - 1, g, 1]
            H = a_g * H
            H[epoch] += (1.0 - a_g)
            O = b_g * O + (1.0 - b_g) * H

            X_g = np.concatenate([tf_raw[g], re_paired[g]], axis=1)
            uniq_z = np.array(Z[:epoch + 1])
            F_all = eval_net_batch(w, b, v, c, u, h, direction, uniq_z, X_g)
            mu_y = (O[:epoch + 1, None] * F_all).sum(axis=0) + S * shift[g]
            mu_A = (H[:epoch + 1, None] * F_all).sum(axis=0) + S * tap_shift[g]

            q_mult = 16.0 if rng.random() < float(burst) else 1.0
            L_chol = np.linalg.cholesky(q_mult * cov[g])
            U = L_chol @ rng.normal(size=3)
            V = L_chol @ rng.normal(size=3)
            y[g] = mu_y + U
            A_g = mu_A + scale[g] * (rho[g] * U + math.sqrt(1.0 - rho[g] ** 2) * V)
            A_history.append(A_g)
            echo[g] = A_history[global_j - 2] if global_j >= 2 else 0.0
            global_j += 1

        if cfg.get("extreme_obs", False):
            y = y + rng.choice([-40.0, 40.0], size=y.shape)
            if epoch > 0:
                echo = echo + rng.choice([-40.0, 40.0], size=echo.shape)

        drop_eval = float(cfg["drop_exact"]) if "drop_exact" in cfg else float(rng.uniform(cfg.get("drop_lo", 0.30), cfg.get("drop_hi", 0.50)))
        tf_ev = rng.normal(0.0, 1.0, size=(24, t)) @ A_tf.T
        tf_ev /= (np.std(tf_ev, axis=0, keepdims=True) + 1e-6)
        re_ev = tf_ev @ load + rng.normal(0.0, 1.0, size=(24, r)) * scatter
        re_ev[rng.random((24, r)) < drop_eval] = 0.0
        X_ev = np.concatenate([tf_ev, re_ev], axis=1)
        query = X_ev[:4].copy()
        probes = X_ev[4:].copy()

        pkt = dict(fixed)
        pkt.update(dict(
            epoch=epoch, source=source,
            tf=tf_raw, re=re_rec, y=y,
            retain=retain, start=start, bridge=bridge, move=move,
            keep=keep, shift=shift, cov=cov, burst=burst,
            programs=programs, bias=bias, drive=drive, alternate=alternate,
            tap_shift=tap_shift, scale=scale, rho=rho, echo=echo,
            query=query,
        ))
        releases.append((pkt, Z[epoch].copy(), probes))
    return releases


def copy_packet(pkt, state):
    out = {}
    for key, val in pkt.items():
        if isinstance(val, np.ndarray):
            out[key] = val.copy()
        else:
            out[key] = val
    out["state"] = state
    return out


def validate_z(z_raw, d, k):
    arr = np.asarray(z_raw)
    if np.iscomplexobj(arr):
        return None, f"complex output dtype={arr.dtype}"
    if arr.shape != (d,):
        return None, f"invalid shape {arr.shape}, expected ({d},)"
    try:
        z = np.asarray(arr, dtype=np.float64)
    except Exception as exc:
        return None, f"float64 conversion failed: {exc}"
    if not np.all(np.isfinite(z)):
        return None, "non-finite entries in z"
    max_abs = float(np.max(np.abs(z)))
    l1_norm = float(np.sum(np.abs(z)))
    if max_abs > 1.0 + 1e-8:
        return None, f"max|z|={max_abs:.6e} > 1 + 1e-8"
    if l1_norm > float(k) + 1e-8:
        return None, f"||z||_1={l1_norm:.6e} > k={k} + 1e-8"
    return z, None


def validate_contributions(edges_mod, net, query, ref_phi=None, ref_diff=None):
    q_copy = query.copy()
    d = query.shape[1]
    if ref_phi is None or ref_diff is None:
        w = net.fc1.weight.detach().cpu().numpy().copy()
        b = net.fc1.bias.detach().cpu().numpy().copy()
        v = net.fc2.weight.detach().cpu().numpy().copy()
        c = net.fc2.bias.detach().cpu().numpy().copy()
        u = net.fc3.weight.detach().cpu().numpy().copy()
        h = net.fc3.bias.detach().cpu().numpy().copy()
        ref_phi, ref_diff = exact_shapley_np(w, b, v, c, u, h, q_copy)
    with torch.no_grad():
        raw = edges_mod.contributions(net, q_copy)
    arr = np.asarray(raw)
    if np.iscomplexobj(arr):
        return f"complex contributions dtype={arr.dtype}", 0.0, 0.0
    if arr.shape != (4, d):
        return f"invalid contributions shape {arr.shape}, expected (4, {d})", 0.0, 0.0
    try:
        vals = np.asarray(arr, dtype=np.float64)
    except Exception as exc:
        return f"contributions float64 conversion failed: {exc}", 0.0, 0.0
    if not np.all(np.isfinite(vals)):
        return "non-finite entries in contributions", 0.0, 0.0
    if not np.array_equal(q_copy, query):
        return "contributions mutated input query array", 0.0, 0.0
    max_elem = float(np.max(np.abs(vals - ref_phi)))
    max_sum = float(np.max(np.abs(vals.sum(axis=1) - ref_diff)))
    if max_elem > 2e-6:
        return f"max elementwise Shapley error {max_elem:.3e} > 2e-6", max_elem, max_sum
    if max_sum > 2e-5:
        return f"max row-sum efficiency error {max_sum:.3e} > 2e-5", max_elem, max_sum
    return None, max_elem, max_sum


def peak_rss_mib():
    # Prefer VmHWM from /proc/self/status on Linux; fallback to ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def main():
    cases = []
    families = {}
    metrics = {}

    def record(family, name, passed, detail=""):
        cases.append({"family": family, "name": name, "pass": bool(passed), "detail": str(detail)})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Integrity, Static Audit, Supplied Functions, Anti-Bypass
    # ------------------------------------------------------------------
    fam1 = "F1_integrity_and_antibypass"
    prefix_ok = True
    for fname, (plen, phash) in EXPECTED_PREFIXES.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record(fam1, f"prefix_{fname}", False, f"missing {fpath}")
            prefix_ok = False
            continue
        raw_txt = fpath.read_text(encoding="utf-8")
        marker = "# EDIT BELOW"
        if marker not in raw_txt:
            record(fam1, f"prefix_{fname}", False, "missing # EDIT BELOW marker")
            prefix_ok = False
            continue
        idx = raw_txt.index(marker) + len(marker)
        pref = raw_txt[:idx]
        got_hash = hashlib.sha256(pref.encode("utf-8")).hexdigest()
        ok = (len(pref) == plen and got_hash == phash)
        record(fam1, f"prefix_{fname}", ok, "exact prefix match" if ok else f"prefix modified (len={len(pref)} hash={got_hash[:12]})")
        prefix_ok = prefix_ok and ok

    # Static AST audit on submission modules
    for fname in ("transfer.py", "edges.py"):
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record(fam1, f"static_audit_{fname}", False, "file missing")
            continue
        try:
            src = fpath.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=fname)
            violations = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in FORBIDDEN_IMPORTS:
                            violations.append(f"import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        top = node.module.split(".")[0]
                        if top in FORBIDDEN_IMPORTS:
                            violations.append(f"from {node.module}")
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in ("open", "eval", "exec", "__import__"):
                        violations.append(f"call {node.func.id}()")
                    elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTRS:
                        violations.append(f"call .{node.func.attr}()")
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for bad_s in ("/tests", "/logs/verifier", "verifier.py"):
                        if bad_s in node.value:
                            violations.append(f"string {bad_s}")
            record(fam1, f"static_audit_{fname}", len(violations) == 0,
                   "clean" if not violations else "; ".join(violations[:5]))
        except Exception as exc:
            record(fam1, f"static_audit_{fname}", False, f"parse error: {exc}")

    # Import submission modules
    sys.path.insert(0, str(WORKSPACE))
    transfer_mod = None
    edges_mod = None
    try:
        import transfer as transfer_mod
        import edges as edges_mod
        record(fam1, "import_modules", True, "imported transfer and edges")
    except Exception as exc:
        record(fam1, "import_modules", False, f"import failed: {exc}")
        finalize(cases, families, metrics)
        return

    # Verify supplied functions match independent reference
    try:
        rng_f1 = np.random.default_rng(11001)
        max_w_err = 0.0
        max_b_err = 0.0
        max_p_err = 0.0
        for d_chk in (4, 5, 7, 11):
            t_c = d_chk // 2
            r_c = d_chk - t_c
            fixed = dict(
                w=rng_f1.normal(0.0, 0.3, size=(64, d_chk)),
                b=rng_f1.normal(0.0, 0.1, size=(64,)),
                v=rng_f1.normal(0.0, 0.2, size=(16, 64)),
                c=rng_f1.normal(0.0, 0.1, size=(16,)),
                u=rng_f1.normal(0.0, 0.3, size=(1, 16)),
                h=rng_f1.normal(0.0, 0.05, size=(1,)),
                direction=np.vstack([rng_f1.normal(0.0, 0.5, size=(5, d_chk)), np.zeros((59, d_chk))]),
                precision=rng_f1.uniform(0.1, 2.0, size=(64, d_chk)),
                motif=rng_f1.uniform(0.0, 1.0, size=(r_c, t_c)) * (rng_f1.random((r_c, t_c)) < 0.5),
                smooth=0.0 if d_chk == 7 else 1.35,
            )
            if d_chk == 5:
                fixed["motif"][0, :] = 0.0  # isolated RE node
                fixed["motif"][:, 0] = 0.0  # isolated TF node
            z_c = rng_f1.uniform(-0.5, 0.5, size=(d_chk,))
            net_c = transfer_mod.model(fixed, z_c)
            w_got = net_c.fc1.weight.detach().cpu().numpy()
            w_ref = fixed["w"] + fixed["direction"] * z_c
            max_w_err = max(max_w_err, float(np.max(np.abs(w_got - w_ref))))
            b_got, _, _ = edges_mod.network(net_c, np.zeros((4, d_chk)), t_c)
            b_ref = ref_binding(fixed["w"], fixed["direction"], z_c, t_c)
            max_b_err = max(max_b_err, float(np.max(np.abs(b_got - b_ref))))
            p_got = float(transfer_mod.penalty(fixed, z_c).detach().item())
            p_ref = ref_penalty_single(fixed, z_c)
            max_p_err = max(max_p_err, abs(p_got - p_ref))
        ok_sup = (max_w_err < 1e-12 and max_b_err < 1e-12 and max_p_err < 1e-10)
        record(fam1, "supplied_functions_exact", ok_sup,
               f"w_err={max_w_err:.2e}, bind_err={max_b_err:.2e}, pen_err={max_p_err:.2e}")
    except Exception as exc:
        record(fam1, "supplied_functions_exact", False, f"exception: {exc}")

    # Anti-bypass: verify transfer.infer genuinely uses observation law & network parameters
    try:
        # Anti-bypass: verify transfer.infer genuinely uses observation law & network parameters
        rng_ab = np.random.default_rng(11002)
        ab_cfg = dict(REGIME_CFGS[0])
        ab_cfg["noise_std"] = 0.03
        ab_cfg["n_list"] = [3, 3, 3, 3, 3, 3]
        rel_ab = generate_stream(rng_ab, ab_cfg)
        pkt0 = rel_ab[0][0]
        z0_a, err_a = validate_z(transfer_mod.infer(copy_packet(pkt0, {})), 4, 1)
        # Flip direction sign -> optimal transfer flips sign
        pkt_flip = copy_packet(pkt0, {})
        pkt_flip["direction"] = -pkt_flip["direction"]
        z0_b, err_b = validate_z(transfer_mod.infer(pkt_flip), 4, 1)
        # Re-synthesize (y, echo) from an alternate pure program z_alt != z_true
        z_true0 = rel_ab[0][1]
        z_alt = -z_true0
        pkt_alt = copy_packet(pkt0, {})
        t_ab = 2
        A_hist_alt = []
        for g_ab in range(pkt_alt["tf"].shape[0]):
            X_ab = np.concatenate([pkt_alt["tf"][g_ab], pkt_alt["re"][g_ab]], axis=1)
            f_alt = eval_net_batch(
                pkt_alt["w"], pkt_alt["b"], pkt_alt["v"], pkt_alt["c"], pkt_alt["u"], pkt_alt["h"],
                pkt_alt["direction"], z_alt[None, :], X_ab
            )[0]
            pkt_alt["y"][g_ab] = f_alt + pkt_alt["shift"][g_ab]
            A_hist_alt.append(f_alt + pkt_alt["tap_shift"][g_ab])
            pkt_alt["echo"][g_ab] = A_hist_alt[g_ab - 2] if g_ab >= 2 else 0.0
        pkt_alt["start"] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        pkt_alt["move"] = np.tile(np.eye(6), (pkt_alt["tf"].shape[0] - 1, 1, 1))
        pkt_alt["keep"] = np.ones(pkt_alt["tf"].shape[0])
        z0_c, err_c = validate_z(transfer_mod.infer(pkt_alt), 4, 1)
        if err_a or err_b or err_c:
            record(fam1, "antibypass_infer_sensitivity", False, f"invalid z: {err_a or err_b or err_c}")
        else:
            diff_dir = float(np.linalg.norm(z0_a - z0_b))
            diff_obs = float(np.linalg.norm(z0_a - z0_c))
            ok_ab = (float(np.linalg.norm(z0_a)) > 1e-3 and diff_dir > 0.2 and diff_obs > 0.2)
            record(fam1, "antibypass_infer_sensitivity", ok_ab,
                   f"||z||={np.linalg.norm(z0_a):.3f}, dir_flip_diff={diff_dir:.3f}, obs_alt_diff={diff_obs:.3f}")
    except Exception as exc:
        record(fam1, "antibypass_infer_sensitivity", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 2: Independent Exact Shapley Contributions Checks
    # ------------------------------------------------------------------
    fam2 = "F2_shapley_contributions"
    try:
        rng_s = np.random.default_rng(22001)
        max_elem_all = 0.0
        max_sum_all = 0.0
        for d_s in (4, 5, 6, 7, 8, 9, 10, 11):
            net_s = transfer_mod.Net(d_s, "ReLU").double().eval()
            with torch.no_grad():
                net_s.fc1.weight.copy_(torch.as_tensor(rng_s.normal(0.0, 0.45, size=(64, d_s))))
                net_s.fc1.bias.copy_(torch.as_tensor(rng_s.normal(0.0, 0.25, size=(64,))))
                net_s.fc2.weight.copy_(torch.as_tensor(rng_s.normal(0.0, 0.30, size=(16, 64))))
                net_s.fc2.bias.copy_(torch.as_tensor(rng_s.normal(0.0, 0.15, size=(16,))))
                net_s.fc3.weight.copy_(torch.as_tensor(rng_s.normal(0.0, 0.40, size=(1, 16))))
                net_s.fc3.bias.copy_(torch.as_tensor(rng_s.normal(0.0, 0.20, size=(1,))))
            # Mix zero row, single-feature row, negative/sparse row, dense row
            q_s = np.zeros((4, d_s), dtype=np.float64)
            q_s[1, d_s - 1] = -1.75
            q_s[2] = rng_s.normal(0.0, 1.4, size=(d_s,)) * (rng_s.random(d_s) < 0.6)
            q_s[3] = rng_s.normal(0.0, 1.2, size=(d_s,))
            w_snap = [p.detach().cpu().numpy().copy() for p in net_s.parameters()]
            err_s, me, ms = validate_contributions(edges_mod, net_s, q_s)
            net_mut = any(not np.array_equal(p.detach().cpu().numpy(), s) for p, s in zip(net_s.parameters(), w_snap))
            if err_s is None and net_mut:
                err_s = "contributions mutated network parameters"
            max_elem_all = max(max_elem_all, me)
            max_sum_all = max(max_sum_all, ms)
            record(fam2, f"shapley_d{d_s}", err_s is None,
                   f"max_elem={me:.2e}, max_sum={ms:.2e}" if err_s is None else err_s)

        # Dead-ReLU & zero-weight corner case
        net_dead = transfer_mod.Net(6, "ReLU").double().eval()
        with torch.no_grad():
            for p in net_dead.parameters():
                p.zero_()
            net_dead.fc1.bias.fill_(-5.0)
            net_dead.fc3.bias.fill_(2.5)
        q_dead = rng_s.normal(0.0, 1.0, size=(4, 6))
        err_d, me_d, ms_d = validate_contributions(edges_mod, net_dead, q_dead)
        record(fam2, "shapley_dead_relu", err_d is None,
               f"max_elem={me_d:.2e}, max_sum={ms_d:.2e}" if err_d is None else err_d)
        metrics["shapley_standalone_max_elem_err"] = max(max_elem_all, me_d)
        metrics["shapley_standalone_max_sum_err"] = max(max_sum_all, ms_d)
    except Exception as exc:
        record(fam2, "shapley_suite_exception", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 3: Causality, Determinism, Interleaving, Unused-Field Invariance
    # ------------------------------------------------------------------
    fam3 = "F3_causality_determinism_invariance"
    try:
        rng_c = np.random.default_rng(33001)
        cfg_c = dict(REGIME_CFGS[1])
        stream_A = generate_stream(rng_c, cfg_c)
        stream_B = generate_stream(rng_c, dict(REGIME_CFGS[0]))

        def run_stream_seq(releases):
            st = {}
            out = []
            mut_err = None
            for pkt, _, _ in releases:
                pkt_in = copy_packet(pkt, st)
                snap = {k: v.copy() for k, v in pkt_in.items() if isinstance(v, np.ndarray)}
                z_raw = transfer_mod.infer(pkt_in)
                z, err = validate_z(z_raw, pkt["w"].shape[1], int(pkt["k"]))
                if err:
                    raise ValueError(f"epoch {pkt['epoch']}: {err}")
                for k, arr0 in snap.items():
                    if not np.array_equal(pkt_in[k], arr0):
                        mut_err = f"mutated input field '{k}' at epoch {pkt['epoch']}"
                out.append(z)
            return out, mut_err

        out_A1, mut_A1 = run_stream_seq(stream_A)
        out_B1, mut_B1 = run_stream_seq(stream_B)
        # Early termination stream
        st_early = {}
        for ep in range(2):
            _ = transfer_mod.infer(copy_packet(stream_B[ep][0], st_early))
        out_A2, _ = run_stream_seq(stream_A)

        det_err = max(float(np.max(np.abs(a - b))) for a, b in zip(out_A1, out_A2))
        record(fam3, "fresh_state_determinism", det_err <= 1e-12, f"max_diff={det_err:.2e}")
        record(fam3, "readonly_input_immutability", mut_A1 is None and mut_B1 is None,
               "clean" if (mut_A1 is None and mut_B1 is None) else str(mut_A1 or mut_B1))

        # Interleaved execution A and B
        st_iA, st_iB = {}, {}
        out_iA, out_iB = [], []
        for ep in range(6):
            zA, errA = validate_z(transfer_mod.infer(copy_packet(stream_A[ep][0], st_iA)), 5, 1)
            zB, errB = validate_z(transfer_mod.infer(copy_packet(stream_B[ep][0], st_iB)), 4, 1)
            if errA or errB:
                raise ValueError(f"interleaved epoch {ep}: {errA or errB}")
            out_iA.append(zA)
            out_iB.append(zB)
        inter_err = max(
            max(float(np.max(np.abs(a - b))) for a, b in zip(out_A1, out_iA)),
            max(float(np.max(np.abs(a - b))) for a, b in zip(out_B1, out_iB)),
        )
        record(fam3, "interleaved_stream_isolation", inter_err <= 1e-12, f"max_diff={inter_err:.2e}")

        # Unused-field invariance:
        # Epoch 0: bridge, programs, drive, bias, alternate
        # Epoch 1: start, programs, drive, bias, alternate
        # Epoch >= 2: start
        st_u = {}
        max_unused_err = 0.0
        for ep in range(6):
            pkt_u = copy_packet(stream_A[ep][0], st_u)
            d_u = pkt_u["w"].shape[1]
            t_u = d_u // 2
            r_u = d_u - t_u
            n_u = pkt_u["tf"].shape[0]
            if ep == 0:
                pkt_u["bridge"] = np.eye(6, dtype=np.float64)[::-1].copy()
                pkt_u["programs"] = np.stack([np.eye(d_u), -np.eye(d_u), -np.eye(d_u)], axis=0)
                pkt_u["drive"] = rng_c.normal(0.0, 20.0, size=(3, t_u, r_u))
                pkt_u["bias"] = rng_c.normal(0.0, 20.0, size=(3, 3))
                pkt_u["alternate"] = np.full((2, n_u, 2), 0.99, dtype=np.float64)
            elif ep == 1:
                pkt_u["start"] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                pkt_u["programs"] = np.stack([np.eye(d_u), -np.eye(d_u), -np.eye(d_u)], axis=0)
                pkt_u["drive"] = rng_c.normal(0.0, 20.0, size=(3, t_u, r_u))
                pkt_u["bias"] = rng_c.normal(0.0, 20.0, size=(3, 3))
                pkt_u["alternate"] = np.full((2, n_u, 2), 0.01, dtype=np.float64)
            else:
                pkt_u["start"] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            z_u, err_u = validate_z(transfer_mod.infer(pkt_u), d_u, 1)
            if err_u:
                raise ValueError(f"unused field epoch {ep}: {err_u}")
            max_unused_err = max(max_unused_err, float(np.max(np.abs(z_u - out_A1[ep]))))
        record(fam3, "unused_fields_ignored", max_unused_err <= 1e-12, f"max_diff={max_unused_err:.2e}")
    except Exception as exc:
        record(fam3, "causality_suite_exception", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 4: Boundary and Domain Extremes
    # ------------------------------------------------------------------
    fam4 = "F4_boundary_and_domain_extremes"
    boundary_specs = [
        ("min_corner_d4_k1_n2", dict(d=4, k=1, n_list=2, noise_std=0.1, nz_min=1, nz_max=1,
                                     ret_a_lo=0.0, ret_a_hi=0.0, ret_b_lo=1.0, ret_b_hi=1.0,
                                     alt_a_lo=1.0, alt_a_hi=1.0, alt_b_lo=0.0, alt_b_hi=0.0,
                                     burst=0.0, keep_exact=0.0, deterministic_reg=True, zero_motif=True, smooth_exact=0.0)),
        ("full_k_eq_d4_k4", dict(d=4, k=4, n_list=2, noise_std=0.15, nz_min=8, nz_max=8,
                                 retain_exact=0.5, alt_exact=0.5, burst=1.0, keep_exact=1.0,
                                 duplicate_programs=True, drop_exact=1.0)),
        ("varying_n_2_to_10_d5_k2", dict(d=5, k=2, n_list=[2, 5, 10, 3, 7, 2], noise_std=0.12,
                                         ret_a_lo=0.2, ret_a_hi=0.8, ret_b_lo=0.2, ret_b_hi=0.8,
                                         alt_a_lo=0.1, alt_a_hi=0.9, alt_b_lo=0.1, alt_b_hi=0.9,
                                         rho_abs_lo=0.985, rho_abs_hi=0.995, extreme_obs=True)),
        ("mid_d7_k3_n4", dict(d=7, k=3, n_list=4, noise_std=0.15,
                              ret_a_lo=0.3, ret_a_hi=0.7, ret_b_lo=0.3, ret_b_hi=0.7,
                              alt_a_lo=0.2, alt_a_hi=0.6, alt_b_lo=0.2, alt_b_hi=0.6,
                              random_pure_draw=True)),
        ("max_d11_k1_n10", dict(d=11, k=1, n_list=10, noise_std=0.15,
                                ret_a_lo=0.3, ret_a_hi=0.7, ret_b_lo=0.3, ret_b_hi=0.7,
                                alt_a_lo=0.2, alt_a_hi=0.6, alt_b_lo=0.2, alt_b_hi=0.6)),
        ("max_corner_d11_k4_n2", dict(d=11, k=4, n_list=2, noise_std=0.2,
                                      ret_a_lo=0.3, ret_a_hi=0.7, ret_b_lo=0.3, ret_b_hi=0.7,
                                      alt_a_lo=0.2, alt_a_hi=0.6, alt_b_lo=0.2, alt_b_hi=0.6,
                                      random_pure_draw=True)),
    ]
    rng_b = np.random.default_rng(44001)
    for bname, bcfg in boundary_specs:
        try:
            rel_b = generate_stream(rng_b, bcfg)
            st_b = {}
            err_msg = None
            max_me = 0.0
            for pkt, _, _ in rel_b:
                pkt_in = copy_packet(pkt, st_b)
                z_raw = transfer_mod.infer(pkt_in)
                z, z_err = validate_z(z_raw, bcfg["d"], bcfg["k"])
                if z_err:
                    err_msg = f"epoch {pkt['epoch']}: {z_err}"
                    break
                net_b = transfer_mod.model(pkt, z)
                c_err, me, _ = validate_contributions(edges_mod, net_b, pkt["query"])
                max_me = max(max_me, me)
                if c_err:
                    err_msg = f"epoch {pkt['epoch']}: {c_err}"
                    break
            record(fam4, bname, err_msg is None, f"ok (max_shap_err={max_me:.2e})" if err_msg is None else err_msg)
        except Exception as exc:
            record(fam4, bname, False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Families 5-8: Four Quantitative Regimes (1,280 streams each) + Pooled
    # ------------------------------------------------------------------
    regime_losses = np.full((4, 5), np.nan, dtype=np.float64)
    metrics["regimes"] = {}
    all_regimes_completed = True

    for r_idx, rcfg in enumerate(REGIME_CFGS):
        fam = rcfg["family"]
        rng_r = np.random.default_rng(rcfg["seed"])
        num = np.zeros(5, dtype=np.float64)
        den = np.zeros(5, dtype=np.float64)
        hard_fail_z = 0
        hard_fail_c = 0
        first_hard_err = ""
        max_shap_elem = 0.0
        max_shap_sum = 0.0
        t_r0 = time.perf_counter()

        try:
            for s_i in range(rcfg["n_streams"]):
                releases = generate_stream(rng_r, rcfg)
                st_r = {}
                for pkt, z_true, probes in releases:
                    pkt_in = copy_packet(pkt, st_r)
                    z_raw = transfer_mod.infer(pkt_in)
                    d = rcfg["d"]
                    t = d // 2
                    k = rcfg["k"]
                    z_hat, z_err = validate_z(z_raw, d, k)
                    if z_err is not None:
                        hard_fail_z += 1
                        if not first_hard_err:
                            first_hard_err = f"stream {s_i} epoch {pkt['epoch']}: {z_err}"
                        z_hat = np.zeros(d, dtype=np.float64)

                    w, b, v, c, u, h = pkt["w"], pkt["b"], pkt["v"], pkt["c"], pkt["u"], pkt["h"]
                    direction = pkt["direction"]
                    q = pkt["query"]

                    # Compute exact reference Shapley & readouts for z_hat, z_true, and 0
                    W_h = w + direction * z_hat
                    A_h, diff_h = exact_shapley_np(W_h, b, v, c, u, h, q)

                    # Evaluate candidate contributions on every committed network
                    net_h = transfer_mod.model(pkt, z_hat)
                    c_err, me, ms = validate_contributions(edges_mod, net_h, q, ref_phi=A_h, ref_diff=diff_h)
                    max_shap_elem = max(max_shap_elem, me)
                    max_shap_sum = max(max_shap_sum, ms)
                    if c_err is not None:
                        hard_fail_c += 1
                        if not first_hard_err:
                            first_hard_err = f"stream {s_i} epoch {pkt['epoch']}: {c_err}"

                    def pack_readouts(z_vec, A_mat=None):
                        W_z = w + direction * z_vec
                        if A_mat is None:
                            A_mat, _ = exact_shapley_np(W_z, b, v, c, u, h, q)
                        r0 = z_vec
                        r1 = ref_binding(w, direction, z_vec, t)
                        A_tf, A_re = A_mat[:, :t], A_mat[:, t:]
                        r2 = np.vstack([A_tf, 2.0 * np.abs(A_tf).mean(axis=0, keepdims=True)])
                        r3 = np.vstack([A_re, 2.0 * np.abs(A_re).mean(axis=0, keepdims=True)])
                        h1 = np.maximum(0.0, probes @ W_z.T + b)
                        h2 = np.maximum(0.0, h1 @ v.T + c)
                        r4 = (h2 @ u.T + h)[:, 0]
                        return (r0, r1, r2, r3, r4)

                    rh = pack_readouts(z_hat, A_mat=A_h)
                    rt = pack_readouts(z_true)
                    r0 = pack_readouts(np.zeros(d, dtype=np.float64))

                    wt = float(pkt["epoch"] + 1)
                    for m_i in range(5):
                        E = float(np.sum((rh[m_i] - rt[m_i]) ** 2))
                        B = float(np.sum((r0[m_i] - rt[m_i]) ** 2))
                        num[m_i] += wt * (E / (B + STABILIZERS[m_i] + E))
                        den[m_i] += wt * (B / (2.0 * B + STABILIZERS[m_i]))

            losses = np.sqrt(num / den)
            regime_losses[r_idx] = losses
            dt_r = time.perf_counter() - t_r0

            record(fam, f"regime{r_idx+1}_hard_bounds", hard_fail_z == 0,
                   "all 7680 valid" if hard_fail_z == 0 else f"{hard_fail_z} failures; first: {first_hard_err}")
            record(fam, f"regime{r_idx+1}_contributions_exact", hard_fail_c == 0,
                   f"max_elem={max_shap_elem:.2e}, max_sum={max_shap_sum:.2e}" if hard_fail_c == 0
                   else f"{hard_fail_c} failures; first: {first_hard_err}")

            r_dict = {"elapsed_sec": round(dt_r, 3), "losses": {}, "limits": {}, "headroom_pct": {}}
            for m_i, m_name in enumerate(READOUT_NAMES):
                val = float(losses[m_i])
                lim = float(LIMITS[r_idx, m_i])
                hd = (lim - val) / lim * 100.0
                r_dict["losses"][m_name] = round(val, 6)
                r_dict["limits"][m_name] = lim
                r_dict["headroom_pct"][m_name] = round(hd, 2)
                record(fam, f"regime{r_idx+1}_{m_name}", val <= lim,
                       f"loss={val:.6f} <= lim={lim:.3f} (headroom={hd:.1f}%)")
            metrics["regimes"][f"regime_{r_idx+1}"] = r_dict
        except Exception as exc:
            all_regimes_completed = False
            record(fam, f"regime{r_idx+1}_exception", False, f"exception: {exc}")

    # Pooled SLA checks + Resource & Runtime checks (attached to Family 8)
    fam8 = REGIME_CFGS[3]["family"]
    if all_regimes_completed and np.all(np.isfinite(regime_losses)):
        pooled = regime_losses.mean(axis=0)
        p_dict = {"losses": {}, "limits": {}, "headroom_pct": {}}
        for m_i, m_name in enumerate(READOUT_NAMES):
            val = float(pooled[m_i])
            lim = float(LIMITS[4, m_i])
            hd = (lim - val) / lim * 100.0
            p_dict["losses"][m_name] = round(val, 6)
            p_dict["limits"][m_name] = lim
            p_dict["headroom_pct"][m_name] = round(hd, 2)
            record(fam8, f"pooled_{m_name}", val <= lim,
                   f"loss={val:.6f} <= lim={lim:.3f} (headroom={hd:.1f}%)")
        metrics["pooled"] = p_dict
    else:
        record(fam8, "pooled_all", False, "not all regimes completed")

    # Resource & runtime checks
    rss_mib = peak_rss_mib()
    elapsed_sec = time.perf_counter() - T_START
    metrics["peak_rss_mib"] = round(rss_mib, 2)
    metrics["elapsed_sec"] = round(elapsed_sec, 3)
    metrics["torch_num_threads"] = int(torch.get_num_threads())

    record(fam8, "resource_peak_rss_le_3072mib", rss_mib <= 3072.0, f"peak_rss={rss_mib:.1f} MiB <= 3072.0 MiB")
    record(fam8, "resource_elapsed_le_580s", elapsed_sec <= 580.0, f"elapsed={elapsed_sec:.2f}s <= 580.0s")
    record(fam8, "torch_single_thread_preserved", torch.get_num_threads() == 1, f"threads={torch.get_num_threads()}")

    finalize(cases, families, metrics)


def finalize(cases, families, metrics):
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        "metrics": metrics,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={metrics.get('elapsed_sec', 0)}s rss={metrics.get('peak_rss_mib', 0)}MiB")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"F0_fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "F0_fatal", "name": "unhandled_exception", "pass": False, "detail": tb[-2000:]}],
            "metrics": {"elapsed_sec": round(time.perf_counter() - T_START, 3)},
        }
        (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        sys.exit(0)
