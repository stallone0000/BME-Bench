#!/usr/bin/env python3
"""Independent hidden verifier for causal two-context atlas transfer and edge attribution."""
import copy
import hashlib
import itertools
import json
import os
import resource
import sys
import time
import traceback
import numpy as np
import torch

RESULTS_PATH = os.environ.get("VERIFIER_RESULTS_PATH", "/logs/verifier/results.json")
REWARD_PATH = os.environ.get("VERIFIER_REWARD_PATH", "/logs/verifier/reward.txt")
WORKSPACE_DIR = os.environ.get("VERIFIER_WORKSPACE", "/workspace")

EXPECTED_PREFIX_SHA256 = {
    "transfer.py": "76b5b205db467a74bb72375e5fddcc0202475f783399eb4998f5e759aabb8751",
    "edges.py": "c3a7ed70f7f1151b92f0de548d335dec82470f7427a717a8d55558ebafe53b45",
}

PERMS = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)

READOUT_NAMES = ("transfer", "binding", "tf", "re", "expression")
STABILIZERS = np.array([1.0, 0.05, 0.16, 0.16, 0.5], dtype=np.float64)

CONTRACT_LIMITS = {
    1: np.array([0.504, 0.56, 0.501, 0.508, 0.486], dtype=np.float64),
    2: np.array([0.507, 0.56, 0.479, 0.56, 0.528], dtype=np.float64),
    3: np.array([0.377, 0.443, 0.371, 0.383, 0.353], dtype=np.float64),
    4: np.array([0.373, 0.423, 0.39, 0.4, 0.378], dtype=np.float64),
    "pooled": np.array([0.43, 0.484, 0.425, 0.452, 0.426], dtype=np.float64),
}

N_STREAMS_PER_REGIME = 1280
MAX_RSS_MIB = 3072.0
MAX_WALL_SEC = 580.0

REGIME_SEEDS = {
    1: 1736517021,
    2: 4235607561,
    3: 2009206249,
    4: 2357797094,
}

REGIME_CONFIGS = {
    1: dict(
        name="F4_regime_1_carryover_burst_hmm",
        dk_choices=[(5, 2), (6, 2), (5, 3)],
        n_range=(4, 6),
        w_scale=0.14, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.62,
        act_lo=3, act_hi=7,
        dir_scale=0.68, dir_coherence=0.45,
        prec_mu=-1.1, prec_sd=0.8,
        motif_density=0.75, isolated_prob=0.15,
        smooth_range=(1.5, 4.0),
        re_r2_range=(0.08, 0.24),
        tf_rho_range=(0.20, 0.65),
        drop_range=(0.12, 0.25), eval_drop_range=(0.03, 0.10),
        start_conc=0.12,
        bridge_stay=(0.92, 0.98), move_stay=(0.90, 0.97),
        zero_trans_prob=0.25,
        retain_range=(0.62, 0.88),
        keep_range=(0.94, 0.99),
        shift_scale=1.35,
        burst_range=(0.18, 0.26),
        noise_sd_range=(0.320, 0.452),
        cov_rho_range=(0.68, 0.86),
    ),
    2: dict(
        name="F5_regime_2_dropout_scrambling_motif",
        dk_choices=[(5, 2), (6, 2), (4, 2), (7, 2)],
        n_range=(4, 6),
        w_scale=0.13, b_scale=0.12, v_scale=0.40, c_scale=0.10, u_scale=0.68,
        act_lo=3, act_hi=7,
        dir_scale=0.72, dir_coherence=0.74,
        prec_mu=-1.3, prec_sd=1.0,
        motif_density=0.85, isolated_prob=0.15,
        smooth_range=(5.0, 9.5),
        re_r2_range=(0.96, 0.992),
        tf_rho_range=(0.65, 0.88),
        drop_range=(0.45, 0.62), eval_drop_range=(0.03, 0.10), tf_zero_scale=0.10,
        start_conc=1.5,
        bridge_stay=(0.08, 0.22), move_stay=(0.08, 0.22),
        zero_trans_prob=0.25,
        retain_range=(0.50, 0.78),
        keep_range=(0.82, 0.94),
        shift_scale=0.80,
        burst_range=(0.14, 0.22),
        noise_sd_range=(0.288, 0.410),
        cov_rho_range=(0.55, 0.80),
    ),
    3: dict(
        name="F6_regime_3_polarity_hmm_anisotropic",
        dk_choices=[(5, 2), (6, 2), (4, 3), (7, 2)],
        n_range=(4, 5),
        w_scale=0.13, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.60,
        act_lo=3, act_hi=7,
        dir_scale=0.68, dir_coherence=0.40, re_dir_boost=1.55,
        prec_mu=-1.1, prec_sd=0.8,
        motif_density=0.70, isolated_prob=0.15,
        smooth_range=(1.0, 3.0),
        re_r2_range=(0.002, 0.015),
        tf_rho_range=(-0.45, 0.55),
        drop_range=(0.10, 0.22), eval_drop_range=(0.03, 0.10),
        start_anchor=0.002,
        bridge_stay=(0.98, 0.996), move_stay=(0.975, 0.995),
        zero_trans_prob=0.35,
        retain_range=(0.58, 0.85),
        keep_range=(0.985, 0.998),
        shift_scale=0.50, shift_contrast=True,
        burst_range=(0.16, 0.25),
        noise_sd_range=(0.288, 0.410),
        cov_rho_range=(0.78, 0.91),
    ),
    4: dict(
        name="F7_regime_4_multidim_nonlinear_precision",
        dk_choices=[(6, 2), (7, 2), (8, 2), (4, 3), (5, 3), (4, 4), (5, 4), (8, 3), (9, 2), (10, 1), (11, 1)],
        n_range=(4, 6),
        w_scale=0.13, b_scale=0.12, v_scale=0.38, c_scale=0.10, u_scale=0.66,
        act_lo=4, act_hi=8,
        dir_scale=0.72, dir_coherence=0.55,
        prec_mu=-1.2, prec_sd=0.9,
        motif_density=0.75, isolated_prob=0.15,
        smooth_range=(2.0, 4.5),
        re_r2_range=(0.35, 0.65),
        tf_rho_range=(0.25, 0.70),
        drop_range=(0.15, 0.28), eval_drop_range=(0.03, 0.10),
        start_conc=0.20,
        bridge_stay=(0.90, 0.97), move_stay=(0.90, 0.97),
        zero_trans_prob=0.25,
        retain_range=(0.58, 0.84),
        keep_range=(0.93, 0.985),
        shift_scale=1.10,
        burst_range=(0.16, 0.24),
        noise_sd_range=(0.340, 0.482),
        cov_rho_range=(0.70, 0.88),
    ),
}


# ---------------------------------------------------------------------------
# Independent Reference Implementations (pure NumPy, never trusting workspace)
# ---------------------------------------------------------------------------
_CAND_CACHE = {}
_SHAPLEY_CACHE = {}


def get_candidates(d, k):
    key = (int(d), int(k))
    if key not in _CAND_CACHE:
        rows = []
        for idxs in itertools.combinations(range(d), k):
            for signs in itertools.product((-1.0, 1.0), repeat=k):
                v = np.zeros(d, dtype=np.float64)
                for idx, s in zip(idxs, signs):
                    v[idx] = s
                rows.append(v)
        _CAND_CACHE[key] = np.array(rows, dtype=np.float64)
    return _CAND_CACHE[key]


def get_shapley_tables(m):
    if m not in _SHAPLEY_CACHE:
        n_sub = 1 << m
        idxs = np.arange(n_sub, dtype=np.int64)
        masks = ((idxs[:, None] >> np.arange(m)) & 1).astype(np.float64)
        popcount = masks.sum(axis=1).astype(np.int64)
        facts = [1.0]
        for j in range(1, m + 1):
            facts.append(facts[-1] * j)
        w_by_size = np.array([facts[s] * facts[m - 1 - s] / facts[m] for s in range(m)], dtype=np.float64)
        pairs = []
        for j in range(m):
            bit = 1 << j
            without = idxs[(idxs & bit) == 0]
            with_j = without | bit
            weights = w_by_size[popcount[without]]
            pairs.append((without, with_j, weights))
        _SHAPLEY_CACHE[m] = (masks, pairs)
    return _SHAPLEY_CACHE[m]


def ref_graph_laplacian(motif):
    eps = 1e-12
    r, t = motif.shape
    adj = np.zeros((t + r, t + r), dtype=np.float64)
    adj[:t, -r:] = motif.T
    adj[-r:, :t] = motif
    deg = adj.sum(axis=1)
    D = np.diag(deg)
    d_inv_sqrt = 1.0 / np.sqrt(deg + eps)
    D_inv = np.diag(d_inv_sqrt)
    return D_inv @ (D - adj) @ D_inv


def ref_penalty_scalar(fixed, z):
    diff = fixed["direction"] * z[None, :]
    ewc = float(np.sum(diff * fixed["precision"] * diff))
    L = ref_graph_laplacian(fixed["motif"])
    lap = float(np.trace(diff @ L @ diff.T))
    return ewc + float(fixed["smooth"]) * lap


def ref_prior_probs(fixed, Z):
    direction = fixed["direction"]
    precision = fixed["precision"]
    smooth = float(fixed["smooth"])
    L = ref_graph_laplacian(fixed["motif"])
    G = direction.T @ direction
    diag_ewc = (precision * (direction ** 2)).sum(axis=0)
    Q = np.diag(diag_ewc) + smooth * (L * G)
    pen = np.einsum("mi,ij,mj->m", Z, Q, Z)
    lp = -0.5 * pen
    lp -= lp.max()
    p = np.exp(lp)
    p /= p.sum()
    return p


def ref_cosine_binding(w1, t):
    X = w1.T  # (d, 64)
    norms = np.sqrt((X ** 2).sum(axis=1))
    denom = norms + norms.mean() / 1000000.0
    A = X.T / denom
    C = np.dot(A.T, A)
    return C[:t, t:]


def ref_eval_net_np(w1, b, v, c, u, h, X):
    h1 = np.maximum(X @ w1.T + b[None, :], 0.0)
    h2 = np.maximum(h1 @ v.T + c[None, :], 0.0)
    return (h2 @ u.T)[:, 0] + h[0]


def ref_exact_shapley_params(w1, b, v, c, u, h, query):
    q = np.asarray(query, dtype=np.float64)
    n_q, d = q.shape
    out = np.zeros((n_q, d), dtype=np.float64)
    for qi in range(n_q):
        x = q[qi]
        nz = np.flatnonzero(x != 0.0)
        m = len(nz)
        if m == 0:
            continue
        masks, pairs = get_shapley_tables(m)
        x_sub = masks * x[nz][None, :]
        h1 = np.maximum(x_sub @ w1[:, nz].T + b[None, :], 0.0)
        h2 = np.maximum(h1 @ v.T + c[None, :], 0.0)
        f = (h2 @ u.T)[:, 0] + h[0]
        for idx_j, col_j in enumerate(nz):
            without, with_j, weights = pairs[idx_j]
            out[qi, col_j] = float(np.dot(weights, f[with_j] - f[without]))
    return out


def ref_exact_shapley_net(net, query):
    w1 = net.fc1.weight.detach().cpu().numpy().astype(np.float64)
    b1 = net.fc1.bias.detach().cpu().numpy().astype(np.float64)
    w2 = net.fc2.weight.detach().cpu().numpy().astype(np.float64)
    b2 = net.fc2.bias.detach().cpu().numpy().astype(np.float64)
    w3 = net.fc3.weight.detach().cpu().numpy().astype(np.float64)
    b3 = net.fc3.bias.detach().cpu().numpy().astype(np.float64)
    return ref_exact_shapley_params(w1, b1, w2, b2, w3, b3, query)


def compute_readouts_np(fixed, z, query, probes, t):
    w1 = fixed["w"] + fixed["direction"] * z[None, :]
    b, v, c, u, h = fixed["b"], fixed["v"], fixed["c"], fixed["u"], fixed["h"]
    bind = ref_cosine_binding(w1, t)
    A = ref_exact_shapley_params(w1, b, v, c, u, h, query)
    tf_A = A[:, :t]
    re_A = A[:, t:]
    tf_edges = np.vstack([tf_A, 2.0 * np.abs(tf_A).mean(axis=0, keepdims=True)])
    re_edges = np.vstack([re_A, 2.0 * np.abs(re_A).mean(axis=0, keepdims=True)])
    expr = ref_eval_net_np(w1, b, v, c, u, h, probes)
    return (z.copy(), bind, tf_edges, re_edges, expr), A


# ---------------------------------------------------------------------------
# Stream Generator (strictly obeys CONTRACT.md)
# ---------------------------------------------------------------------------
def make_corr_matrix(rng, size, rho):
    if rng.random() < 0.5:
        idx = np.arange(size)
        C = np.abs(rho) ** np.abs(idx[:, None] - idx[None, :])
        if rho < 0:
            signs = np.where((idx[:, None] + idx[None, :]) % 2 == 0, 1.0, -1.0)
            C = C * signs
    else:
        C = np.full((size, size), rho, dtype=np.float64)
        np.fill_diagonal(C, 1.0)
    eigvals, eigvecs = np.linalg.eigh(C)
    eigvals = np.maximum(eigvals, 0.05)
    C = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def make_sticky_transition(rng, stay_lo, stay_hi, zero_prob=0.0):
    M = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        stay = rng.uniform(stay_lo, stay_hi)
        M[i, i] = stay
        others = [j for j in range(6) if j != i]
        weights = rng.dirichlet(np.ones(5))
        if zero_prob > 0.0:
            mask = rng.random(5) >= zero_prob
            if not np.any(mask):
                mask[int(rng.integers(5))] = True
            weights = weights * mask
            weights /= weights.sum()
        for j, w in zip(others, weights):
            M[i, j] = (1.0 - stay) * w
    return M


def sample_profiles(rng, num_rows, t, r, load, scatter, tf_cov, dropout_rate, tf_zero_scale=0.5):
    L_tf = np.linalg.cholesky(tf_cov)
    tf_raw = rng.standard_normal((num_rows, t)) @ L_tf.T
    if dropout_rate > 0.0:
        # Measured RNA zeros are part of the TF input distribution before conditional RE generation
        tf_obs = np.where(rng.random(tf_raw.shape) < (tf_zero_scale * dropout_rate), 0.0, tf_raw)
        re_raw = tf_obs @ load + rng.standard_normal((num_rows, r)) * scatter[None, :]
        re_obs = np.where(rng.random(re_raw.shape) < dropout_rate, 0.0, re_raw)
    else:
        tf_obs = tf_raw
        re_obs = tf_obs @ load + rng.standard_normal((num_rows, r)) * scatter[None, :]
    return tf_obs, re_obs


def generate_stream(rng, cfg):
    dk_choices = cfg["dk_choices"]
    d, k = dk_choices[int(rng.integers(len(dk_choices)))]
    t = d // 2
    r = d - t
    n_lo, n_hi = cfg["n_range"]

    w = rng.standard_normal((64, d)) * cfg["w_scale"]
    b = rng.standard_normal(64) * cfg["b_scale"]
    v = rng.standard_normal((16, 64)) * cfg["v_scale"]
    c = rng.standard_normal(16) * cfg["c_scale"]
    u = rng.standard_normal((1, 16)) * cfg["u_scale"]
    h = rng.standard_normal(1) * 0.10

    n_act = int(rng.integers(cfg["act_lo"], cfg["act_hi"] + 1))
    act_rows = rng.choice(64, size=n_act, replace=False)
    direction = np.zeros((64, d), dtype=np.float64)
    coh = cfg.get("dir_coherence", 0.0)
    if coh > 0.0:
        shared = rng.standard_normal((n_act, 1))
        indep = rng.standard_normal((n_act, d))
        raw_dir = np.sqrt(coh) * shared + np.sqrt(1.0 - coh) * indep
    else:
        raw_dir = rng.standard_normal((n_act, d))
    direction[act_rows] = raw_dir * cfg["dir_scale"]
    if "re_dir_boost" in cfg:
        direction[act_rows, t:] *= cfg["re_dir_boost"]

    precision = np.exp(rng.normal(cfg["prec_mu"], cfg["prec_sd"], size=(64, d)))
    motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < cfg["motif_density"])
    if rng.random() < cfg["isolated_prob"]:
        motif[int(rng.integers(r)), :] = 0.0
    smooth = float(rng.uniform(*cfg["smooth_range"]))

    load = rng.standard_normal((t, r))
    scatter = np.empty(r, dtype=np.float64)
    for j in range(r):
        r2 = rng.uniform(*cfg["re_r2_range"])
        col = load[:, j]
        col_norm = np.linalg.norm(col) + 1e-8
        load[:, j] = col / col_norm * np.sqrt(r2)
        scatter[j] = np.sqrt(max(1.0 - r2, 0.02))

    fixed = dict(
        w=w, b=b, v=v, c=c, u=u, h=h,
        direction=direction, precision=precision, motif=motif,
        smooth=smooth, k=np.array(k, dtype=np.int64),
        load=load, scatter=scatter,
    )

    Z = get_candidates(d, k)
    prior = ref_prior_probs(fixed, Z)
    z0 = Z[int(rng.choice(len(Z), p=prior))]
    z1 = Z[int(rng.choice(len(Z), p=prior))]
    z_true = [z0, z1]

    H = np.zeros(6)
    H[0] = 1.
    O = H.copy()
    history = []
    delay = [np.zeros(3), np.zeros(3)]
    pulse = 0
    prev_pi = None
    prev_S = None


    releases = []
    for epoch in range(6):
        source = epoch % 2
        n = int(rng.integers(n_lo, n_hi + 1))

        tf_rho = rng.uniform(*cfg["tf_rho_range"])
        tf_cov = make_corr_matrix(rng, t, tf_rho)
        drop_obs = rng.uniform(*cfg["drop_range"])

        eval_rho = rng.uniform(*cfg["tf_rho_range"])
        eval_tf_cov = make_corr_matrix(rng, t, eval_rho)
        drop_eval = rng.uniform(*cfg["eval_drop_range"])
        tf_zscale = cfg.get("tf_zero_scale", 0.5)
        q_tf, q_re = sample_profiles(rng, 24, t, r, load, scatter, eval_tf_cov, drop_eval, tf_zero_scale=tf_zscale)
        eval_X = np.concatenate([q_tf, q_re], axis=1)
        query = eval_X[:4].copy()
        probes = eval_X[4:].copy()

        obs_tf, obs_re = sample_profiles(rng, 3 * n, t, r, load, scatter, tf_cov, drop_obs, tf_zero_scale=tf_zscale)
        obs_tf = obs_tf.reshape(n, 3, t)
        obs_re_paired = obs_re.reshape(n, 3, r)

        if "start_anchor" in cfg:
            eps_s = cfg["start_anchor"]
            start = np.full(6, eps_s, dtype=np.float64)
            start[int(rng.integers(6))] = 1.0 - 5.0 * eps_s
        else:
            start = rng.dirichlet(np.full(6, cfg["start_conc"]))
        bridge = make_sticky_transition(rng, *cfg["bridge_stay"], zero_prob=cfg["zero_trans_prob"])
        move = np.stack([
            make_sticky_transition(rng, *cfg["move_stay"], zero_prob=cfg["zero_trans_prob"])
            for _ in range(n - 1)
        ], axis=0)
        retain = rng.uniform(*cfg["retain_range"], size=(n, 2))
        keep = rng.uniform(*cfg["keep_range"], size=n)
        if cfg.get("shift_contrast", False):
            s_con = rng.standard_normal((n, 3))
            s_con -= s_con.mean(axis=1, keepdims=True)
            shift = s_con * cfg["shift_scale"] + rng.standard_normal((n, 1)) * (cfg["shift_scale"] * 0.6)
        else:
            shift = rng.standard_normal((n, 3)) * cfg["shift_scale"]
        burst_val = float(rng.uniform(*cfg["burst_range"]))

        cov = np.empty((n, 3, 3), dtype=np.float64)
        for g in range(n):
            sd = 1.65 * rng.uniform(*cfg["noise_sd_range"], size=3)
            rho_c = rng.uniform(*cfg["cov_rho_range"])
            C3 = make_corr_matrix(rng, 3, rho_c)
            cov[g] = C3 * np.outer(sd, sd)

        # The challenge response depends on binding before exposure.
        programs = np.stack([np.eye(d)] * 3)
        for mode in (1, 2):
            perm = np.r_[rng.permutation(t), t + rng.permutation(r)]
            programs[mode] = programs[mode, perm] * rng.choice([-1., 1.], (d, 1))
        drive = rng.normal(0, 3.8 / np.sqrt(t*r), (3,t,r))
        bias = rng.normal(0, .45, (3,3)) + np.eye(3)*.65
        if epoch >= 2:
            B = ref_cosine_binding(w + direction*z_true[source], t)
            scores = bias[pulse] + np.sum(drive*B, axis=(1,2))
            p = np.exp(scores-scores.max())
            pulse = int(rng.choice(3, p=p/p.sum()))
            z_true[source] = programs[pulse] @ z_true[source]
        history.append(z_true[source])
        # Different residence times for the three exposure states
        dwell = np.stack([retain, rng.uniform(.78,.94,(n,2)), rng.uniform(.42,.69,(n,2))])
        rho = rng.uniform(.932,.986,n)
        scale = rng.uniform(.65,1.25,n)
        tap_shift = rng.normal(0,cfg["shift_scale"]*.6,(n,3))
        echo = np.empty((n,3))
        re_recorded = np.empty_like(obs_re_paired)
        y = np.empty((n, 3), dtype=np.float64)

        for g in range(n):
            a_ret, b_ret = dwell[pulse,g]
            H *= a_ret
            H[epoch] += 1.0 - a_ret
            O = b_ret * O + (1.0 - b_ret) * H

            if epoch == 0 and g == 0:
                pi = int(rng.choice(6, p=start))
                S = -1.0 if rng.random() < 0.5 else 1.0
            else:
                trans_row = bridge[prev_pi] if g == 0 else move[g - 1, prev_pi]
                pi = int(rng.choice(6, p=trans_row))
                if pi == prev_pi:
                    S = prev_S if rng.random() < keep[g] else -prev_S
                else:
                    S = -1.0 if rng.random() < 0.5 else 1.0
            prev_pi = pi
            prev_S = S

            perm = PERMS[pi]
            for i in range(3):
                re_recorded[g, perm[i]] = obs_re_paired[g, i]

            X_matched = np.concatenate([obs_tf[g], obs_re_paired[g]], axis=1)
            F = np.stack([ref_eval_net_np(w + direction*z, b, v, c, u, h, X_matched) for z in history])
            assert min(H.min(), O.min()) >= 0 and max(abs(H.sum()-1), abs(O.sum()-1)) < 1.e-12
            C = cov[g] * (16. if rng.random() < burst_val else 1.)
            noise = rng.multivariate_normal(np.zeros(3), C, size=2)
            y[g] = O[:epoch+1] @ F + S * shift[g] + noise[0]
            tap = (H[:epoch+1] @ F + S * tap_shift[g] +
                   scale[g]*(rho[g]*noise[0] + np.sqrt(1.-rho[g]**2)*noise[1]))
            echo[g] = delay.pop(0)
            delay.append(tap)

        rel = dict(fixed)
        rel.update(
            epoch=epoch, source=source,
            tf=obs_tf, re=re_recorded, y=y,
            retain=retain, start=start, bridge=bridge, move=move,
            keep=keep, shift=shift, cov=cov, burst=np.array(burst_val, dtype=np.float64),
            query=query, programs=programs, bias=bias, drive=drive,
            alternate=dwell[1:].copy(), rho=rho, scale=scale, tap_shift=tap_shift, echo=echo,
        )
        releases.append((rel, probes))

    return history, releases


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------
def validate_z(z_raw, d, k):
    arr = np.asarray(z_raw)
    if np.iscomplexobj(arr):
        return None, "complex output from infer"
    try:
        z = arr.astype(np.float64, copy=True)
    except Exception as exc:
        return None, f"cannot convert infer output to float64: {exc}"
    if z.shape != (d,):
        return None, f"invalid infer shape {z.shape}, expected {(d,)}"
    if not np.all(np.isfinite(z)):
        return None, "non-finite values in infer output"
    max_abs = float(np.max(np.abs(z)))
    sum_abs = float(np.sum(np.abs(z)))
    if max_abs > 1.0 + 1e-8:
        return None, f"max(|z|)={max_abs:.6g} exceeds 1+1e-8"
    if sum_abs > float(k) + 1e-8:
        return None, f"sum(|z|)={sum_abs:.6g} exceeds k+1e-8 ({k})"
    return z, None


def validate_contributions(edges_mod, net, query, ref_A=None):
    q_arr = np.asarray(query, dtype=np.float64)
    d = q_arr.shape[1]
    if ref_A is None:
        ref_A = ref_exact_shapley_net(net, q_arr)
    params_before = [p.detach().cpu().numpy().copy() for p in net.parameters()]
    q_before = q_arr.copy()
    with torch.no_grad():
        raw = edges_mod.contributions(net.eval(), q_arr)
    if not np.array_equal(q_arr, q_before):
        return False, "contributions mutated query array", np.inf, np.inf
    for pb, p in zip(params_before, net.parameters()):
        if not np.array_equal(pb, p.detach().cpu().numpy()):
            return False, "contributions mutated network parameters", np.inf, np.inf
    arr = np.asarray(raw)
    if np.iscomplexobj(arr):
        return False, "complex output from contributions", np.inf, np.inf
    try:
        A_cand = arr.astype(np.float64, copy=True)
    except Exception as exc:
        return False, f"cannot convert contributions to float64: {exc}", np.inf, np.inf
    if A_cand.shape != (4, d):
        return False, f"invalid contributions shape {A_cand.shape}, expected {(4, d)}", np.inf, np.inf
    if not np.all(np.isfinite(A_cand)):
        return False, "non-finite values in contributions", np.inf, np.inf

    max_err = float(np.max(np.abs(A_cand - ref_A)))
    with torch.no_grad():
        fx = net(torch.as_tensor(q_arr, dtype=torch.float64)).detach().cpu().numpy().ravel()
        f0 = float(net(torch.zeros((1, d), dtype=torch.float64)).detach().cpu().numpy().ravel()[0])
    row_err = float(np.max(np.abs(A_cand.sum(axis=1) - (fx - f0))))
    if max_err > 2e-6:
        return False, f"contributions max abs error {max_err:.3e} > 2e-6", max_err, row_err
    if row_err > 2e-5:
        return False, f"contributions row sum error {row_err:.3e} > 2e-5", max_err, row_err
    return True, None, max_err, row_err


def snapshot_case(case):
    snap = {}
    for key, val in case.items():
        if key == "state":
            continue
        if isinstance(val, np.ndarray):
            snap[key] = val.copy()
        else:
            snap[key] = copy.deepcopy(val)
    return snap


def check_case_unchanged(case, snap):
    for key, orig in snap.items():
        if key not in case:
            return False, f"missing key {key} after infer"
        cur = case[key]
        if isinstance(orig, np.ndarray):
            if not isinstance(cur, np.ndarray) or cur.shape != orig.shape or not np.array_equal(cur, orig):
                return False, f"infer mutated read-only array '{key}'"
        else:
            if cur != orig:
                return False, f"infer mutated read-only field '{key}'"
    return True, None


def get_peak_rss_mib():
    # Prefer Linux /proc/self/status VmHWM (exact peak RSS in kB), fallback to getrusage
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


# ---------------------------------------------------------------------------
# Main Verification Suite
# ---------------------------------------------------------------------------
def main():
    t_start = time.perf_counter()
    torch.set_num_threads(1)

    cases = []
    families = {}

    def record(family, case_id, passed, details):
        cases.append({
            "family": family,
            "id": case_id,
            "pass": bool(passed),
            "details": details,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Prefix Preservation, Module Import & Supplied Function Integrity
    # ------------------------------------------------------------------
    f1 = "F1_prefix_and_integrity"
    prefix_ok = True
    for fname, expected_hash in EXPECTED_PREFIX_SHA256.items():
        fpath = os.path.join(WORKSPACE_DIR, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                content = fh.read()
            marker = "# EDIT BELOW"
            idx = content.find(marker)
            if idx < 0:
                record(f1, f"prefix_{fname}", False, {"error": f"missing '{marker}' marker"})
                prefix_ok = False
                continue
            prefix = content[: idx + len(marker)]
            actual_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
            ok = actual_hash == expected_hash
            record(f1, f"prefix_{fname}", ok, {
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
            })
            if not ok:
                prefix_ok = False
        except Exception as exc:
            record(f1, f"prefix_{fname}", False, {"error": str(exc)})
            prefix_ok = False

    # Import candidate modules from WORKSPACE_DIR
    sys.path.insert(0, WORKSPACE_DIR)
    transfer_mod = None
    edges_mod = None
    try:
        import transfer as transfer_mod
        import edges as edges_mod
        ok_imp = callable(getattr(transfer_mod, "infer", None)) and callable(getattr(edges_mod, "contributions", None))
        record(f1, "module_import", ok_imp, {
            "transfer_file": getattr(transfer_mod, "__file__", None),
            "edges_file": getattr(edges_mod, "__file__", None),
        })
    except Exception as exc:
        record(f1, "module_import", False, {"error": str(exc), "traceback": traceback.format_exc()})
        ok_imp = False

    if ok_imp:
        # Verify supplied model, network, penalty fidelity across diverse inputs
        rng_f1 = np.random.default_rng(10001)
        max_w1_diff = 0.0
        max_bind_diff = 0.0
        max_pen_diff = 0.0
        sup_err = None
        try:
            for d_test, smooth_test, iso in [(4, 0.0, False), (6, 2.5, True), (9, 4.0, False), (11, 1.2, True)]:
                t_test = d_test // 2
                r_test = d_test - t_test
                motif = np.abs(rng_f1.standard_normal((r_test, t_test)))
                if iso:
                    motif[0, :] = 0.0
                    motif[:, 0] = 0.0
                fixed = dict(
                    w=rng_f1.standard_normal((64, d_test)) * 0.25,
                    b=rng_f1.standard_normal(64) * 0.1,
                    v=rng_f1.standard_normal((16, 64)) * 0.2,
                    c=rng_f1.standard_normal(16) * 0.1,
                    u=rng_f1.standard_normal((1, 16)) * 0.3,
                    h=rng_f1.standard_normal(1) * 0.1,
                    direction=np.vstack([rng_f1.standard_normal((4, d_test)) * 0.5, np.zeros((60, d_test))]),
                    precision=np.exp(rng_f1.standard_normal((64, d_test))),
                    motif=motif,
                    smooth=float(smooth_test),
                )
                z_vec = rng_f1.uniform(-0.8, 0.8, size=d_test)
                net = transfer_mod.model(fixed, z_vec)
                w1_got = net.fc1.weight.detach().cpu().numpy()
                w1_ref = fixed["w"] + fixed["direction"] * z_vec[None, :]
                max_w1_diff = max(max_w1_diff, float(np.max(np.abs(w1_got - w1_ref))))

                bind_got, _, _ = edges_mod.network(net, np.ones((4, d_test), dtype=np.float64), t_test)
                bind_ref = ref_cosine_binding(w1_ref, t_test)
                max_bind_diff = max(max_bind_diff, float(np.max(np.abs(bind_got - bind_ref))))

                pen_got = float(transfer_mod.penalty(fixed, z_vec).item())
                pen_ref = ref_penalty_scalar(fixed, z_vec)
                max_pen_diff = max(max_pen_diff, abs(pen_got - pen_ref))
        except Exception as exc:
            sup_err = f"{exc}\n{traceback.format_exc()}"

        sup_ok = (sup_err is None) and (max_w1_diff < 1e-12) and (max_bind_diff < 1e-12) and (max_pen_diff < 1e-10)
        record(f1, "supplied_functions_fidelity", sup_ok, {
            "max_w1_diff": max_w1_diff,
            "max_bind_diff": max_bind_diff,
            "max_pen_diff": max_pen_diff,
            "error": sup_err,
        })

        # Anti-bypass dynamic network check on edges.contributions
        dyn_ok = False
        dyn_details = {}
        try:
            d_dyn = 7
            q_dyn = rng_f1.standard_normal((4, d_dyn))
            nets = []
            refs = []
            errs = []
            for _ in range(2):
                net = transfer_mod.Net(d_dyn, "ReLU").double().eval()
                with torch.no_grad():
                    for p in net.parameters():
                        p.copy_(torch.as_tensor(rng_f1.standard_normal(p.shape) * 0.35))
                ref_A = ref_exact_shapley_net(net, q_dyn)
                ok_c, err_msg, max_e, row_e = validate_contributions(edges_mod, net, q_dyn, ref_A)
                nets.append(net)
                refs.append(ref_A)
                errs.append((ok_c, err_msg, max_e, row_e))
            ref_sep = float(np.max(np.abs(refs[0] - refs[1])))
            dyn_ok = errs[0][0] and errs[1][0] and (ref_sep > 1e-2)
            dyn_details = {
                "net0_max_err": errs[0][2],
                "net1_max_err": errs[1][2],
                "ref_separation": ref_sep,
                "errors": [errs[0][1], errs[1][1]],
            }
        except Exception as exc:
            dyn_details = {"error": str(exc)}
        record(f1, "contributions_dynamic_antibypass", dyn_ok, dyn_details)

        # ------------------------------------------------------------------
        # Family 2: Exact Shapley Edge Cases & Domain Boundary Robustness
        # ------------------------------------------------------------------
        f2 = "F2_exact_shapley_and_boundaries"
        rng_f2 = np.random.default_rng(20002)

        # 2a. Exact Shapley across d=4..11 including zero, single-feature, sparse, dense
        shap_ok = True
        shap_max_err = 0.0
        shap_max_row = 0.0
        shap_err_msg = None
        try:
            for d_s in range(4, 12):
                net = transfer_mod.Net(d_s, "ReLU").double().eval()
                with torch.no_grad():
                    net.fc1.weight.copy_(torch.as_tensor(rng_f2.standard_normal((64, d_s)) * 0.45))
                    net.fc1.bias.copy_(torch.as_tensor(rng_f2.standard_normal(64) * 0.25))
                    net.fc2.weight.copy_(torch.as_tensor(rng_f2.standard_normal((16, 64)) * 0.30))
                    net.fc2.bias.copy_(torch.as_tensor(rng_f2.standard_normal(16) * 0.20))
                    net.fc3.weight.copy_(torch.as_tensor(rng_f2.standard_normal((1, 16)) * 0.50))
                    net.fc3.bias.copy_(torch.as_tensor(rng_f2.standard_normal(1) * 0.20))
                # Row 0: all zero; Row 1: single TF feature; Row 2: single RE feature; Row 3: dense profile
                q = np.zeros((4, d_s), dtype=np.float64)
                q[1, 0] = float(rng_f2.uniform(0.6, 1.8))
                q[2, d_s - 1] = float(rng_f2.uniform(-1.8, -0.6))
                q[3] = rng_f2.standard_normal(d_s) * 1.1
                ok_c, emsg, me, re_ = validate_contributions(edges_mod, net, q)
                shap_max_err = max(shap_max_err, me)
                shap_max_row = max(shap_max_row, re_)
                if not ok_c:
                    shap_ok = False
                    shap_err_msg = f"d={d_s}: {emsg}"
                    break
        except Exception as exc:
            shap_ok = False
            shap_err_msg = f"{exc}\n{traceback.format_exc()}"
        record(f2, "independent_shapley_d4_to_d11", shap_ok, {
            "max_abs_err": shap_max_err,
            "max_row_sum_err": shap_max_row,
            "error": shap_err_msg,
        })

        # 2b. Domain corners, edge parameters, early termination, and input read-only immutability
        boundary_specs = [
            ("corner_d11_k4_n2", dict(d=11, k=4, n=2, burst=0.3, retain=0.55, keep=0.7, smooth=2.0, iso_all=False, act=8, zero_row=True, epochs=3)),
            ("corner_d4_k1_n2_burst0_retain0", dict(d=4, k=1, n=2, burst=0.0, retain=0.0, keep=0.0, smooth=0.0, iso_all=True, act=1, zero_row=True, epochs=2)),
            ("corner_d11_k1_n2_burst1_retain1", dict(d=11, k=1, n=2, burst=1.0, retain=1.0, keep=1.0, smooth=2.0, iso_all=False, act=8, zero_row=False, epochs=6)),
            ("corner_d5_k4_n10_det_trans", dict(d=5, k=4, n=10, burst=0.2, retain=0.5, keep=0.9, smooth=3.0, iso_all=False, act=4, zero_row=True, det_trans=True, epochs=3)),
            ("corner_d6_k4_n2_shift0", dict(d=6, k=4, n=2, burst=0.1, retain=0.7, keep=0.5, smooth=0.5, iso_all=False, act=2, shift0=True, epochs=6)),
        ]
        for bname, bspec in boundary_specs:
            b_ok = True
            b_err = None
            try:
                d_b, k_b, n_b = bspec["d"], bspec["k"], bspec["n"]
                t_b = d_b // 2
                r_b = d_b - t_b
                direction = np.zeros((64, d_b), dtype=np.float64)
                direction[: bspec["act"]] = rng_f2.standard_normal((bspec["act"], d_b)) * 0.5
                motif = np.zeros((r_b, t_b), dtype=np.float64) if bspec.get("iso_all") else np.abs(rng_f2.standard_normal((r_b, t_b)))
                fixed = dict(
                    w=rng_f2.standard_normal((64, d_b)) * 0.2,
                    b=rng_f2.standard_normal(64) * 0.1,
                    v=rng_f2.standard_normal((16, 64)) * 0.25,
                    c=rng_f2.standard_normal(16) * 0.1,
                    u=rng_f2.standard_normal((1, 16)) * 0.4,
                    h=np.zeros(1, dtype=np.float64),
                    direction=direction,
                    precision=np.exp(rng_f2.standard_normal((64, d_b)) * 0.5),
                    motif=motif,
                    smooth=float(bspec["smooth"]),
                    k=np.array(k_b, dtype=np.int64),
                    load=rng_f2.standard_normal((t_b, r_b)) * 0.6,
                    scatter=np.full(r_b, 0.5, dtype=np.float64),
                )
                st = {}
                for ep in range(bspec["epochs"]):
                    tf_arr = rng_f2.standard_normal((n_b, 3, t_b))
                    re_arr = rng_f2.standard_normal((n_b, 3, r_b))
                    if bspec.get("zero_row"):
                        tf_arr[0, 0, :] = 0.0
                        re_arr[0, 1, :] = 0.0
                    if bspec.get("det_trans"):
                        start_v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                        bridge_m = np.eye(6, dtype=np.float64)
                        move_m = np.tile(np.eye(6, dtype=np.float64), (n_b - 1, 1, 1))
                    else:
                        start_v = np.full(6, 1.0 / 6.0)
                        bridge_m = np.eye(6) * 0.5 + 0.5 / 6.0
                        move_m = np.tile(bridge_m, (n_b - 1, 1, 1))
                    shift_m = np.zeros((n_b, 3)) if bspec.get("shift0") else rng_f2.standard_normal((n_b, 3)) * 0.6
                    case_b = dict(fixed)
                    case_b.update(
                        epoch=ep, source=ep % 2, state=st,
                        tf=tf_arr, re=re_arr,
                        y=rng_f2.standard_normal((n_b, 3)) * 0.8,
                        retain=np.full((n_b, 2), float(bspec["retain"]), dtype=np.float64),
                        start=start_v, bridge=bridge_m, move=move_m,
                        keep=np.full(n_b, float(bspec["keep"]), dtype=np.float64),
                        shift=shift_m,
                        cov=np.tile(np.eye(3) * 0.25, (n_b, 1, 1)),
                        burst=np.array(float(bspec["burst"]), dtype=np.float64),
                        query=rng_f2.standard_normal((4, d_b)),
                        programs=np.stack([np.eye(d_b),-np.eye(d_b),np.eye(d_b)]),
                        drive=np.zeros((3,t_b,r_b)), bias=np.zeros((3,3)),
                        alternate=np.full((2,n_b,2),bspec["retain"]),
                        rho=np.linspace(-.9,.9,n_b), scale=np.ones(n_b),
                        tap_shift=-shift_m, echo=np.zeros((n_b,3)),
                    )
                    snap = snapshot_case(case_b)
                    z_raw = transfer_mod.infer(case_b)
                    unch_ok, unch_err = check_case_unchanged(case_b, snap)
                    if not unch_ok:
                        b_ok, b_err = False, f"epoch {ep}: {unch_err}"
                        break
                    z_val, z_err = validate_z(z_raw, d_b, k_b)
                    if z_err is not None:
                        b_ok, b_err = False, f"epoch {ep}: {z_err}"
                        break
            except Exception as exc:
                b_ok = False
                b_err = f"{exc}\n{traceback.format_exc()}"
            record(f2, bname, b_ok, {"error": b_err})

        # ------------------------------------------------------------------
        # Family 3: Causality, Determinism, Interleaving & Contract Ignore Rules
        # ------------------------------------------------------------------
        f3 = "F3_causality_determinism_isolation"
        rng_f3 = np.random.default_rng(30003)
        _, stream_a = generate_stream(rng_f3, REGIME_CONFIGS[1])
        _, stream_b = generate_stream(rng_f3, REGIME_CONFIGS[2])
        _, stream_c = generate_stream(rng_f3, REGIME_CONFIGS[4])

        # 3a. Determinism across intervening target stream
        det_ok = False
        det_max_diff = np.inf
        det_err = None
        try:
            st_a1 = {}
            out_a1 = []
            for rel, _ in stream_a[:4]:
                c = copy.deepcopy(rel)
                c["state"] = st_a1
                out_a1.append(np.array(transfer_mod.infer(c), dtype=np.float64, copy=True))
            # Run intervening stream_c completely
            st_c = {}
            for rel, _ in stream_c:
                c = copy.deepcopy(rel)
                c["state"] = st_c
                _ = transfer_mod.infer(c)
            # Replay stream_a prefix from fresh state
            st_a2 = {}
            out_a2 = []
            for rel, _ in stream_a[:4]:
                c = copy.deepcopy(rel)
                c["state"] = st_a2
                out_a2.append(np.array(transfer_mod.infer(c), dtype=np.float64, copy=True))
            det_max_diff = max(float(np.max(np.abs(x - y))) for x, y in zip(out_a1, out_a2))
            det_ok = det_max_diff <= 1e-12
        except Exception as exc:
            det_err = str(exc)
        record(f3, "determinism_across_intervening_target", det_ok, {"max_diff": det_max_diff, "error": det_err})

        # 3b. Interleaved streams A and B vs solo runs
        inter_ok = False
        inter_max_diff = np.inf
        inter_err = None
        try:
            solo_a, solo_b = [], []
            st_sa, st_sb = {}, {}
            for rel, _ in stream_a:
                c = copy.deepcopy(rel); c["state"] = st_sa
                solo_a.append(np.array(transfer_mod.infer(c), dtype=np.float64, copy=True))
            for rel, _ in stream_b:
                c = copy.deepcopy(rel); c["state"] = st_sb
                solo_b.append(np.array(transfer_mod.infer(c), dtype=np.float64, copy=True))

            int_a, int_b = [], []
            st_ia, st_ib = {}, {}
            for ep in range(6):
                ca = copy.deepcopy(stream_a[ep][0]); ca["state"] = st_ia
                int_a.append(np.array(transfer_mod.infer(ca), dtype=np.float64, copy=True))
                cb = copy.deepcopy(stream_b[ep][0]); cb["state"] = st_ib
                int_b.append(np.array(transfer_mod.infer(cb), dtype=np.float64, copy=True))

            diff_a = max(float(np.max(np.abs(x - y))) for x, y in zip(solo_a, int_a))
            diff_b = max(float(np.max(np.abs(x - y))) for x, y in zip(solo_b, int_b))
            inter_max_diff = max(diff_a, diff_b)
            inter_ok = inter_max_diff <= 1e-12
        except Exception as exc:
            inter_err = str(exc)
        record(f3, "interleaved_stream_isolation", inter_ok, {"max_diff": inter_max_diff, "error": inter_err})

        # 3c. Contract ignore rules: bridge ignored at epoch 0, start ignored at epoch >= 1
        ign_ok = False
        ign_max_diff = np.inf
        ign_err = None
        try:
            st1, st2 = {}, {}
            diffs = []
            for ep in range(3):
                c1 = copy.deepcopy(stream_a[ep][0]); c1["state"] = st1
                c2 = copy.deepcopy(stream_a[ep][0]); c2["state"] = st2
                if ep == 0:
                    c2["bridge"] = np.full((6, 6), 1.0 / 6.0, dtype=np.float64)
                else:
                    c2["start"] = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                if ep < 2:
                    c2["programs"][1:] *= -1
                    c2["drive"] *= -2
                    c2["bias"] *= 2
                    c2["alternate"] = 1.-c2["alternate"]
                z1 = np.array(transfer_mod.infer(c1), dtype=np.float64, copy=True)
                z2 = np.asarray(transfer_mod.infer(c2), dtype=np.float64)
                diffs.append(float(np.max(np.abs(z1 - z2))))
            ign_max_diff = max(diffs)
            ign_ok = ign_max_diff <= 1e-12
        except Exception as exc:
            ign_err = str(exc)
        record(f3, "ignore_unused_exposure_and_registration_fields", ign_ok, {"max_diff": ign_max_diff, "error": ign_err})

        # ------------------------------------------------------------------
        # Families 4-7: Four Adversarial Quantitative Regimes (1280 streams each)
        # ------------------------------------------------------------------
        regime_losses = {}
        regime_all_ok = True
        for rid in (1, 2, 3, 4):
            cfg = REGIME_CONFIGS[rid]
            fam_name = cfg["name"]
            lim = CONTRACT_LIMITS[rid]
            rng_r = np.random.default_rng(REGIME_SEEDS[rid])
            t_r0 = time.perf_counter()

            num = np.zeros(5, dtype=np.float64)
            den = np.zeros(5, dtype=np.float64)
            hard_fail_msg = None
            max_live_shap_err = 0.0
            live_shap_checked = 0

            try:
                for s_idx in range(N_STREAMS_PER_REGIME):
                    if time.perf_counter() - t_start > MAX_WALL_SEC:
                        hard_fail_msg = f"time budget exceeded at regime {rid} stream {s_idx}"
                        break
                    z_true, releases = generate_stream(rng_r, cfg)
                    state = {}
                    d = len(z_true[0])
                    t_dim = d // 2
                    k_val = int(releases[0][0]["k"].item())
                    z_zero = np.zeros(d, dtype=np.float64)

                    for rel, probes in releases:
                        ep = rel["epoch"]
                        case_in = copy.deepcopy(rel)
                        case_in["state"] = state

                        snap = snapshot_case(case_in)
                        z_raw = transfer_mod.infer(case_in)
                        intact, msg = check_case_unchanged(case_in, snap)
                        if not intact or case_in.get("state") is not state or len(case_in)!=len(snap)+1:
                            raise ValueError(msg or "mutated packet")
                        z_hat, z_err = validate_z(z_raw, d, k_val)
                        if z_err is not None:
                            hard_fail_msg = f"stream {s_idx} epoch {ep}: {z_err}"
                            break

                        r_hat, A_hat = compute_readouts_np(rel, z_hat, rel["query"], probes, t_dim)
                        r_true, _ = compute_readouts_np(rel, z_true[ep], rel["query"], probes, t_dim)
                        r_zero, _ = compute_readouts_np(rel, z_zero, rel["query"], probes, t_dim)

                        net_hat = transfer_mod.model(rel, z_hat)
                        ok_c, emsg, me, _ = validate_contributions(edges_mod, net_hat, rel["query"], ref_A=A_hat)
                        max_live_shap_err = max(max_live_shap_err, me)
                        live_shap_checked += 1
                        if not ok_c:
                            hard_fail_msg = f"stream {s_idx} epoch {ep} live contributions: {emsg}"
                            break
                        w_ep = float(ep + 1)
                        for ax in range(5):
                            E = float(np.sum((r_hat[ax] - r_true[ax]) ** 2))
                            B = float(np.sum((r_zero[ax] - r_true[ax]) ** 2))
                            a = STABILIZERS[ax]
                            num[ax] += w_ep * E / (B + a + E)
                            den[ax] += w_ep * B / (2*B + a)

                    if hard_fail_msg is not None:
                        break
            except Exception as exc:
                hard_fail_msg = f"{exc}\n{traceback.format_exc()}"

            dt_r = time.perf_counter() - t_r0
            if hard_fail_msg is not None:
                regime_all_ok = False
                record(fam_name, f"regime_{rid}_hard_execution", False, {
                    "error": hard_fail_msg,
                    "elapsed_sec": round(dt_r, 3),
                })
                for ax, rname in enumerate(READOUT_NAMES):
                    record(fam_name, f"regime_{rid}_{rname}", False, {
                        "loss": None, "limit": float(lim[ax]), "error": "aborted due to hard failure",
                    })
                regime_losses[rid] = np.full(5, np.nan)
            else:
                losses = np.sqrt(num / den)
                regime_losses[rid] = losses
                record(fam_name, f"regime_{rid}_live_shapley_and_polytope", True, {
                    "streams": N_STREAMS_PER_REGIME,
                    "live_shapley_calls": live_shap_checked,
                    "max_live_shapley_err": max_live_shap_err,
                    "elapsed_sec": round(dt_r, 3),
                })
                for ax, rname in enumerate(READOUT_NAMES):
                    val = float(losses[ax])
                    lmt = float(lim[ax])
                    ok_ax = val <= lmt
                    hr = (lmt - val) / lmt * 100.0
                    record(fam_name, f"regime_{rid}_{rname}", ok_ax, {
                        "loss": round(val, 6),
                        "limit": lmt,
                        "headroom_pct": round(hr, 2),
                    })

        # ------------------------------------------------------------------
        # Family 8: Pooled SLA & Resource / Runtime Limits
        # ------------------------------------------------------------------
        f8 = "F8_pooled_sla_and_resources"
        lim_p = CONTRACT_LIMITS["pooled"]
        if regime_all_ok and all(np.all(np.isfinite(regime_losses[rid])) for rid in (1, 2, 3, 4)):
            pooled = np.mean([regime_losses[rid] for rid in (1, 2, 3, 4)], axis=0)
            for ax, rname in enumerate(READOUT_NAMES):
                val = float(pooled[ax])
                lmt = float(lim_p[ax])
                ok_ax = val <= lmt
                hr = (lmt - val) / lmt * 100.0
                record(f8, f"pooled_{rname}", ok_ax, {
                    "loss": round(val, 6),
                    "limit": lmt,
                    "headroom_pct": round(hr, 2),
                })
        else:
            for ax, rname in enumerate(READOUT_NAMES):
                record(f8, f"pooled_{rname}", False, {
                    "loss": None, "limit": float(lim_p[ax]), "error": "incomplete regime losses",
                })
    else:
        f8 = "F8_pooled_sla_and_resources"
        record(f8, "skipped_due_to_import_failure", False, {"error": "could not import workspace modules"})

    # Resource checks always recorded in F8
    elapsed = time.perf_counter() - t_start
    peak_rss_mib = get_peak_rss_mib()
    record("F8_pooled_sla_and_resources", "peak_rss_budget", peak_rss_mib <= MAX_RSS_MIB, {
        "peak_rss_mib": round(peak_rss_mib, 2),
        "limit_mib": MAX_RSS_MIB,
    })
    record("F8_pooled_sla_and_resources", "runtime_budget", elapsed <= MAX_WALL_SEC, {
        "elapsed_sec": round(elapsed, 2),
        "limit_sec": MAX_WALL_SEC,
    })

    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "families": families,
        "cases": cases,
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(REWARD_PATH, "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")

    print(f"Verifier complete: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={elapsed:.1f}s rss={peak_rss_mib:.1f}MiB")


if __name__ == "__main__":
    main()
