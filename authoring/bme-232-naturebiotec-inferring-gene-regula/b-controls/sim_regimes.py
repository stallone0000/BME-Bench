"""Calibrate 12 independent hidden adversarial regimes for Role B."""
import time
import math
import numpy as np
import torch
import sys
sys.path.insert(0, '/workspace')
sys.path.insert(0, '/controls')
import transfer
import edges
from calibrate import (
    PERMS, CAPS_POOLED, CAPS_HIGH_AMB, CAPS_OTHER, HIGH_AMB_REGIMES, A_STAB,
    exact_shapley_from_params, get_candidates, penalty_quad_matrix,
    exact_posterior, infer_bayes_mean, infer_bayes_map,
)


def make_paired_profiles(rng, n_samples, t, r, motif, rho_tf=0.35, rho_cross=0.50, dropout=0.0):
    """Generate correlated paired (tf, re) standardized pseudo-bulk profiles."""
    # Latent shared factors driving TF and RE correlation + motif coupling
    d = t + r
    # Shared TF factor
    tf_raw = rng.standard_normal((n_samples, t))
    if rho_tf > 0:
        z_shared = rng.standard_normal((n_samples, 1))
        tf = math.sqrt(rho_tf) * z_shared + math.sqrt(1.0 - rho_tf) * tf_raw
    else:
        tf = tf_raw

    # Motif-weighted TF signal into RE
    row_sums = motif.sum(axis=1, keepdims=True)  # (r, 1)
    if np.any(row_sums > 0):
        M_norm = np.where(row_sums > 0, motif / np.maximum(row_sums, 1e-12), 0.0)
        re_from_tf = tf @ M_norm.T
        # Normalize variance of non-isolated rows
        row_var = np.sum(M_norm ** 2, axis=1)
        if rho_tf > 0:
            # approx variance under correlated tf
            row_var = (1.0 - rho_tf) * row_var + rho_tf * (M_norm.sum(axis=1) ** 2)
        scale = np.where(row_var > 1e-12, 1.0 / np.sqrt(np.maximum(row_var, 1e-12)), 0.0)
        re_from_tf = re_from_tf * scale[None, :]
        has_motif = (row_sums[:, 0] > 0).astype(np.float64)
    else:
        re_from_tf = np.zeros((n_samples, r), dtype=np.float64)
        has_motif = np.zeros(r, dtype=np.float64)

    re_ind = rng.standard_normal((n_samples, r))
    # For REs with motif connections, mix tf signal + independent noise; for isolated, mix global shared factor
    z_glob = rng.standard_normal((n_samples, 1))
    re_iso = math.sqrt(0.3 * rho_cross) * z_glob + math.sqrt(1.0 - 0.3 * rho_cross) * re_ind
    re_conn = math.sqrt(rho_cross) * re_from_tf + math.sqrt(1.0 - rho_cross) * re_ind
    re = has_motif[None, :] * re_conn + (1.0 - has_motif[None, :]) * re_iso

    if dropout > 0.0:
        mask = rng.random((n_samples, r)) < dropout
        re = np.where(mask, 0.0, re)
    return tf.astype(np.float64), re.astype(np.float64)


def make_hmm(rng, n, mode):
    """Build (start, move) registration probabilities for various adversarial HMM regimes."""
    if mode == 'sticky':
        start = np.array([0.30, 0.14, 0.14, 0.14, 0.14, 0.14], dtype=np.float64)
        stay = 0.72
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == 'strong_sticky_scrambled':
        start = np.array([0.05, 0.25, 0.25, 0.15, 0.15, 0.15], dtype=np.float64)
        stay = 0.84
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == 'near_uniform':
        start = np.array([0.20, 0.16, 0.16, 0.16, 0.16, 0.16], dtype=np.float64)
        stay = 0.28
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == 'cyclic_drift':
        start = np.array([0.10, 0.30, 0.20, 0.20, 0.10, 0.10], dtype=np.float64)
        move_one = np.full((6, 6), 0.03, dtype=np.float64)
        for i in range(6):
            move_one[i, i] = 0.35
            move_one[i, (i + 1) % 6] = 0.53
        move_one /= move_one.sum(axis=1, keepdims=True)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == 'antidiag_switch':
        start = np.array([0.15, 0.20, 0.20, 0.15, 0.15, 0.15], dtype=np.float64)
        move_one = np.full((6, 6), 0.04, dtype=np.float64)
        for i in range(6):
            move_one[i, 5 - i] = 0.80
        move_one /= move_one.sum(axis=1, keepdims=True)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == 'nonstationary':
        start = rng.dirichlet(np.array([1.2, 2.0, 2.0, 1.5, 1.5, 1.5]))
        move = np.empty((n - 1, 6, 6), dtype=np.float64)
        for g in range(n - 1):
            if g % 2 == 0:
                m = np.full((6, 6), 0.04)
                np.fill_diagonal(m, 0.80)
            else:
                m = np.full((6, 6), 0.04)
                for i in range(6):
                    m[i, (i + 2) % 6] = 0.80
            move[g] = m / m.sum(axis=1, keepdims=True)
    elif mode == 'block_zero':
        # Deterministic zero transitions (tests safe log(0) handling!)
        start = np.array([0.0, 0.4, 0.3, 0.3, 0.0, 0.0], dtype=np.float64)
        move_one = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            move_one[i, i] = 0.65
            move_one[i, (i + 1) % 6] = 0.35
        move = np.tile(move_one, (n - 1, 1, 1))
    else:
        raise ValueError(mode)
    return start, move


def make_cov(rng, n, sigma, rho_cov=0.0, hetero=False):
    cov = np.empty((n, 3, 3), dtype=np.float64)
    for g in range(n):
        if hetero:
            scales = sigma * rng.uniform(0.6, 1.5, size=3)
        else:
            scales = np.full(3, sigma, dtype=np.float64)
        if rho_cov != 0.0:
            r_g = rho_cov if not hetero else rng.uniform(0.5 * rho_cov, rho_cov)
            C = np.full((3, 3), r_g, dtype=np.float64)
            np.fill_diagonal(C, 1.0)
        else:
            C = np.eye(3, dtype=np.float64)
        cov[g] = C * np.outer(scales, scales)
    return cov


def forward_np(w, b, v, c, u, h, X):
    h1 = np.maximum(X @ w.T + b[None, :], 0.0)
    h2 = np.maximum(h1 @ v.T + c[None, :], 0.0)
    return (h2 @ u.T + h[None, :])[:, 0]


def generate_gene(rng, cfg):
    d = cfg['d']
    t = d // 2
    r = d - t
    k = cfg['k']
    n = cfg['n']
    n_act = cfg.get('n_act', 6)

    w = rng.standard_normal((64, d)) * cfg.get('w_scale', 0.28)
    b = rng.standard_normal(64) * cfg.get('b_scale', 0.15)
    v = rng.standard_normal((16, 64)) * cfg.get('v_scale', 0.16)
    c = rng.standard_normal(16) * cfg.get('c_scale', 0.12)
    u = rng.standard_normal((1, 16)) * cfg.get('u_scale', 0.30)
    h = rng.standard_normal(1) * 0.1

    # Direction nonzero in at most 8 hidden rows
    act_rows = rng.choice(64, size=n_act, replace=False)
    direction = np.zeros((64, d), dtype=np.float64)
    dir_scale = cfg.get('dir_scale', 0.45)
    if cfg.get('dir_aligned', False):
        # Correlated columns in direction so motif graph coupling G * L is strong!
        base_vec = rng.standard_normal((n_act, 1))
        signs = rng.choice([-1.0, 1.0], size=(1, d)) if cfg.get('dir_mixed_sign', False) else np.ones((1, d))
        raw = 0.72 * (base_vec * signs) + 0.69 * rng.standard_normal((n_act, d))
        direction[act_rows] = raw * dir_scale
    else:
        base_vec = rng.standard_normal((n_act, 1))
        raw = 0.45 * base_vec + 0.89 * rng.standard_normal((n_act, d))
        direction[act_rows] = raw * dir_scale

    # Precision
    if cfg.get('prec_hetero', False):
        col_prec = np.exp(rng.uniform(-1.0, 1.2, size=(1, d)))
        precision = col_prec * rng.uniform(0.7, 1.3, size=(64, d)) * cfg.get('prec_scale', 0.5)
    else:
        precision = rng.uniform(0.6, 1.4, size=(64, d)) * cfg.get('prec_scale', 0.45)

    # Motif
    motif_mode = cfg.get('motif_mode', 'sparse')
    if motif_mode == 'sparse':
        motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < 0.55)
        if np.all(motif == 0):
            motif[0, 0] = 1.0
    elif motif_mode == 'isolated':
        motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < 0.65)
        # Force at least one isolated TF and one isolated RE
        motif[0, :] = 0.0
        motif[:, 0] = 0.0
    elif motif_mode == 'dense':
        motif = np.abs(rng.standard_normal((r, t))) + 0.3
    elif motif_mode == 'block':
        motif = np.zeros((r, t), dtype=np.float64)
        for i in range(r):
            motif[i, i % t] = rng.uniform(0.8, 2.0)
            if t > 1 and rng.random() < 0.4:
                motif[i, (i + 1) % t] = rng.uniform(0.3, 1.0)
    else:
        motif = np.abs(rng.standard_normal((r, t)))

    smooth = float(cfg.get('smooth', 2.0))

    # Build preliminary dict for penalty
    case = dict(
        w=w, b=b, v=v, c=c, u=u, h=h,
        direction=direction, precision=precision,
        motif=motif, smooth=smooth,
        k=np.array(k, dtype=np.int64),
    )

    # Sample z* EXACTLY from P(z*) \propto exp(-0.5 * penalty(case, z*))
    Z = get_candidates(d, k)
    Q = penalty_quad_matrix(case)
    log_p = -0.5 * np.einsum('mi,ij,mj->m', Z, Q, Z)
    log_p -= np.max(log_p)
    probs = np.exp(log_p)
    probs /= probs.sum()
    z_idx = int(rng.choice(len(Z), p=probs))
    z_star = Z[z_idx].copy()

    # Paired profiles for triplets, query (4), and hidden probes (20)
    rho_tf = cfg.get('rho_tf', 0.35)
    rho_cross = cfg.get('rho_cross', 0.50)
    dropout_obs = cfg.get('dropout_obs', 0.15)
    dropout_eval = cfg.get('dropout_eval', 0.10)

    tf_true, re_true = make_paired_profiles(rng, n * 3, t, r, motif, rho_tf, rho_cross, dropout_obs)
    tf_true = tf_true.reshape(n, 3, t)
    re_true = re_true.reshape(n, 3, r)

    q_tf, q_re = make_paired_profiles(rng, 4, t, r, motif, rho_tf, rho_cross, dropout_eval)
    query = np.concatenate([q_tf, q_re], axis=1)

    p_tf, p_re = make_paired_profiles(rng, 20, t, r, motif, rho_tf, rho_cross, dropout_eval)
    probes = np.concatenate([p_tf, p_re], axis=1)

    # HMM states
    start, move = make_hmm(rng, n, cfg.get('hmm_mode', 'sticky'))
    states = np.empty(n, dtype=np.int64)
    states[0] = int(rng.choice(6, p=start))
    for g in range(n - 1):
        states[g + 1] = int(rng.choice(6, p=move[g, states[g]]))

    # Scramble RE according to registration states
    # perm = PERMS[states[g]]: RNA slot a pairs with recorded RE slot perm[a]
    # So re_rec[g, perm[a]] = re_true[g, a]
    tf_rec = tf_true.copy()
    re_rec = np.empty_like(re_true)
    for g in range(n):
        perm = PERMS[states[g]]
        for a in range(3):
            re_rec[g, perm[a]] = re_true[g, a]

    # True noise-free y on clean paired profiles
    w_star = w + direction * z_star[None, :]
    X_true = np.concatenate([tf_true, re_true], axis=-1).reshape(n * 3, d)
    y_clean = forward_np(w_star, b, v, c, u, h, X_true).reshape(n, 3)

    # Correlated trivariate Gaussian noise + burst damage
    cov = make_cov(rng, n, cfg['sigma'], cfg.get('rho_cov', 0.3), cfg.get('cov_hetero', False))
    burst = float(cfg.get('burst', 0.15))
    y = np.empty((n, 3), dtype=np.float64)
    for g in range(n):
        damaged = rng.random() < burst
        c_g = cov[g] * (16.0 if damaged else 1.0)
        eps = rng.multivariate_normal(np.zeros(3), c_g)
        y[g] = y_clean[g] + eps

    case.update(
        tf=tf_rec, re=re_rec, y=y, cov=cov,
        burst=np.array(burst, dtype=np.float64),
        start=start, move=move, query=query,
    )
    truth = dict(z_star=z_star, probes=probes, states=states)
    return case, truth


def compute_readouts(case, z, probes):
    w = case['w'] + case['direction'] * z[None, :]
    b, v, c, u, h = case['b'], case['v'], case['c'], case['u'], case['h']
    t = case['tf'].shape[2]
    # 1. Transfer
    r_transfer = z
    # 2. Binding (exact match to edges.cosine_similarity_0(w.T)[:t, t:])
    corr = edges.cosine_similarity_0(w.T)[:t, t:]
    # 3 & 4. Exact Shapley at query -> 4 rows + 1 row of 2*mean(abs)
    A = exact_shapley_from_params(w, b, v, c, u, h, case['query'])
    A_tf = A[:, :t]
    A_re = A[:, t:]
    r_tf = np.vstack([A_tf, 2.0 * np.abs(A_tf).mean(axis=0, keepdims=True)])
    r_re = np.vstack([A_re, 2.0 * np.abs(A_re).mean(axis=0, keepdims=True)])
    # 5. Expression on 20 hidden probes
    r_expr = forward_np(w, b, v, c, u, h, probes)
    return (r_transfer, corr, r_tf, r_re, r_expr)


def score_regime(genes, infer_fn):
    num = np.zeros(5, dtype=np.float64)
    den = np.zeros(5, dtype=np.float64)
    for case, truth in genes:
        z_hat = infer_fn(case)
        R_hat = compute_readouts(case, z_hat, truth['probes'])
        R_star = truth['R_star']
        R_zero = truth['R_zero']
        for i in range(5):
            E = float(np.sum((R_hat[i] - R_star[i]) ** 2))
            B = float(np.sum((R_zero[i] - R_star[i]) ** 2))
            w_denom = B + A_STAB[i]
            num[i] += E / w_denom
            den[i] += B / w_denom
    return num / den


# ---------------------------------------------------------------------------
# Alternative / Wrong-control estimators for calibration
# ---------------------------------------------------------------------------
def infer_no_hmm(case):
    """Ignores HMM registration: assumes identity permutation (0,1,2) for all triplets."""
    c2 = dict(case)
    n = case['tf'].shape[0]
    c2['start'] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    m = np.zeros((n - 1, 6, 6))
    m[:, :, 0] = 1.0
    c2['move'] = m
    return infer_bayes_mean(c2)


def infer_no_burst(case):
    """Ignores library damage bursts (sets burst = 0)."""
    c2 = dict(case)
    c2['burst'] = np.array(0.0)
    return infer_bayes_mean(c2)


def infer_no_prior(case):
    """Ignores EWC + motif graph prior (uniform over S(d,k))."""
    c2 = dict(case)
    c2['precision'] = np.zeros_like(case['precision'])
    c2['smooth'] = 0.0
    return infer_bayes_mean(c2)


def infer_indep_triplets(case):
    """Treats each triplet independently with uniform registration prior (ignores HMM move)."""
    c2 = dict(case)
    n = case['tf'].shape[0]
    c2['start'] = np.full(6, 1.0 / 6.0)
    c2['move'] = np.full((n - 1, 6, 6), 1.0 / 6.0)
    return infer_bayes_mean(c2)


def infer_strong_competent_baseline(case):
    """
    Strong competent classical/ML baseline:
    - Uses exact penalty quadratic Q (both EWC + motif graph!)
    - Uses soft independent-triplet registration (or alternating EM with Viterbi path)
    - Uses continuous L-BFGS / alternating projected gradient descent on L1/Linf ball
      with Huber-robustified trivariate Whitened residuals + continuous quadratic prior 0.5 * z^T Q z
    """
    from scipy.optimize import minimize

    w, b, v, c, u, h = case['w'], case['b'], case['v'], case['c'], case['u'], case['h']
    direction = case['direction']
    tf, re, y, cov = case['tf'], case['re'], case['y'], case['cov']
    burst = float(np.asarray(case['burst']).item())
    start, move = case['start'], case['move']
    k = int(np.asarray(case['k']).item())
    n, _, t = tf.shape
    r = re.shape[2]
    d = t + r

    Q = penalty_quad_matrix(case)
    inv_covs = np.linalg.inv(cov)  # (n, 3, 3)

    # Pre-build all (n, 6, 3, d) inputs
    rna_idx = np.arange(3)
    X_all = np.empty((n, 6, 3, d), dtype=np.float64)
    for g in range(n):
        for s in range(6):
            p = PERMS[s]
            X_all[g, s, :, :t] = tf[g]
            X_all[g, s, :, t:] = re[g, p]

    # EM-like alternating:
    # E-step: compute HMM Viterbi / posterior state weights given current z (with exact burst mixture!)
    # M-step: continuous optimization of z in [-1, 1]^d, ||z||_1 <= k minimizing weighted robust NLL + 0.5 z^T Q z
    def project_l1_box(z_vec):
        # Project onto { |z_j| <= 1, sum |z_j| <= k }
        z_c = np.clip(z_vec, -1.0, 1.0)
        if np.sum(np.abs(z_c)) <= k:
            return z_c
        # Bisection on soft-thresholding tau >= 0: clip(|z| - tau, 0, 1)
        lo, hi = 0.0, float(np.max(np.abs(z_vec)))
        a = np.abs(z_vec)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            s = np.sum(np.minimum(np.maximum(a - mid, 0.0), 1.0))
            if s > k:
                lo = mid
            else:
                hi = mid
        return np.sign(z_vec) * np.minimum(np.maximum(a - hi, 0.0), 1.0)

    def eval_f_and_grad(z_vec, X_mat):
        # X_mat: (N, d)
        wz = w + direction * z_vec[None, :]
        pre1 = X_mat @ wz.T + b[None, :]  # (N, 64)
        h1 = np.maximum(pre1, 0.0)
        pre2 = h1 @ v.T + c[None, :]      # (N, 16)
        h2 = np.maximum(pre2, 0.0)
        out = (h2 @ u.T + h[None, :])[:, 0]  # (N,)
        # Backprop wrt z_vec
        g_h2 = (pre2 > 0.0).astype(np.float64) * u[0][None, :]  # (N, 16)
        g_h1 = (g_h2 @ v) * (pre1 > 0.0).astype(np.float64)     # (N, 64)
        # d pre1[i, r] / d z_j = direction[r, j] * X_mat[i, j]
        # J[i, j] = sum_r g_h1[i, r] * direction[r, j] * X_mat[i, j]
        J = (g_h1 @ direction) * X_mat  # (N, d)
        return out, J

    # Initialize z = 0
    z = np.zeros(d, dtype=np.float64)
    log_1mb = math.log(1.0 - burst) if burst < 1.0 else -np.inf
    log_b_norm = (math.log(burst) - 1.5 * math.log(16.0)) if burst > 0.0 else -np.inf
    with np.errstate(divide='ignore'):
        log_start = np.where(start > 0, np.log(start), -np.inf)
        log_move = np.where(move > 0, np.log(move), -np.inf)

    # 3 rounds of Viterbi-EM + continuous L-BFGS-B + L1 projection
    for it in range(3):
        # E-step: exact forward-backward marginal state probs gamma[g, s] at current z
        X_flat = X_all.reshape(-1, d)
        wz = w + direction * z[None, :]
        f_flat = forward_np(wz, b, v, c, u, h, X_flat).reshape(n, 6, 3)
        log_emit = np.empty((n, 6), dtype=np.float64)
        for g in range(n):
            res = y[g][None, :] - f_flat[g]  # (6, 3)
            qf = np.einsum('sa,ab,sb->s', res, inv_covs[g], res)
            t1 = log_1mb - 0.5 * qf
            t2 = log_b_norm - (0.5 / 16.0) * qf
            if burst <= 0.0:
                log_emit[g] = t1
            elif burst >= 1.0:
                log_emit[g] = t2
            else:
                mx = np.maximum(t1, t2)
                log_emit[g] = mx + np.log(np.exp(t1 - mx) + np.exp(t2 - mx))

        # Viterbi decoding for registration path
        dp = np.empty((n, 6), dtype=np.float64)
        ptr = np.zeros((n, 6), dtype=np.int64)
        dp[0] = log_start + log_emit[0]
        for g in range(1, n):
            scores = dp[g - 1][:, None] + log_move[g - 1]
            ptr[g] = np.argmax(scores, axis=0)
            dp[g] = np.max(scores, axis=0) + log_emit[g]
        path = np.empty(n, dtype=np.int64)
        path[-1] = int(np.argmax(dp[-1]))
        for g in range(n - 2, -1, -1):
            path[g] = ptr[g + 1, path[g + 1]]

        X_sel = np.array([X_all[g, path[g]] for g in range(n)], dtype=np.float64)  # (n, 3, d)
        X_sel_flat = X_sel.reshape(n * 3, d)

        # M-step: minimize exact burst-mixture NLL + 0.5 z^T Q z over [-1, 1]^d
        def obj_and_grad(zv):
            f_val, J = eval_f_and_grad(zv, X_sel_flat)
            f_val = f_val.reshape(n, 3)
            J = J.reshape(n, 3, d)
            loss = 0.5 * float(zv @ Q @ zv)
            grad = Q @ zv
            for g in range(n):
                res = y[g] - f_val[g]  # (3,)
                ir = inv_covs[g] @ res
                qf = float(res @ ir)
                t1 = log_1mb - 0.5 * qf
                t2 = log_b_norm - (0.5 / 16.0) * qf
                if burst <= 0.0:
                    loss += 0.5 * qf
                    w_eff = 1.0
                elif burst >= 1.0:
                    loss += (0.5 / 16.0) * qf
                    w_eff = 1.0 / 16.0
                else:
                    mx = max(t1, t2)
                    e1 = math.exp(t1 - mx)
                    e2 = math.exp(t2 - mx)
                    loss -= (mx + math.log(e1 + e2))
                    p1 = e1 / (e1 + e2)
                    w_eff = p1 + (1.0 - p1) / 16.0
                # d(0.5 * res^T inv_cov res) / dz = - (inv_cov res)^T J[g]
                grad -= w_eff * (ir @ J[g])
            return loss, grad

        res_opt = minimize(obj_and_grad, z, jac=True, method='L-BFGS-B',
                           bounds=[(-1.0, 1.0)] * d, options={'maxiter': 25})
        z = project_l1_box(res_opt.x)
    return z


REGIMES = [
    # 1: Baseline balanced multiome
    dict(id=1, name='balanced_multiome', d=6, k=2, n=6, n_act=6,
         dir_scale=0.52, sigma=0.22, rho_cov=0.35, burst=0.14, smooth=2.2,
         hmm_mode='sticky', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse'),
    # 2: Strong sticky scrambled registration
    dict(id=2, name='sticky_scrambled', d=7, k=2, n=7, n_act=6,
         dir_scale=0.52, sigma=0.22, rho_cov=0.30, burst=0.15, smooth=2.2,
         hmm_mode='strong_sticky_scrambled', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.15, motif_mode='sparse'),
    # 3 [HIGH AMB]: Near-uniform HMM + high collinearity
    dict(id=3, name='high_amb_collinear', d=8, k=3, n=5, n_act=7,
         dir_scale=0.48, sigma=0.28, rho_cov=0.40, burst=0.18, smooth=3.0,
         hmm_mode='near_uniform', rho_tf=0.60, rho_cross=0.72, dropout_obs=0.25, motif_mode='dense', dir_aligned=True),
    # 4: Severe library damage bursts
    dict(id=4, name='severe_burst_damage', d=6, k=2, n=8, n_act=6,
         dir_scale=0.52, sigma=0.20, rho_cov=0.60, burst=0.35, smooth=2.0,
         hmm_mode='sticky', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse'),
    # 5: Isolated motif nodes & heterogeneous EWC precision
    dict(id=5, name='isolated_motif_ewc', d=8, k=2, n=6, n_act=6,
         dir_scale=0.52, sigma=0.22, rho_cov=0.30, burst=0.15, smooth=2.5,
         hmm_mode='block_zero', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='isolated', prec_hetero=True),
    # 6 [HIGH AMB]: Heavy ATAC dropout & low sample count
    dict(id=6, name='high_amb_dropout_low_n', d=7, k=3, n=3, n_act=6,
         dir_scale=0.50, sigma=0.26, rho_cov=0.35, burst=0.18, smooth=3.0,
         hmm_mode='strong_sticky_scrambled', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.45, motif_mode='block', dir_aligned=True),
    # 7 [HIGH AMB]: Max combinatorial dimension d=11, k=4
    dict(id=7, name='high_amb_max_dim', d=11, k=4, n=7, n_act=8,
         dir_scale=0.48, sigma=0.26, rho_cov=0.35, burst=0.18, smooth=3.0,
         hmm_mode='sticky', rho_tf=0.45, rho_cross=0.60, dropout_obs=0.25, motif_mode='sparse', dir_aligned=True),
    # 8: Strongly correlated trivariate error covariance
    dict(id=8, name='strong_cov_cyclic', d=7, k=2, n=6, n_act=6,
         dir_scale=0.52, sigma=0.24, rho_cov=0.82, cov_hetero=True, burst=0.18, smooth=2.2,
         hmm_mode='cyclic_drift', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='block'),
    # 9: Dense motif coupling & sign antagonism
    dict(id=9, name='dense_motif_antagonism', d=9, k=3, n=9, n_act=7,
         dir_scale=0.52, sigma=0.24, rho_cov=0.35, burst=0.16, smooth=4.5,
         hmm_mode='sticky', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.20, motif_mode='dense', dir_aligned=True, dir_mixed_sign=True),
    # 10: Ultra-short panel n=2 with anti-diagonal switching
    dict(id=10, name='short_panel_switch', d=5, k=2, n=2, n_act=5,
         dir_scale=0.55, sigma=0.19, rho_cov=0.30, burst=0.12, smooth=2.5,
         hmm_mode='antidiag_switch', rho_tf=0.35, rho_cross=0.50, dropout_obs=0.15, motif_mode='sparse', dir_aligned=True),
    # 11: Minimal dimension d=4, k=1 strong ReLU gating
    dict(id=11, name='min_dim_relu_gating', d=4, k=1, n=4, n_act=4,
         dir_scale=0.56, b_scale=0.35, c_scale=0.25, sigma=0.22, rho_cov=0.40, burst=0.22, smooth=2.5,
         hmm_mode='strong_sticky_scrambled', rho_tf=0.35, rho_cross=0.55, dropout_obs=0.20, motif_mode='dense'),
    # 12: Max length n=10 nonstationary HMM
    dict(id=12, name='long_nonstationary', d=10, k=3, n=10, n_act=8,
         dir_scale=0.50, sigma=0.24, rho_cov=0.45, cov_hetero=True, burst=0.25, smooth=2.5,
         hmm_mode='nonstationary', rho_tf=0.40, rho_cross=0.55, dropout_obs=0.30, motif_mode='sparse', dir_aligned=True),
]


def main():
    n_genes = 32  # fast pilot calibration (128 for final!)
    t0 = time.perf_counter()
    all_regimes = []
    for cfg in REGIMES:
        rng = np.random.default_rng(202600 + cfg['id'] * 97)
        genes = []
        for _ in range(n_genes):
            case, truth = generate_gene(rng, cfg)
            truth['R_star'] = compute_readouts(case, truth['z_star'], truth['probes'])
            truth['R_zero'] = compute_readouts(case, np.zeros(cfg['d']), truth['probes'])
            genes.append((case, truth))
        all_regimes.append((cfg, genes))
    t_gen = time.perf_counter() - t0
    print(f"Generated {len(REGIMES)}x{n_genes} genes in {t_gen:.2f}s")

    solvers = [
        ('exact_bayes_mean', infer_bayes_mean),
        ('exact_bayes_map', infer_bayes_map),
        ('no_hmm_identity', infer_no_hmm),
        ('no_burst', infer_no_burst),
        ('no_prior', infer_no_prior),
        ('indep_triplets', infer_indep_triplets),
        ('strong_competent', infer_strong_competent_baseline),
    ]

    for sname, sfn in solvers:
        ts = time.perf_counter()
        mat = np.zeros((12, 5), dtype=np.float64)
        fails = []
        for idx, (cfg, genes) in enumerate(all_regimes):
            rid = cfg['id']
            L = score_regime(genes, sfn)
            mat[idx] = L
            caps = CAPS_HIGH_AMB if rid in HIGH_AMB_REGIMES else CAPS_OTHER
            if np.any(L > caps):
                fails.append((rid, [i for i in range(5) if L[i] > caps[i]]))
        pooled = mat.mean(axis=0)
        p_fails = [i for i in range(5) if pooled[i] > CAPS_POOLED[i]]
        dt = time.perf_counter() - ts
        headroom = (CAPS_POOLED - pooled) / CAPS_POOLED * 100.0
        print(f"\n=== {sname} ({dt:.2f}s) ===")
        print(f"  Pooled : {np.round(pooled, 3)}  (caps: {CAPS_POOLED})")
        print(f"  Headrm%: {np.round(headroom, 1)}  pooled_fails={p_fails}  regime_fails={len(fails)}")
        if sname == 'exact_bayes_mean':
            for idx, (cfg, _) in enumerate(all_regimes):
                rid = cfg['id']
                caps = CAPS_HIGH_AMB if rid in HIGH_AMB_REGIMES else CAPS_OTHER
                hr = (caps - mat[idx]) / caps * 100.0
                flag = "FAIL" if np.any(mat[idx] > caps) else "ok"
                print(f"    R{rid:02d} ({cfg['name']:22s}): {np.round(mat[idx], 3)}  min_hr={np.min(hr):+5.1f}% [{flag}]")
        else:
            print(f"  Regime fails detail: {fails[:6]}{'...' if len(fails)>6 else ''}")


if __name__ == '__main__':
    main()
