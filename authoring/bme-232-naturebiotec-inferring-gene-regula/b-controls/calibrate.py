"""Independent calibration harness for Role B (blind to solution/)."""
import time
import math
import itertools
import numpy as np
import torch

import sys
sys.path.insert(0, '/workspace')
import transfer
import edges

PERMS = np.array([
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
], dtype=np.int64)

CAPS_POOLED = np.array([0.480, 0.498, 0.427, 0.438, 0.389], dtype=np.float64)
CAPS_HIGH_AMB = np.array([0.680, 0.720, 0.654, 0.699, 0.571], dtype=np.float64)
CAPS_OTHER = np.array([0.580, 0.600, 0.654, 0.699, 0.571], dtype=np.float64)
HIGH_AMB_REGIMES = {3, 6, 7}  # 1-indexed per CONTRACT.md
A_STAB = np.array([1.0, 0.05, 0.06, 0.06, 0.5], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Exact Shapley Values (independent vectorized implementation)
# ---------------------------------------------------------------------------
_SHAP_CACHE = {}

def _shap_tables(d):
    if d in _SHAP_CACHE:
        return _SHAP_CACHE[d]
    n_masks = 1 << d
    masks = np.arange(n_masks, dtype=np.int32)
    bits = ((masks[:, None] >> np.arange(d, dtype=np.int32)[None, :]) & 1).astype(np.float64)
    pop = bits.sum(axis=1).astype(np.int32)
    fact = [math.factorial(i) for i in range(d + 1)]
    denom = float(fact[d])
    # Weight for subset S NOT containing j, with |S| = s: s! (d - s - 1)! / d!
    w_by_s = np.array([fact[s] * fact[d - s - 1] / denom for s in range(d)], dtype=np.float64)
    # Build matrix W of shape (d, n_masks): for feature j, +w(|S|) at mask S|{j}, -w(|S|) at mask S
    W = np.zeros((d, n_masks), dtype=np.float64)
    for j in range(d):
        bit = 1 << j
        s_without = masks[(masks & bit) == 0]
        s_with = s_without | bit
        wts = w_by_s[pop[s_without]]
        W[j, s_with] = wts
        W[j, s_without] = -wts
    _SHAP_CACHE[d] = (bits, W)
    return bits, W


def exact_shapley_from_params(w, b, v, c, u, h, query):
    """Exact Shapley values for 3-layer ReLU MLP at query (Q, d). Pure float64 NumPy."""
    Q, d = query.shape
    bits, W = _shap_tables(d)  # bits: (2^d, d), W: (d, 2^d)
    # X_sub: (Q, 2^d, d) -> reshape to (Q * 2^d, d)
    # Even faster: pre-compute per-column contribution w[:, j] * x[q, j] -> (Q, d, 64),
    # then bits @ contrib -> (Q, 2^d, 64)
    # w is (64, d), query is (Q, d)
    # Let's check memory: for Q=4, 2^11=2048, 8192 * 64 * 8 bytes = 4 MB. Tiny!
    X = (bits[None, :, :] * query[:, None, :]).reshape(-1, d)  # (Q*2^d, d)
    h1 = X @ w.T + b[None, :]
    np.maximum(h1, 0.0, out=h1)
    h2 = h1 @ v.T + c[None, :]
    np.maximum(h2, 0.0, out=h2)
    out = (h2 @ u.T + h[None, :]).reshape(Q, -1)  # (Q, 2^d)
    # shap[q, j] = sum_m W[j, m] * out[q, m]
    return out @ W.T  # (Q, d)


def exact_shapley_net(net, query):
    params = [p.detach().cpu().numpy().astype(np.float64, copy=False) for p in net.parameters()]
    w, b, v, c, u, h = params
    return exact_shapley_from_params(w, b, v, c, u, h, np.asarray(query, dtype=np.float64))


def verify_shapley_bruteforce():
    rng = np.random.default_rng(123)
    for d in (4, 5):
        case = dict(
            w=rng.standard_normal((64, d)) * 0.3,
            b=rng.standard_normal(64) * 0.2,
            v=rng.standard_normal((16, 64)) * 0.2,
            c=rng.standard_normal(16) * 0.2,
            u=rng.standard_normal((1, 16)) * 0.3,
            h=rng.standard_normal(1) * 0.1,
            direction=np.zeros((64, d)),
        )
        q = rng.standard_normal((4, d))
        q[1, 0] = 0.0  # test explicit zero coordinate
        net = transfer.model(case, np.zeros(d))
        fast = exact_shapley_net(net, q)
        # Brute force over all d! permutations
        bf = np.zeros((4, d), dtype=np.float64)
        perms = list(itertools.permutations(range(d)))
        with torch.no_grad():
            for qi in range(4):
                x = q[qi]
                for p in perms:
                    cur = np.zeros(d, dtype=np.float64)
                    prev_val = float(net(torch.as_tensor(cur)).item())
                    for j in p:
                        cur[j] = x[j]
                        new_val = float(net(torch.as_tensor(cur)).item())
                        bf[qi, j] += (new_val - prev_val)
                        prev_val = new_val
            bf /= len(perms)
        err = np.max(np.abs(fast - bf))
        assert err < 1e-13, f"Shapley mismatch d={d}: {err}"
    print("Shapley brute-force verification PASSED (err < 1e-13)")


# ---------------------------------------------------------------------------
# 2. Candidate enumeration & Exact Penalty Matrix Q
# ---------------------------------------------------------------------------
_CAND_CACHE = {}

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
    direction = case['direction']  # (64, d)
    precision = case['precision']  # (64, d)
    motif = case['motif']          # (r, t)
    smooth = float(case['smooth'])
    r, t = motif.shape
    d = t + r
    # Match transfer.graph(motif) identically
    adj = np.zeros((d, d), dtype=np.float64)
    adj[:t, -r:] = motif.T
    adj[-r:, :t] = motif
    deg_raw = adj.sum(axis=1)
    deg_eps = deg_raw + 1e-12
    inv_sqrt = 1.0 / np.sqrt(deg_eps)
    L = (np.diag(deg_raw) - adj) * (inv_sqrt[:, None] * inv_sqrt[None, :])
    G = direction.T @ direction  # (d, d)
    diag_ewc = np.sum(precision * (direction ** 2), axis=0)
    Q = np.diag(diag_ewc) + smooth * (G * L)
    return Q


def verify_penalty_formula():
    rng = np.random.default_rng(456)
    d, t, r = 7, 3, 4
    motif = np.abs(rng.standard_normal((r, t)))
    motif[0, :] = 0.0  # isolated RE
    motif[:, 1] = 0.0  # isolated TF
    case = dict(
        w=rng.standard_normal((64, d)) * 0.2,
        b=rng.standard_normal(64) * 0.1,
        v=rng.standard_normal((16, 64)) * 0.12,
        c=rng.standard_normal(16) * 0.1,
        u=rng.standard_normal((1, 16)) * 0.2,
        h=rng.standard_normal(1) * 0.1,
        direction=np.vstack([rng.standard_normal((8, d)) * 0.4, np.zeros((56, d))]),
        precision=np.exp(rng.standard_normal((64, d)) * 0.5),
        motif=motif,
        smooth=2.5,
    )
    Q = penalty_quad_matrix(case)
    Z = get_candidates(d, 2)[:30]
    for z in Z:
        p_ref = float(transfer.penalty(case, z).item())
        p_fast = float(z @ Q @ z)
        assert abs(p_ref - p_fast) < 1e-12, f"Penalty mismatch: {p_ref} vs {p_fast}"
    print("Penalty quadratic form verification PASSED (err < 1e-12)")


# ---------------------------------------------------------------------------
# 3. Independent Exact Bayes Posterior Solver
# ---------------------------------------------------------------------------
def exact_posterior(case):
    """Compute exact P(z* = z | y, tf, re, ...) over all ternary k-sparse z."""
    w = case['w']
    b = case['b']
    v = case['v']
    c = case['c']
    u = case['u']
    h = case['h']
    direction = case['direction']
    tf = case['tf']      # (n, 3, t)
    re = case['re']      # (n, 3, r)
    y = case['y']        # (n, 3)
    cov = case['cov']    # (n, 3, 3)
    burst = float(np.asarray(case['burst']).item())
    start = case['start']  # (6,)
    move = case['move']    # (n-1, 6, 6)
    k = int(np.asarray(case['k']).item())
    n, _, t = tf.shape
    r = re.shape[2]
    d = t + r

    Z = get_candidates(d, k)  # (M, d)
    M = Z.shape[0]

    # Log prior: -0.5 * z^T Q z
    Q = penalty_quad_matrix(case)
    log_prior = -0.5 * np.einsum('mi,ij,mj->m', Z, Q, Z)
    log_prior -= np.max(log_prior)

    # Identify active hidden rows (<= 8)
    row_nz = np.any(direction != 0.0, axis=1)
    act = np.flatnonzero(row_nz)
    inact = np.flatnonzero(~row_nz)

    # Build all 9n (tf_slot, re_slot) pairs: shape (n, 3, 3, d) -> (9n, d)
    # pair[g, a, b] = [tf[g, a], re[g, b]]
    tf_exp = np.broadcast_to(tf[:, :, None, :], (n, 3, 3, t))
    re_exp = np.broadcast_to(re[:, None, :, :], (n, 3, 3, r))
    X = np.concatenate([tf_exp, re_exp], axis=-1).reshape(n * 9, d)  # (P, d)
    P = X.shape[0]

    # Inactive hidden contribution to layer 2 pre-activation: (P, 16)
    if inact.size > 0:
        h1_inact = np.maximum(X @ w[inact].T + b[inact][None, :], 0.0)  # (P, |inact|)
        base_h2 = h1_inact @ v[:, inact].T + c[None, :]  # (P, 16)
    else:
        base_h2 = np.broadcast_to(c[None, :], (P, 16)).copy()

    # Active hidden contribution:
    # For each pair p, active row a, candidate m:
    # pre1[p, a, m] = (X[p] @ w[a] + b[a]) + sum_j (X[p, j] * dir[a, j]) * Z[m, j]
    if act.size > 0:
        base_act = X @ w[act].T + b[act][None, :]  # (P, A)
        # coeff[p, a, j] = X[p, j] * dir[a, j]
        coeff = X[:, None, :] * direction[act][None, :, :]  # (P, A, d)
        A_cnt = act.size
        v_act = v[:, act]  # (16, A)
        u_flat = u[0]      # (16,)
        h_val = float(h[0])
        # Chunk over M if large to stay cache-friendly & low memory
        preds = np.empty((P, M), dtype=np.float64)
        chunk = 1024
        coeff_2d = coeff.reshape(P * A_cnt, d)
        for m0 in range(0, M, chunk):
            m1 = min(M, m0 + chunk)
            mc = m1 - m0
            delta = (coeff_2d @ Z[m0:m1].T).reshape(P, A_cnt, mc)  # (P, A, mc)
            h1_act = np.maximum(base_act[:, :, None] + delta, 0.0)  # (P, A, mc)
            # h2[p, j, m] = base_h2[p, j] + sum_a v_act[j, a] * h1_act[p, a, m]
            h2 = base_h2[:, :, None] + np.einsum('ja,pam->pjm', v_act, h1_act)
            np.maximum(h2, 0.0, out=h2)
            preds[:, m0:m1] = np.einsum('j,pjm->pm', u_flat, h2) + h_val
    else:
        h2 = np.maximum(base_h2, 0.0)
        p0 = h2 @ u[0] + float(h[0])
        preds = np.broadcast_to(p0[:, None], (P, M)).copy()

    # Reshape preds to (n, 3, 3, M): preds[g, rna_slot, re_slot, m]
    preds = preds.reshape(n, 3, 3, M)

    # Compute log emission probabilities for each triplet g, perm s in 0..5, candidate m
    # For perm p = PERMS[s]: RNA slots (0,1,2) pair with RE slots (p[0], p[1], p[2])
    # Emission likelihood:
    # (1 - burst) * N(r; 0, cov[g]) + burst * N(r; 0, 16 * cov[g])
    # Note: log N(r; 0, cov) = -0.5 * (3 log(2pi) + logdet(cov) + q)
    #       log N(r; 0, 16*cov) = -0.5 * (3 log(2pi) + logdet(cov) + 3 log(16) + q/16)
    # Dropping constant -0.5*(3 log(2pi) + logdet(cov)) (constant across s and m!):
    # log_emit = log( (1-b) * exp(-0.5*q) + b * (1/64) * exp(-q/32) )
    log_1mb = math.log(1.0 - burst) if burst < 1.0 else -np.inf
    log_b_norm = (math.log(burst) - 1.5 * math.log(16.0)) if burst > 0.0 else -np.inf

    rna_idx = np.arange(3)
    log_emit = np.empty((n, 6, M), dtype=np.float64)
    for g in range(n):
        inv_cov = np.linalg.inv(cov[g])  # (3, 3)
        # Assemble predicted y for all 6 perms: shape (6, 3, M)
        f_g = preds[g, rna_idx[None, :], PERMS, :]  # (6, 3, M)
        resid = y[g][None, :, None] - f_g           # (6, 3, M)
        # Quadratic form q[s, m] = resid[s, :, m]^T inv_cov resid[s, :, m]
        q_form = np.einsum('sam,ab,sbm->sm', resid, inv_cov, resid)
        t1 = log_1mb - 0.5 * q_form
        t2 = log_b_norm - (0.5 / 16.0) * q_form
        if burst <= 0.0:
            log_emit[g] = t1
        elif burst >= 1.0:
            log_emit[g] = t2
        else:
            mx = np.maximum(t1, t2)
            log_emit[g] = mx + np.log(np.exp(t1 - mx) + np.exp(t2 - mx))

    # Forward algorithm over HMM length n in log-space
    with np.errstate(divide='ignore'):
        log_start = np.where(start > 0, np.log(start), -np.inf)  # (6,)
        log_move = np.where(move > 0, np.log(move), -np.inf)     # (n-1, 6, 6)

    # alpha: (6, M)
    alpha = log_start[:, None] + log_emit[0]
    for g in range(n - 1):
        # next_alpha[j, m] = logsumexp_i (alpha[i, m] + log_move[g, i, j]) + log_emit[g+1, j, m]
        # Shape (6, 6, M)
        tmp = alpha[:, None, :] + log_move[g][:, :, None]
        mx = np.max(tmp, axis=0)
        # handle -inf safely
        finite = np.isfinite(mx)
        lse = np.full((6, M), -np.inf, dtype=np.float64)
        if np.any(finite):
            with np.errstate(invalid='ignore'):
                s = np.sum(np.exp(tmp - mx[None, :, :]), axis=0)
            lse = np.where(finite, mx + np.log(s), -np.inf)
        alpha = lse + log_emit[g + 1]

    mx_final = np.max(alpha, axis=0)
    log_lik = mx_final + np.log(np.sum(np.exp(alpha - mx_final[None, :]), axis=0))

    log_post = log_prior + log_lik
    log_post -= np.max(log_post)
    post = np.exp(log_post)
    post /= np.sum(post)
    return Z, post


def infer_bayes_mean(case):
    Z, post = exact_posterior(case)
    return post @ Z


def infer_bayes_map(case):
    Z, post = exact_posterior(case)
    return Z[int(np.argmax(post))]


if __name__ == '__main__':
    verify_shapley_bruteforce()
    verify_penalty_formula()
    # Timing test on worst case d=11, k=4, n=10
    rng = np.random.default_rng(999)
    d, t, r, k, n = 11, 5, 6, 4, 10
    case = dict(
        w=rng.standard_normal((64, d)) * 0.25,
        b=rng.standard_normal(64) * 0.1,
        v=rng.standard_normal((16, 64)) * 0.15,
        c=rng.standard_normal(16) * 0.1,
        u=rng.standard_normal((1, 16)) * 0.25,
        h=np.zeros(1),
        direction=np.vstack([rng.standard_normal((8, d)) * 0.5, np.zeros((56, d))]),
        precision=np.ones((64, d)),
        motif=np.abs(rng.standard_normal((r, t))) * 0.5,
        smooth=1.5,
        k=np.array(k),
        tf=rng.standard_normal((n, 3, t)),
        re=rng.standard_normal((n, 3, r)),
        y=rng.standard_normal((n, 3)),
        cov=np.tile(np.eye(3) * 0.1, (n, 1, 1)),
        burst=np.array(0.15),
        start=np.full(6, 1/6),
        move=np.full((n-1, 6, 6), 1/6),
        query=rng.standard_normal((4, d)),
    )
    t0 = time.perf_counter()
    z = infer_bayes_mean(case)
    t1 = time.perf_counter()
    net = transfer.model(case, z)
    sh = exact_shapley_net(net, case['query'])
    t2 = time.perf_counter()
    print(f"Worst case d=11, k=4, n=10: infer={1000*(t1-t0):.1f} ms, shapley={1000*(t2-t1):.1f} ms, ||z||_1={np.sum(np.abs(z)):.3f}")
