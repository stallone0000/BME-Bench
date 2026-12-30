"""Independent Bayes-optimal reference solver and calibration sandbox (Role B blind)."""
import time
import itertools
import numpy as np
import torch
import sys
sys.path.insert(0, "/workspace")
import transfer
import edges


PERMS = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def exact_shapley_reference(net, query):
    """Exact Shapley values over all d! feature orders using 2^d_nz subset collapse."""
    q = np.asarray(query, dtype=np.float64)
    n_q, d = q.shape
    w1 = net.fc1.weight.detach().cpu().numpy().astype(np.float64)
    b1 = net.fc1.bias.detach().cpu().numpy().astype(np.float64)
    w2 = net.fc2.weight.detach().cpu().numpy().astype(np.float64)
    b2 = net.fc2.bias.detach().cpu().numpy().astype(np.float64)
    w3 = net.fc3.weight.detach().cpu().numpy().astype(np.float64)
    b3 = net.fc3.bias.detach().cpu().numpy().astype(np.float64)

    out = np.zeros((n_q, d), dtype=np.float64)
    for qi in range(n_q):
        x = q[qi]
        nz = np.flatnonzero(x != 0.0)
        m = len(nz)
        if m == 0:
            continue
        # Build all 2^m binary masks
        masks = ((np.arange(1 << m, dtype=np.int64)[:, None] >> np.arange(m)) & 1).astype(np.float64)
        # Active input matrix: (2^m, m) * x[nz]
        x_sub = masks * x[nz][None, :]
        # Forward pass using only nz columns of w1
        h1 = np.maximum(x_sub @ w1[:, nz].T + b1[None, :], 0.0)
        h2 = np.maximum(h1 @ w2.T + b2[None, :], 0.0)
        f = (h2 @ w3.T)[:, 0] + b3[0]  # shape (2^m,)

        # Precompute Shapley weights for subset size s in 0..m-1: s! (m-1-s)! / m!
        facts = [1.0]
        for k in range(1, m + 1):
            facts.append(facts[-1] * k)
        w_by_size = np.array([facts[s] * facts[m - 1 - s] / facts[m] for s in range(m)], dtype=np.float64)
        popcount = masks.sum(axis=1).astype(np.int64)

        for idx_j, col_j in enumerate(nz):
            bit = 1 << idx_j
            # Subsets without idx_j
            s_mask = np.arange(1 << m, dtype=np.int64)
            without = s_mask[(s_mask & bit) == 0]
            with_j = without | bit
            weights = w_by_size[popcount[without]]
            out[qi, col_j] = np.dot(weights, f[with_j] - f[without])
    return out


_CAND_CACHE = {}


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


def build_transition_12(mat6, keep_prob):
    """Build 12x12 transition matrix for (pi, pol_idx) where pol_idx=0 -> S=-1, 1 -> S=+1."""
    T = np.empty((12, 12), dtype=np.float64)
    # Off-diagonal pi -> pi': polarity redrawn uniformly (0.5)
    # Diagonal pi -> pi: same polarity gets keep_prob, flip gets 1 - keep_prob
    kp = float(keep_prob)
    fp = 1.0 - kp
    for p1 in range(6):
        row = mat6[p1]
        for p2 in range(6):
            pr = row[p2]
            if p1 == p2:
                T[2 * p1, 2 * p2] = pr * kp
                T[2 * p1, 2 * p2 + 1] = pr * fp
                T[2 * p1 + 1, 2 * p2] = pr * fp
                T[2 * p1 + 1, 2 * p2 + 1] = pr * kp
            else:
                h = 0.5 * pr
                T[2 * p1, 2 * p2] = h
                T[2 * p1, 2 * p2 + 1] = h
                T[2 * p1 + 1, 2 * p2] = h
                T[2 * p1 + 1, 2 * p2 + 1] = h
    return T


def estimate_tf_dist(tf):
    """Estimate (mu, Sigma) of pre-dropout TF from observed non-zero entries with shrinkage toward (0, I)."""
    X = tf.reshape(-1, tf.shape[-1])
    N, t = X.shape
    obs = X != 0.0
    # Prior: standardized -> mu=0, Sigma=I
    mu = np.zeros(t, dtype=np.float64)
    for j in range(t):
        cnt = obs[:, j].sum()
        if cnt >= 2:
            # Shrink mean toward 0 with prior pseudo-count 4
            mu[j] = X[obs[:, j], j].sum() / (cnt + 4.0)
    # Covariance with shrinkage toward I
    cov = np.eye(t, dtype=np.float64)
    for i in range(t):
        m_i = obs[:, i]
        cnt_i = m_i.sum()
        if cnt_i >= 2:
            var_i = np.sum((X[m_i, i] - mu[i]) ** 2)
            cov[i, i] = (var_i + 4.0 * 1.0) / (cnt_i + 4.0)
        for j in range(i + 1, t):
            m_ij = m_i & obs[:, j]
            cnt_ij = m_ij.sum()
            if cnt_ij >= 3:
                c_ij = np.sum((X[m_ij, i] - mu[i]) * (X[m_ij, j] - mu[j])) / (cnt_ij + 4.0)
                cov[i, j] = cov[j, i] = c_ij
    # Ensure strict PSD via eigenvalue floor
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.05)
    cov = (eigvecs * eigvals) @ eigvecs.T
    return mu, cov


def compute_pair_loglik(tf, re, load, scatter, tf_dist=None):
    """Compute exact dropout-aware log p(re_j | tf_i) for all triplets g, slots i, j -> (n, 6)."""
    n, _, t = tf.shape
    r = re.shape[2]
    if tf_dist is None:
        mu_x, cov_x = estimate_tf_dist(tf)
    else:
        mu_x, cov_x = tf_dist
    sc2 = scatter ** 2

    # Precompute conditional x_M | x_O for each (g, i)
    pair_ll = np.zeros((n, 3, 3), dtype=np.float64)
    for g in range(n):
        for i in range(3):
            xi = tf[g, i]
            obs_x = np.flatnonzero(xi != 0.0)
            mis_x = np.flatnonzero(xi == 0.0)
            if len(mis_x) == 0:
                mean_r = xi @ load  # (r,)
                extra_cov = None
            else:
                if len(obs_x) == 0:
                    mu_m = mu_x[mis_x]
                    cov_m = cov_x[np.ix_(mis_x, mis_x)]
                    mean_r = mu_m @ load[mis_x]
                else:
                    coo = cov_x[np.ix_(obs_x, obs_x)]
                    cmo = cov_x[np.ix_(mis_x, obs_x)]
                    cmm = cov_x[np.ix_(mis_x, mis_x)]
                    gain = np.linalg.solve(coo, cmo.T).T  # (|M|, |O|)
                    mu_m = mu_x[mis_x] + gain @ (xi[obs_x] - mu_x[obs_x])
                    cov_m = cmm - gain @ cmo.T
                    cov_m = 0.5 * (cov_m + cov_m.T)
                    mean_r = xi[obs_x] @ load[obs_x] + mu_m @ load[mis_x]
                L_m = load[mis_x]  # (|M|, r)
                extra_cov = L_m.T @ cov_m @ L_m

            for j in range(3):
                rj = re[g, j]
                obs_r = np.flatnonzero(rj != 0.0)
                if len(obs_r) == 0:
                    continue
                diff = rj[obs_r] - mean_r[obs_r]
                if extra_cov is None:
                    pair_ll[g, i, j] = -0.5 * np.sum((diff ** 2) / sc2[obs_r] + np.log(2.0 * np.pi * sc2[obs_r]))
                else:
                    C = extra_cov[np.ix_(obs_r, obs_r)] + np.diag(sc2[obs_r])
                    sign, logdet = np.linalg.slogdet(C)
                    sol = np.linalg.solve(C, diff)
                    pair_ll[g, i, j] = -0.5 * (np.dot(diff, sol) + logdet + len(obs_r) * np.log(2.0 * np.pi))

    perm_ll = np.empty((n, 6), dtype=np.float64)
    for pi_idx, (p0, p1, p2) in enumerate(PERMS):
        perm_ll[:, pi_idx] = pair_ll[:, 0, p0] + pair_ll[:, 1, p1] + pair_ll[:, 2, p2]
    return perm_ll


def eval_f_all_pairs(case, Z):
    """Evaluate f_z(tf[g,i], re[g,j]) for all z in Z -> shape (M, n, 3, 3)."""
    tf = case['tf']
    re = case['re']
    n, _, t = tf.shape
    r = re.shape[2]
    d = t + r
    M = Z.shape[0]
    # Build (n, 3, 3, d)
    X = np.empty((n, 3, 3, d), dtype=np.float64)
    X[:, :, :, :t] = tf[:, :, None, :]
    X[:, :, :, t:] = re[:, None, :, :]
    X_flat = X.reshape(9 * n, d)

    w = case['w']
    b = case['b']
    v = case['v']
    c = case['c']
    u = case['u']
    h = case['h']
    direction = case['direction']

    active = np.flatnonzero(np.any(direction != 0.0, axis=1))
    inactive = np.flatnonzero(~np.any(direction != 0.0, axis=1))

    a0 = X_flat @ w.T + b[None, :]  # (9n, 64)
    h2_base = np.maximum(a0[:, inactive], 0.0) @ v[:, inactive].T + c[None, :]  # (9n, 16)

    a_act_base = a0[:, active]  # (9n, A)
    dir_act = direction[active]  # (A, d)
    # delta[m, x_idx, a] = sum_d X_flat[x_idx, d] * dir_act[a, d] * Z[m, d]
    # Reshape (9n * A, d) @ Z.T -> (9n * A, M) -> transpose -> (M, 9n, A)
    XD = (X_flat[:, None, :] * dir_act[None, :, :]).reshape(9 * n * len(active), d)
    delta = (XD @ Z.T).T.reshape(M, 9 * n, len(active))

    h1_act = np.maximum(a_act_base[None, :, :] + delta, 0.0)  # (M, 9n, A)
    h2 = np.maximum(h2_base[None, :, :] + h1_act @ v[:, active].T, 0.0)  # (M, 9n, 16)
    out = (h2 @ u.T)[..., 0] + h[0]  # (M, 9n)
    return out.reshape(M, n, 3, 3)


def compute_log_prior(case, Z):
    """Exact log prior proportional to -0.5 * penalty(case, z)."""
    direction = case['direction']
    precision = case['precision']
    smooth = float(case['smooth'])
    motif = case['motif']
    L = transfer.graph(motif).detach().cpu().numpy().astype(np.float64)
    G = direction.T @ direction
    diag_ewc = (precision * (direction ** 2)).sum(axis=0)
    Q = np.diag(diag_ewc) + smooth * (L * G)
    pen = np.einsum('mi,ij,mj->m', Z, Q, Z)
    lp = -0.5 * pen
    lp -= lp.max()
    p = np.exp(lp)
    p /= p.sum()
    return np.log(p), p


def bayes_infer(case, mode="exact_pm"):
    """Reference exact Bayesian inference.
    mode:
      'exact_pm'  -> exact joint (z0, z1, pi, S) posterior mean
      'exact_map' -> exact joint posterior marginal MAP (discrete)
    """
    state = case['state']
    epoch = int(case['epoch'])
    source = int(case['source'])
    k = int(np.asarray(case['k']).item())
    n, _, t = case['tf'].shape
    r = case['re'].shape[2]
    d = t + r

    if epoch == 0:
        Z = get_candidates(d, k)
        log_prior, prior = compute_log_prior(case, Z)
        state['Z'] = Z
        state['prior'] = prior
        state['H'] = 0.0
        state['O'] = 0.0
        state['alpha'] = None  # (M, 12) after epoch 0, (M, M, 12) after epoch >= 1
        state['expanded'] = False

    Z = state['Z']
    prior = state['prior']
    M = Z.shape[0]
    H = state['H']
    O = state['O']

    f_grid = eval_f_all_pairs(case, Z)  # (M, n, 3, 3)
    # Rearrange into permutations: (M, n, 6, 3)
    f_perm = np.empty((M, n, 6, 3), dtype=np.float64)
    for pi_idx, (p0, p1, p2) in enumerate(PERMS):
        f_perm[:, :, pi_idx, 0] = f_grid[:, :, 0, p0]
        f_perm[:, :, pi_idx, 1] = f_grid[:, :, 1, p1]
        f_perm[:, :, pi_idx, 2] = f_grid[:, :, 2, p2]

    perm_ll = compute_pair_loglik(case['tf'], case['re'], case['load'], case['scatter'])

    y = case['y']
    retain = case['retain']
    shift = case['shift']
    keep = case['keep']
    cov = case['cov']
    burst = float(np.asarray(case['burst']).item())
    use_burst = burst > 0.0 and burst < 1.0
    log1mb = np.log(1.0 - burst) if burst < 1.0 else -np.inf
    logb_adj = (np.log(burst) - 1.5 * np.log(16.0)) if burst > 0.0 else -np.inf

    for g in range(n):
        a_ret, b_ret = float(retain[g, 0]), float(retain[g, 1])
        H = a_ret * H + (1.0 - a_ret) * source
        O = b_ret * O + (1.0 - b_ret) * H

        # Transition / initialization
        if epoch == 0 and g == 0:
            init12 = np.repeat(0.5 * case['start'], 2)  # (12,)
            alpha_pred = prior[:, None] * init12[None, :]  # (M, 12)
        else:
            if g == 0:
                T12 = build_transition_12(case['bridge'], keep[0])
            else:
                T12 = build_transition_12(case['move'][g - 1], keep[g])
            if not state['expanded']:
                if O > 0.0:
                    # Expand (M, 12) -> (M, M, 12)
                    alpha_cur = state['alpha'][:, None, :] * prior[None, :, None]
                    alpha_pred = alpha_cur @ T12
                    state['expanded'] = True
                else:
                    alpha_pred = state['alpha'] @ T12
            else:
                alpha_pred = state['alpha'] @ T12

        inv_cov = np.linalg.inv(cov[g])  # (3, 3)

        if not state['expanded']:
            # O == 0 -> only z0 enters y
            log_emit = np.empty((M, 12), dtype=np.float64)
            for pi_idx in range(6):
                fg = f_perm[:, g, pi_idx, :]  # (M, 3)
                pll = perm_ll[g, pi_idx]
                for pol_idx, pol in enumerate((-1.0, 1.0)):
                    resid = fg - (y[g] - pol * shift[g])[None, :]  # (M, 3)
                    q = np.einsum('mi,ij,mj->m', resid, inv_cov, resid)
                    if burst == 0.0:
                        ly = -0.5 * q
                    elif burst == 1.0:
                        ly = -0.5 * q / 16.0
                    else:
                        ly = np.logaddexp(log1mb - 0.5 * q, logb_adj - 0.5 * q / 16.0)
                    log_emit[:, 2 * pi_idx + pol_idx] = pll + ly
            m_max = log_emit.max()
            alpha = alpha_pred * np.exp(log_emit - m_max)
        else:
            # Joint (z0, z1, 12)
            log_emit = np.empty((M, M, 12), dtype=np.float64)
            w0 = 1.0 - O
            w1 = O
            for pi_idx in range(6):
                fg = f_perm[:, g, pi_idx, :]  # (M, 3)
                pll = perm_ll[g, pi_idx]
                u1 = w1 * fg  # (M, 3)
                u1_inv = u1 @ inv_cov  # (M, 3)
                B = np.sum(u1_inv * u1, axis=1)  # (M,)
                for pol_idx, pol in enumerate((-1.0, 1.0)):
                    r_vec = y[g] - pol * shift[g]
                    u0 = w0 * fg - r_vec[None, :]  # (M, 3)
                    u0_inv = u0 @ inv_cov  # (M, 3)
                    A = np.sum(u0_inv * u0, axis=1)  # (M,)
                    q = A[:, None] + B[None, :] + 2.0 * (u0_inv @ u1.T)  # (M, M)
                    q = np.maximum(q, 0.0)
                    if burst == 0.0:
                        ly = -0.5 * q
                    elif burst == 1.0:
                        ly = -0.5 * q / 16.0
                    else:
                        ly = np.logaddexp(log1mb - 0.5 * q, logb_adj - 0.5 * q / 16.0)
                    log_emit[:, :, 2 * pi_idx + pol_idx] = pll + ly
            m_max = log_emit.max()
            alpha = alpha_pred * np.exp(log_emit - m_max)

        s_tot = alpha.sum()
        if s_tot > 0.0 and np.isfinite(s_tot):
            alpha /= s_tot
        else:
            alpha = np.full_like(alpha, 1.0 / alpha.size)
        state['alpha'] = alpha

    state['H'] = H
    state['O'] = O

    if not state['expanded']:
        if source == 0:
            post = state['alpha'].sum(axis=1)
        else:
            post = prior.copy()
    else:
        if source == 0:
            post = state['alpha'].sum(axis=(1, 2))
        else:
            post = state['alpha'].sum(axis=(0, 2))
    post /= post.sum()

    if mode == "exact_map":
        return Z[int(np.argmax(post))].copy()
    return post @ Z


if __name__ == "__main__":
    # Quick correctness + speed check
    rng = np.random.default_rng(42)
    for d, k, n in [(6, 2, 5), (7, 2, 5), (8, 2, 6), (6, 3, 5)]:
        t = d // 2
        r = d - t
        Z = get_candidates(d, k)
        case = dict(
            w=rng.standard_normal((64, d)) * 0.25,
            b=rng.standard_normal(64) * 0.1,
            v=rng.standard_normal((16, 64)) * 0.15,
            c=rng.standard_normal(16) * 0.1,
            u=rng.standard_normal((1, 16)) * 0.25,
            h=np.zeros(1),
            direction=np.vstack([rng.standard_normal((4, d)) * 0.2, np.zeros((60, d))]),
            precision=np.exp(rng.standard_normal((64, d)) * 0.3),
            motif=np.abs(rng.standard_normal((r, t))),
            k=np.array(k),
            smooth=1.5,
            load=rng.standard_normal((t, r)) * 0.7,
            scatter=np.full(r, 0.5),
            epoch=0,
            source=0,
            state={},
            tf=rng.standard_normal((n, 3, t)),
            re=rng.standard_normal((n, 3, r)),
            y=rng.standard_normal((n, 3)),
            retain=np.full((n, 2), 0.6),
            shift=rng.standard_normal((n, 3)) * 0.5,
            keep=np.full(n, 0.85),
            start=np.full(6, 1/6),
            bridge=np.eye(6) * 0.7 + 0.05,
            move=np.tile(np.eye(6) * 0.7 + 0.05, (n - 1, 1, 1)),
            cov=np.tile(np.eye(3) * 0.2 + 0.05, (n, 1, 1)),
            burst=np.array(0.15),
            query=rng.standard_normal((4, d)),
        )
        # Verify penalty quadratic form
        p_ref = float(transfer.penalty(case, Z[0]).item())
        L = transfer.graph(case['motif']).detach().cpu().numpy()
        G = case['direction'].T @ case['direction']
        Q = np.diag((case['precision'] * case['direction']**2).sum(axis=0)) + case['smooth'] * (L * G)
        p_fast = float(Z[0] @ Q @ Z[0])
        assert abs(p_ref - p_fast) < 1e-12, f"Penalty mismatch {p_ref} vs {p_fast}"

        # Verify eval_f_all_pairs against transfer.model
        f_fast = eval_f_all_pairs(case, Z[:3])
        with torch.no_grad():
            net0 = transfer.model(case, Z[0])
            x00 = np.concatenate([case['tf'][0, 0], case['re'][0, 0]])
            f_ref = float(net0(torch.as_tensor(x00[None, :])).item())
        assert abs(f_fast[0, 0, 0, 0] - f_ref) < 1e-12, f"f mismatch {f_fast[0,0,0,0]} vs {f_ref}"

        # Verify exact Shapley efficiency
        A = exact_shapley_reference(net0, case['query'])
        with torch.no_grad():
            fx = net0(torch.as_tensor(case['query'])).numpy().ravel()
            f0 = net0(torch.zeros((1, d), dtype=torch.float64)).numpy().ravel()[0]
        assert np.max(np.abs(A.sum(axis=1) - (fx - f0))) < 1e-12

        # Timing for a full 6-release stream
        t0 = time.perf_counter()
        st = {}
        for ep in range(6):
            case['epoch'] = ep
            case['source'] = ep % 2
            case['state'] = st
            z_hat = bayes_infer(case)
        dt = time.perf_counter() - t0
        print(f"d={d}, k={k}, M={len(Z)}, n={n}: 6-release stream = {dt*1000:.2f} ms (896 streams ~ {dt*896:.1f}s)")
