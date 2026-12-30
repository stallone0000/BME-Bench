"""Calibration harness for designing 4 independent adversarial hidden regimes (Role B blind)."""
import time
import numpy as np
import torch
import sys
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/work")
import transfer
import edges
from bayes_ref import (
    PERMS,
    exact_shapley_reference,
    get_candidates,
    compute_log_prior,
    bayes_infer,
    eval_f_all_pairs,
    build_transition_12,
    compute_pair_loglik,
)

# Exact published SLA limits from CONTRACT.md
CONTRACT_LIMITS = {
    1: np.array([0.568, 0.621, 0.556, 0.581, 0.515]),
    2: np.array([0.431, 0.474, 0.415, 0.442, 0.371]),
    3: np.array([0.497, 0.545, 0.468, 0.497, 0.445]),
    4: np.array([0.353, 0.377, 0.329, 0.345, 0.315]),
    "pooled": np.array([0.454, 0.495, 0.434, 0.453, 0.404]),
}
STABILIZERS = np.array([1.0, 0.05, 0.16, 0.16, 0.5], dtype=np.float64)


def make_corr_matrix(rng, size, rho):
    """Build AR(1) or equicorrelated positive definite correlation matrix."""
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
    """Build 6x6 stochastic transition matrix with sticky diagonal and optional exact zeros."""
    M = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        stay = rng.uniform(stay_lo, stay_hi)
        M[i, i] = stay
        others = [j for j in range(6) if j != i]
        weights = rng.dirichlet(np.ones(5))
        if zero_prob > 0.0:
            mask = rng.random(5) >= zero_prob
            if not np.any(mask):
                mask[rng.integers(5)] = True
            weights = weights * mask
            weights /= weights.sum()
        for j, w in zip(others, weights):
            M[i, j] = (1.0 - stay) * w
    return M


def sample_profiles(rng, num_rows, t, r, load, scatter, tf_cov, dropout_rate):
    """Sample paired (tf, re) profiles before scrambling, then apply independent dropout."""
    L_tf = np.linalg.cholesky(tf_cov)
    tf_raw = rng.standard_normal((num_rows, t)) @ L_tf.T
    re_raw = tf_raw @ load + rng.standard_normal((num_rows, r)) * scatter[None, :]
    if dropout_rate > 0.0:
        tf_drop = rng.random(tf_raw.shape) < dropout_rate
        re_drop = rng.random(re_raw.shape) < dropout_rate
        tf_obs = np.where(tf_drop, 0.0, tf_raw)
        re_obs = np.where(re_drop, 0.0, re_raw)
    else:
        tf_obs = tf_raw
        re_obs = re_raw
    return tf_obs, re_obs


def eval_net_np(case, z, X):
    """Fast exact NumPy forward pass matching transfer.model(case, z)."""
    w1 = case['w'] + case['direction'] * z[None, :]
    h1 = np.maximum(X @ w1.T + case['b'][None, :], 0.0)
    h2 = np.maximum(h1 @ case['v'].T + case['c'][None, :], 0.0)
    return (h2 @ case['u'].T)[:, 0] + case['h'][0]


def compute_readouts(case, z, query, probes, t):
    """Compute the 5 readouts defined in CONTRACT.md for a given z."""
    with torch.no_grad():
        net = transfer.model(case, z)
        A = exact_shapley_reference(net, query)  # (4, d)
        bind, _, _ = edges.network(net, A, t)
    tf_A = A[:, :t]
    re_A = A[:, t:]
    tf_edges = np.vstack([tf_A, 2.0 * np.abs(tf_A).mean(axis=0, keepdims=True)])
    re_edges = np.vstack([re_A, 2.0 * np.abs(re_A).mean(axis=0, keepdims=True)])
    expr = eval_net_np(case, z, probes)
    return (z.copy(), bind, tf_edges, re_edges, expr)


def generate_stream(rng, cfg):
    """Generate a complete 6-release stream strictly obeying CONTRACT.md."""
    dk_choices = cfg["dk_choices"]
    d, k = dk_choices[int(rng.integers(len(dk_choices)))]
    t = d // 2
    r = d - t
    n_lo, n_hi = cfg["n_range"]

    # Atlas parameters
    w = rng.standard_normal((64, d)) * cfg.get("w_scale", 0.45)
    b = rng.standard_normal(64) * 0.15
    v = rng.standard_normal((16, 64)) * 0.25
    c = rng.standard_normal(16) * 0.10
    u = rng.standard_normal((1, 16)) * 0.45
    h = rng.standard_normal(1) * 0.10

    # direction nonzero in 1..8 hidden rows
    n_act = int(rng.integers(cfg["act_lo"], cfg["act_hi"] + 1))
    act_rows = rng.choice(64, size=n_act, replace=False)
    direction = np.zeros((64, d), dtype=np.float64)
    direction[act_rows] = rng.standard_normal((n_act, d)) * cfg["dir_scale"]

    # Precision and motif graph
    precision = np.exp(rng.normal(cfg.get("prec_mu", 0.0), cfg.get("prec_sd", 0.8), size=(64, d)))
    motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < cfg.get("motif_density", 0.75))
    if rng.random() < cfg.get("isolated_prob", 0.15):
        motif[rng.integers(r), :] = 0.0
    smooth = float(rng.uniform(*cfg["smooth_range"]))

    # Load and scatter
    load = rng.standard_normal((t, r)) * cfg["load_scale"]
    scatter = rng.uniform(*cfg["scatter_range"], size=r)

    fixed = dict(
        w=w, b=b, v=v, c=c, u=u, h=h,
        direction=direction, precision=precision, motif=motif,
        smooth=smooth, k=np.array(k, dtype=np.int64),
        load=load, scatter=scatter,
    )

    # Sample z0, z1 independently from exact prior proportional to exp(-0.5 * penalty)
    Z = get_candidates(d, k)
    _, prior = compute_log_prior(fixed, Z)
    z0 = Z[int(rng.choice(len(Z), p=prior))]
    z1 = Z[int(rng.choice(len(Z), p=prior))]
    z_true = [z0, z1]

    # Stream-level latent state
    H = 0.0
    O = 0.0
    prev_pi = None
    prev_S = None

    releases = []
    for epoch in range(6):
        source = epoch % 2
        n = int(rng.integers(n_lo, n_hi + 1))

        # Panel-specific TF correlation and dropout
        tf_rho = rng.uniform(*cfg["tf_rho_range"])
        tf_cov = make_corr_matrix(rng, t, tf_rho)
        drop_obs = rng.uniform(*cfg["drop_range"])

        # Eval panel (4 queries + 20 probes) from separate panel with same conditional law
        eval_rho = rng.uniform(*cfg["tf_rho_range"])
        eval_tf_cov = make_corr_matrix(rng, t, eval_rho)
        drop_eval = rng.uniform(*cfg["eval_drop_range"])
        q_tf, q_re = sample_profiles(rng, 24, t, r, load, scatter, eval_tf_cov, drop_eval)
        eval_X = np.concatenate([q_tf, q_re], axis=1)
        query = eval_X[:4].copy()
        probes = eval_X[4:].copy()

        # Observation panel profiles (3n paired profiles)
        obs_tf, obs_re = sample_profiles(rng, 3 * n, t, r, load, scatter, tf_cov, drop_obs)
        obs_tf = obs_tf.reshape(n, 3, t)
        obs_re_paired = obs_re.reshape(n, 3, r)

        # Transitions & calibration
        start = rng.dirichlet(np.full(6, cfg.get("start_conc", 1.5)))
        bridge = make_sticky_transition(rng, *cfg["bridge_stay"], zero_prob=cfg.get("zero_trans_prob", 0.0))
        move = np.stack([
            make_sticky_transition(rng, *cfg["move_stay"], zero_prob=cfg.get("zero_trans_prob", 0.0))
            for _ in range(n - 1)
        ], axis=0)
        retain = rng.uniform(*cfg["retain_range"], size=(n, 2))
        keep = rng.uniform(*cfg["keep_range"], size=n)
        shift = rng.standard_normal((n, 3)) * cfg["shift_scale"]
        burst_val = float(rng.uniform(*cfg["burst_range"]))

        # Covariances (3x3 PD)
        cov = np.empty((n, 3, 3), dtype=np.float64)
        for g in range(n):
            sd = rng.uniform(*cfg["noise_sd_range"], size=3)
            rho_c = rng.uniform(*cfg["cov_rho_range"])
            C3 = make_corr_matrix(rng, 3, rho_c)
            cov[g] = C3 * np.outer(sd, sd)

        # Simulate latent (pi, S), carryover (H, O), scrambling, and y
        re_recorded = np.empty_like(obs_re_paired)
        y = np.empty((n, 3), dtype=np.float64)

        for g in range(n):
            a_ret, b_ret = retain[g, 0], retain[g, 1]
            H = a_ret * H + (1.0 - a_ret) * source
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

            # Scramble RE: RNA slot i pairs to recorded RE slot perm[i]
            # So recorded RE slot perm[i] receives obs_re_paired[g, i]
            perm = PERMS[pi]
            for i in range(3):
                re_recorded[g, perm[i]] = obs_re_paired[g, i]

            # Matched profiles in RNA order
            X_matched = np.concatenate([obs_tf[g], obs_re_paired[g]], axis=1)  # (3, d)
            f0 = eval_net_np(fixed, z0, X_matched)
            f1 = eval_net_np(fixed, z1, X_matched)
            mu_y = (1.0 - O) * f0 + O * f1 + S * shift[g]
            is_burst = rng.random() < burst_val
            cov_g = (16.0 * cov[g]) if is_burst else cov[g]
            err = rng.multivariate_normal(np.zeros(3), cov_g)
            y[g] = mu_y + err

        rel = dict(fixed)
        rel.update(
            epoch=epoch, source=source,
            tf=obs_tf, re=re_recorded, y=y,
            retain=retain, start=start, bridge=bridge, move=move,
            keep=keep, shift=shift, cov=cov, burst=np.array(burst_val, dtype=np.float64),
            query=query,
        )
        releases.append((rel, probes))

    return z_true, releases


def eval_solver_on_regime(streams, solver_fn):
    """Evaluate solver_fn(case) on pre-generated streams -> 5 readout losses."""
    num = np.zeros(5, dtype=np.float64)
    den = np.zeros(5, dtype=np.float64)
    for z_true, releases in streams:
        state = {}
        d = len(z_true[0])
        t = d // 2
        z0_vec = np.zeros(d, dtype=np.float64)
        for rel, probes in releases:
            epoch = rel['epoch']
            source = rel['source']
            case = dict(rel)
            case['state'] = state
            z_hat = np.asarray(solver_fn(case), dtype=np.float64)
            r_hat = compute_readouts(rel, z_hat, rel['query'], probes, t)
            r_true = compute_readouts(rel, z_true[source], rel['query'], probes, t)
            r_zero = compute_readouts(rel, z0_vec, rel['query'], probes, t)
            w_ep = float(epoch + 1)
            for idx in range(5):
                E = float(np.sum((r_hat[idx] - r_true[idx]) ** 2))
                B = float(np.sum((r_zero[idx] - r_true[idx]) ** 2))
                a = STABILIZERS[idx]
                num[idx] += w_ep * E / (B + a)
                den[idx] += w_ep * B / (B + a)
    return np.sqrt(num / den)


# Strong competent baselines for discrimination checking during calibration
def solver_decoupled_plugin(case):
    """Strong baseline: exact 12-state HMM + burst + cov + dropout + prior + PM,
    but DECOUPLED (z0, z1): plugs in previous context's posterior mean z_other instead of joint (z0, z1)."""
    state = case['state']
    epoch = int(case['epoch'])
    source = int(case['source'])
    k = int(np.asarray(case['k']).item())
    n, _, t = case['tf'].shape
    r = case['re'].shape[2]
    d = t + r
    if epoch == 0:
        Z = get_candidates(d, k)
        _, prior = compute_log_prior(case, Z)
        state['Z'] = Z
        state['prior'] = prior
        state['H'] = 0.0
        state['O'] = 0.0
        state['p_z'] = [prior.copy(), prior.copy()]
        state['z_hat'] = [prior @ Z, prior @ Z]
        state['s_dist'] = None

    Z = state['Z']
    M = Z.shape[0]
    H = state['H']
    O = state['O']
    f_grid = eval_f_all_pairs(case, Z)
    f_perm = np.empty((M, n, 6, 3), dtype=np.float64)
    for pi_idx, (p0, p1, p2) in enumerate(PERMS):
        f_perm[:, :, pi_idx, 0] = f_grid[:, :, 0, p0]
        f_perm[:, :, pi_idx, 1] = f_grid[:, :, 1, p1]
        f_perm[:, :, pi_idx, 2] = f_grid[:, :, 2, p2]
    # Also compute f at point-plugin other context
    other = 1 - source
    f_other_grid = eval_f_all_pairs(case, state['z_hat'][other][None, :])[0]  # (n, 3, 3)
    f_other_perm = np.empty((n, 6, 3), dtype=np.float64)
    for pi_idx, (p0, p1, p2) in enumerate(PERMS):
        f_other_perm[:, pi_idx, 0] = f_other_grid[:, 0, p0]
        f_other_perm[:, pi_idx, 1] = f_other_grid[:, 1, p1]
        f_other_perm[:, pi_idx, 2] = f_other_grid[:, 2, p2]

    perm_ll = compute_pair_loglik(case['tf'], case['re'], case['load'], case['scatter'])
    y = case['y']
    retain = case['retain']
    shift = case['shift']
    keep = case['keep']
    cov = case['cov']
    burst = float(np.asarray(case['burst']).item())
    log1mb = np.log(1.0 - burst) if burst < 1.0 else -np.inf
    logb_adj = (np.log(burst) - 1.5 * np.log(16.0)) if burst > 0.0 else -np.inf

    # Joint over (z_source, s_g) only! (M, 12)
    if state['s_dist'] is None:
        alpha = state['p_z'][source][:, None] * np.repeat(0.5 * case['start'], 2)[None, :]
    else:
        alpha = state['p_z'][source][:, None] * state['s_dist'][None, :]

    for g in range(n):
        a_ret, b_ret = float(retain[g, 0]), float(retain[g, 1])
        H = a_ret * H + (1.0 - a_ret) * source
        O = b_ret * O + (1.0 - b_ret) * H
        if not (epoch == 0 and g == 0):
            T12 = build_transition_12(case['bridge'], keep[0]) if g == 0 else build_transition_12(case['move'][g - 1], keep[g])
            alpha = alpha @ T12
        inv_cov = np.linalg.inv(cov[g])
        w_self = (1.0 - O) if source == 0 else O
        w_other = O if source == 0 else (1.0 - O)
        log_emit = np.empty((M, 12), dtype=np.float64)
        for pi_idx in range(6):
            fg = f_perm[:, g, pi_idx, :]
            fo = f_other_perm[g, pi_idx, :]
            pll = perm_ll[g, pi_idx]
            for pol_idx, pol in enumerate((-1.0, 1.0)):
                resid = w_self * fg + (w_other * fo - (y[g] - pol * shift[g]))[None, :]
                q = np.einsum('mi,ij,mj->m', resid, inv_cov, resid)
                if burst == 0.0:
                    ly = -0.5 * q
                elif burst == 1.0:
                    ly = -0.5 * q / 16.0
                else:
                    ly = np.logaddexp(log1mb - 0.5 * q, logb_adj - 0.5 * q / 16.0)
                log_emit[:, 2 * pi_idx + pol_idx] = pll + ly
        alpha = alpha * np.exp(log_emit - log_emit.max())
        s = alpha.sum()
        alpha = alpha / s if s > 0 else np.full_like(alpha, 1.0 / alpha.size)

    state['H'] = H
    state['O'] = O
    p_self = alpha.sum(axis=1)
    p_self /= p_self.sum()
    state['p_z'][source] = p_self
    state['s_dist'] = alpha.sum(axis=0)
    state['s_dist'] /= state['s_dist'].sum()
    z_out = p_self @ Z
    state['z_hat'][source] = z_out
    return z_out


def solver_reset_hmm(case):
    """Strong baseline: exact joint (z0, z1) + PM + burst + cov + dropout + prior,
    but ignores Markov transitions across triplets/releases (uniform pi, S per triplet)."""
    state = case['state']
    epoch = int(case['epoch'])
    source = int(case['source'])
    k = int(np.asarray(case['k']).item())
    n, _, t = case['tf'].shape
    r = case['re'].shape[2]
    d = t + r
    if epoch == 0:
        Z = get_candidates(d, k)
        _, prior = compute_log_prior(case, Z)
        state['Z'] = Z
        state['prior'] = prior
        state['H'] = 0.0
        state['O'] = 0.0
        state['log_p'] = np.log(prior)
        state['expanded'] = False
    Z = state['Z']
    M = Z.shape[0]
    H, O = state['H'], state['O']
    f_grid = eval_f_all_pairs(case, Z)
    f_perm = np.empty((M, n, 6, 3), dtype=np.float64)
    for pi_idx, (p0, p1, p2) in enumerate(PERMS):
        f_perm[:, :, pi_idx, 0] = f_grid[:, :, 0, p0]
        f_perm[:, :, pi_idx, 1] = f_grid[:, :, 1, p1]
        f_perm[:, :, pi_idx, 2] = f_grid[:, :, 2, p2]
    perm_ll = compute_pair_loglik(case['tf'], case['re'], case['load'], case['scatter'])
    y, retain, shift, cov = case['y'], case['retain'], case['shift'], case['cov']
    burst = float(np.asarray(case['burst']).item())
    log1mb = np.log(1.0 - burst) if burst < 1.0 else -np.inf
    logb_adj = (np.log(burst) - 1.5 * np.log(16.0)) if burst > 0.0 else -np.inf
    for g in range(n):
        H = retain[g, 0] * H + (1.0 - retain[g, 0]) * source
        O = retain[g, 1] * O + (1.0 - retain[g, 1]) * H
        if not state['expanded'] and O > 0.0:
            state['log_p'] = state['log_p'][:, None] + np.log(state['prior'])[None, :]
            state['expanded'] = True
        inv_cov = np.linalg.inv(cov[g])
        if not state['expanded']:
            le = np.empty((M, 12), dtype=np.float64)
            for pi_idx in range(6):
                fg = f_perm[:, g, pi_idx, :]
                pll = perm_ll[g, pi_idx]
                for pol_idx, pol in enumerate((-1.0, 1.0)):
                    resid = fg - (y[g] - pol * shift[g])[None, :]
                    q = np.einsum('mi,ij,mj->m', resid, inv_cov, resid)
                    ly = np.logaddexp(log1mb - 0.5 * q, logb_adj - 0.5 * q / 16.0) if (0 < burst < 1) else (-0.5 * q if burst == 0 else -0.5 * q / 16.0)
                    le[:, 2 * pi_idx + pol_idx] = pll + ly
            mx = le.max(axis=1)
            state['log_p'] = state['log_p'] + mx + np.log(np.exp(le - mx[:, None]).sum(axis=1))
        else:
            le = np.empty((M, M, 12), dtype=np.float64)
            w0, w1 = 1.0 - O, O
            for pi_idx in range(6):
                fg = f_perm[:, g, pi_idx, :]
                pll = perm_ll[g, pi_idx]
                u1 = w1 * fg
                u1_inv = u1 @ inv_cov
                B = np.sum(u1_inv * u1, axis=1)
                for pol_idx, pol in enumerate((-1.0, 1.0)):
                    u0 = w0 * fg - (y[g] - pol * shift[g])[None, :]
                    u0_inv = u0 @ inv_cov
                    A = np.sum(u0_inv * u0, axis=1)
                    q = np.maximum(A[:, None] + B[None, :] + 2.0 * (u0_inv @ u1.T), 0.0)
                    ly = np.logaddexp(log1mb - 0.5 * q, logb_adj - 0.5 * q / 16.0) if (0 < burst < 1) else (-0.5 * q if burst == 0 else -0.5 * q / 16.0)
                    le[:, :, 2 * pi_idx + pol_idx] = pll + ly
            mx = le.max(axis=2)
            state['log_p'] = state['log_p'] + mx + np.log(np.exp(le - mx[:, :, None]).sum(axis=2))
        state['log_p'] -= state['log_p'].max()
    state['H'], state['O'] = H, O
    p = np.exp(state['log_p'])
    p /= p.sum()
    if not state['expanded']:
        post = p if source == 0 else state['prior']
    else:
        post = p.sum(axis=1) if source == 0 else p.sum(axis=0)
    return post @ Z


def test_regimes(cfgs, n_streams=160, seed=12345):
    print(f"Testing {len(cfgs)} regimes with n_streams={n_streams} each...")
    pm_all = []
    map_all = []
    dec_all = []
    rst_all = []
    for rid in (1, 2, 3, 4):
        rng = np.random.default_rng(seed + rid * 1000)
        streams = [generate_stream(rng, cfgs[rid]) for _ in range(n_streams)]
        t0 = time.perf_counter()
        l_pm = eval_solver_on_regime(streams, lambda c: bayes_infer(c, "exact_pm"))
        dt = time.perf_counter() - t0
        l_map = eval_solver_on_regime(streams, lambda c: bayes_infer(c, "exact_map"))
        l_dec = eval_solver_on_regime(streams, solver_decoupled_plugin)
        l_rst = eval_solver_on_regime(streams, solver_reset_hmm)
        lim = CONTRACT_LIMITS[rid]
        hr = (lim - l_pm) / lim * 100.0
        pm_all.append(l_pm)
        map_all.append(l_map)
        dec_all.append(l_dec)
        rst_all.append(l_rst)
        print(f"\n=== Regime {rid} (exact_pm time: {dt:.2f}s for {n_streams} => ~{dt*896/n_streams:.1f}s for 896) ===")
        print(f"  LIMIT   : {np.round(lim, 4)}")
        print(f"  EXACT_PM: {np.round(l_pm, 4)}  headroom%: {np.round(hr, 1)}  min={hr.min():.1f}% max={hr.max():.1f}%")
        print(f"  EX_MAP  : {np.round(l_map, 4)}  fail_axes={(l_map > lim).sum()}/5")
        print(f"  DECOUP  : {np.round(l_dec, 4)}  fail_axes={(l_dec > lim).sum()}/5")
        print(f"  NO_HMM  : {np.round(l_rst, 4)}  fail_axes={(l_rst > lim).sum()}/5")
    lim_p = CONTRACT_LIMITS["pooled"]
    pm_p = np.mean(pm_all, axis=0)
    map_p = np.mean(map_all, axis=0)
    dec_p = np.mean(dec_all, axis=0)
    rst_p = np.mean(rst_all, axis=0)
    hr_p = (lim_p - pm_p) / lim_p * 100.0
    print("\n=== POOLED ===")
    print(f"  LIMIT   : {np.round(lim_p, 4)}")
    print(f"  EXACT_PM: {np.round(pm_p, 4)}  headroom%: {np.round(hr_p, 1)}  min={hr_p.min():.1f}% max={hr_p.max():.1f}%")
    print(f"  EX_MAP  : {np.round(map_p, 4)}  fail_axes={(map_p > lim_p).sum()}/5")
    print(f"  DECOUP  : {np.round(dec_p, 4)}  fail_axes={(dec_p > lim_p).sum()}/5")
    print(f"  NO_HMM  : {np.round(rst_p, 4)}  fail_axes={(rst_p > lim_p).sum()}/5")


if __name__ == "__main__":
    CFGS = {
        # Regime 1 (Hardest: target ~0.455 / 0.497 / 0.445 / 0.465 / 0.412)
        # Heavy carryover + high burst + strong correlated cov + strong shift/HMM
        1: dict(
            dk_choices=[(5, 2), (6, 2), (5, 3)],
            n_range=(3, 5),
            act_lo=2, act_hi=6,
            dir_scale=0.22,
            prec_mu=0.3, prec_sd=0.9,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(1.0, 3.5),
            load_scale=0.75, scatter_range=(0.45, 0.85),
            tf_rho_range=(0.2, 0.65),
            drop_range=(0.12, 0.25), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.78, 0.92), move_stay=(0.75, 0.90),
            zero_trans_prob=0.20,
            retain_range=(0.60, 0.86),
            keep_range=(0.86, 0.96),
            shift_scale=0.85,
            burst_range=(0.18, 0.26),
            noise_sd_range=(0.22, 0.36),
            cov_rho_range=(0.55, 0.82),
        ),
        # Regime 2 (Moderate-hard: target ~0.345 / 0.379 / 0.332 / 0.354 / 0.297)
        # Heavy dropout + correlated TF + strong motif prior + moderate carryover
        2: dict(
            dk_choices=[(5, 2), (6, 2), (4, 2), (7, 2)],
            n_range=(4, 6),
            act_lo=2, act_hi=7,
            dir_scale=0.26,
            prec_mu=0.4, prec_sd=1.1,
            motif_density=0.80, isolated_prob=0.20,
            smooth_range=(2.0, 5.5),
            load_scale=0.95, scatter_range=(0.28, 0.55),
            tf_rho_range=(0.50, 0.82),
            drop_range=(0.25, 0.40), eval_drop_range=(0.08, 0.18),
            bridge_stay=(0.75, 0.90), move_stay=(0.72, 0.88),
            zero_trans_prob=0.30,
            retain_range=(0.45, 0.72),
            keep_range=(0.82, 0.94),
            shift_scale=0.65,
            burst_range=(0.10, 0.18),
            noise_sd_range=(0.18, 0.28),
            cov_rho_range=(0.35, 0.70),
        ),
        # Regime 3 (Second hardest: target ~0.398 / 0.436 / 0.374 / 0.398 / 0.356)
        # Strong polarity/shift + high cov correlation + strong carryover + burst
        3: dict(
            dk_choices=[(5, 2), (6, 2), (4, 3), (7, 2)],
            n_range=(3, 6),
            act_lo=2, act_hi=6,
            dir_scale=0.24,
            prec_mu=0.2, prec_sd=0.8,
            motif_density=0.70, isolated_prob=0.15,
            smooth_range=(0.8, 2.8),
            load_scale=0.70, scatter_range=(0.50, 0.95),
            tf_rho_range=(-0.45, 0.55),
            drop_range=(0.10, 0.22), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.82, 0.94), move_stay=(0.80, 0.92),
            zero_trans_prob=0.25,
            retain_range=(0.55, 0.82),
            keep_range=(0.90, 0.97),
            shift_scale=1.15,
            burst_range=(0.15, 0.24),
            noise_sd_range=(0.24, 0.38),
            cov_rho_range=(0.72, 0.88),
        ),
        # Regime 4 (Sharpest: target ~0.282 / 0.302 / 0.263 / 0.276 / 0.252)
        # High-d + k up to 4 + sharper SNR + strong ReLU interaction + mixed stresses
        4: dict(
            dk_choices=[(6, 2), (7, 2), (8, 1), (9, 1), (10, 1), (11, 1), (4, 3), (5, 4)],
            n_range=(4, 7),
            act_lo=3, act_hi=8,
            dir_scale=0.28,
            prec_mu=0.3, prec_sd=0.9,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(1.0, 3.0),
            load_scale=0.85, scatter_range=(0.35, 0.65),
            tf_rho_range=(0.25, 0.70),
            drop_range=(0.12, 0.24), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.75, 0.90), move_stay=(0.75, 0.90),
            zero_trans_prob=0.20,
            retain_range=(0.45, 0.75),
            keep_range=(0.85, 0.95),
            shift_scale=0.75,
            burst_range=(0.10, 0.18),
            noise_sd_range=(0.16, 0.26),
            cov_rho_range=(0.50, 0.80),
        ),
    }
    test_regimes(CFGS, n_streams=120, seed=2026)
