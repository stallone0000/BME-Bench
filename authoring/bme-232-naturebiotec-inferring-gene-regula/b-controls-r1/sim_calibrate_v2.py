"""Second-pass calibration harness testing all 9 ablations + exact_pm across 4 regimes."""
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
from sim_calibrate import (
    CONTRACT_LIMITS,
    STABILIZERS,
    make_corr_matrix,
    make_sticky_transition,
    sample_profiles,
    eval_net_np,
    compute_readouts,
    eval_solver_on_regime,
    solver_decoupled_plugin,
    solver_reset_hmm,
)


def generate_stream_v2(rng, cfg):
    """Generate a complete 6-release stream with standardized RE, calibrated SNR, and coupled mechanisms."""
    dk_choices = cfg["dk_choices"]
    d, k = dk_choices[int(rng.integers(len(dk_choices)))]
    t = d // 2
    r = d - t
    n_lo, n_hi = cfg["n_range"]

    # Atlas parameters
    w = rng.standard_normal((64, d)) * cfg.get("w_scale", 0.35)
    b = rng.standard_normal(64) * 0.12
    v = rng.standard_normal((16, 64)) * cfg.get("v_scale", 0.35)
    c = rng.standard_normal(16) * 0.10
    u = rng.standard_normal((1, 16)) * cfg.get("u_scale", 0.65)
    h = rng.standard_normal(1) * 0.10

    # direction nonzero in 1..8 hidden rows
    n_act = int(rng.integers(cfg["act_lo"], cfg["act_hi"] + 1))
    act_rows = rng.choice(64, size=n_act, replace=False)
    direction = np.zeros((64, d), dtype=np.float64)
    direction[act_rows] = rng.standard_normal((n_act, d)) * cfg["dir_scale"]

    # Precision and motif graph
    precision = np.exp(rng.normal(cfg.get("prec_mu", 0.0), cfg.get("prec_sd", 0.9), size=(64, d)))
    motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < cfg.get("motif_density", 0.75))
    if rng.random() < cfg.get("isolated_prob", 0.15):
        motif[rng.integers(r), :] = 0.0
    smooth = float(rng.uniform(*cfg["smooth_range"]))

    # Standardized RE law: Var((x@load)_j) + scatter_j^2 ~= 1.0
    # Draw R^2 per RE column in r2_range, then normalize load column and set scatter = sqrt(1 - R^2)
    load = rng.standard_normal((t, r))
    scatter = np.empty(r, dtype=np.float64)
    for j in range(r):
        r2 = rng.uniform(*cfg["re_r2_range"])
        col = load[:, j]
        col_norm = np.linalg.norm(col) + 1e-8
        load[:, j] = col / col_norm * np.sqrt(r2)
        scatter[j] = np.sqrt(max(1.0 - r2, 0.04))

    fixed = dict(
        w=w, b=b, v=v, c=c, u=u, h=h,
        direction=direction, precision=precision, motif=motif,
        smooth=smooth, k=np.array(k, dtype=np.int64),
        load=load, scatter=scatter,
    )

    Z = get_candidates(d, k)
    _, prior = compute_log_prior(fixed, Z)
    z0 = Z[int(rng.choice(len(Z), p=prior))]
    z1 = Z[int(rng.choice(len(Z), p=prior))]
    z_true = [z0, z1]

    H = 0.0
    O = 0.0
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
        q_tf, q_re = sample_profiles(rng, 24, t, r, load, scatter, eval_tf_cov, drop_eval)
        eval_X = np.concatenate([q_tf, q_re], axis=1)
        query = eval_X[:4].copy()
        probes = eval_X[4:].copy()

        obs_tf, obs_re = sample_profiles(rng, 3 * n, t, r, load, scatter, tf_cov, drop_obs)
        obs_tf = obs_tf.reshape(n, 3, t)
        obs_re_paired = obs_re.reshape(n, 3, r)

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

        cov = np.empty((n, 3, 3), dtype=np.float64)
        for g in range(n):
            sd = rng.uniform(*cfg["noise_sd_range"], size=3)
            rho_c = rng.uniform(*cfg["cov_rho_range"])
            C3 = make_corr_matrix(rng, 3, rho_c)
            cov[g] = C3 * np.outer(sd, sd)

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

            perm = PERMS[pi]
            for i in range(3):
                re_recorded[g, perm[i]] = obs_re_paired[g, i]

            X_matched = np.concatenate([obs_tf[g], obs_re_paired[g]], axis=1)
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


def make_ablated_solver(ablation):
    """Build exact_pm with ONE specific mechanism ablated to measure mechanism leverage."""
    def solver(case):
        c = dict(case)
        if ablation == "no_burst":
            c['burst'] = np.array(0.0, dtype=np.float64)
        elif ablation == "diag_cov":
            cov = case['cov']
            c['cov'] = np.stack([np.diag(np.diag(cov[g])) for g in range(len(cov))], axis=0)
        elif ablation == "no_motif":
            c['smooth'] = 0.0
        elif ablation == "no_carryover":
            c['retain'] = np.zeros_like(case['retain'])
        elif ablation == "naive_drop":
            # Monkey-patch naive pairing by running inline
            return _bayes_naive_drop(case)
        return bayes_infer(c, "exact_pm")
    return solver


def _bayes_naive_drop(case):
    """Exact joint HMM + PM, EXCEPT naive TF-RE Gaussian pairing (treats zeros as literal 0)."""
    import bayes_ref
    orig = bayes_ref.compute_pair_loglik
    def naive_pair(tf, re, load, scatter, tf_dist=None):
        n = tf.shape[0]
        sc2 = scatter ** 2
        pair_ll = np.zeros((n, 3, 3), dtype=np.float64)
        for g in range(n):
            for i in range(3):
                mean_r = tf[g, i] @ load
                for j in range(3):
                    diff = re[g, j] - mean_r
                    pair_ll[g, i, j] = -0.5 * np.sum((diff ** 2) / sc2)
        perm_ll = np.empty((n, 6), dtype=np.float64)
        for pi_idx, (p0, p1, p2) in enumerate(PERMS):
            perm_ll[:, pi_idx] = pair_ll[:, 0, p0] + pair_ll[:, 1, p1] + pair_ll[:, 2, p2]
        return perm_ll
    bayes_ref.compute_pair_loglik = naive_pair
    try:
        return bayes_infer(case, "exact_pm")
    finally:
        bayes_ref.compute_pair_loglik = orig


def run_calib(cfgs, n_streams=120, seed=2026):
    solvers = [
        ("EXACT_PM", lambda c: bayes_infer(c, "exact_pm")),
        ("EX_MAP  ", lambda c: bayes_infer(c, "exact_map")),
        ("DECOUP  ", solver_decoupled_plugin),
        ("NO_HMM  ", solver_reset_hmm),
        ("NO_BURST", make_ablated_solver("no_burst")),
        ("DIAG_COV", make_ablated_solver("diag_cov")),
        ("NAIV_DRP", make_ablated_solver("naive_drop")),
        ("NO_MOTIF", make_ablated_solver("no_motif")),
        ("NO_CARRY", make_ablated_solver("no_carryover")),
    ]
    res = {name: [] for name, _ in solvers}
    for rid in (1, 2, 3, 4):
        rng = np.random.default_rng(seed + rid * 1000)
        streams = [generate_stream_v2(rng, cfgs[rid]) for _ in range(n_streams)]
        lim = CONTRACT_LIMITS[rid]
        print(f"\n=== Regime {rid} (LIMIT: {np.round(lim, 3)}) ===")
        for name, fn in solvers:
            t0 = time.perf_counter()
            loss = eval_solver_on_regime(streams, fn)
            dt = time.perf_counter() - t0
            res[name].append(loss)
            hr = (lim - loss) / lim * 100.0
            fails = int((loss > lim).sum())
            extra = f"minHR={hr.min():+5.1f}% maxHR={hr.max():+5.1f}% (~{dt*896/n_streams:.0f}s/896)" if name == "EXACT_PM" else f"fails={fails}/5 maxOver={(loss-lim).max():+.3f}"
            print(f"  {name}: {np.round(loss, 4)}  {extra}")

    lim_p = CONTRACT_LIMITS["pooled"]
    print(f"\n=== POOLED (LIMIT: {np.round(lim_p, 3)}) ===")
    for name, _ in solvers:
        lp = np.mean(res[name], axis=0)
        hr = (lim_p - lp) / lim_p * 100.0
        fails = int((lp > lim_p).sum())
        extra = f"minHR={hr.min():+5.1f}% maxHR={hr.max():+5.1f}%" if name == "EXACT_PM" else f"fails={fails}/5 maxOver={(lp-lim_p).max():+.3f}"
        print(f"  {name}: {np.round(lp, 4)}  {extra}")


if __name__ == "__main__":
    CFGS = {
        # Regime 1 (LIMIT: 0.568, 0.621, 0.556, 0.581, 0.515) -> target PM ~ [0.454, 0.497, 0.445, 0.465, 0.412]
        1: dict(
            dk_choices=[(5, 2), (6, 2), (5, 3)],
            n_range=(3, 5),
            w_scale=0.32, v_scale=0.38, u_scale=0.70,
            act_lo=3, act_hi=7,
            dir_scale=0.45,
            prec_mu=0.0, prec_sd=0.8,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(0.8, 2.5),
            re_r2_range=(0.35, 0.65),
            tf_rho_range=(0.2, 0.65),
            drop_range=(0.12, 0.25), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.82, 0.94), move_stay=(0.80, 0.92),
            zero_trans_prob=0.25,
            retain_range=(0.60, 0.86),
            keep_range=(0.88, 0.97),
            shift_scale=0.55,
            burst_range=(0.18, 0.26),
            noise_sd_range=(0.28, 0.42),
            cov_rho_range=(0.65, 0.85),
        ),
        # Regime 2 (LIMIT: 0.431, 0.474, 0.415, 0.442, 0.371) -> target PM ~ [0.345, 0.379, 0.332, 0.354, 0.297]
        2: dict(
            dk_choices=[(5, 2), (6, 2), (4, 2), (7, 2)],
            n_range=(4, 6),
            w_scale=0.32, v_scale=0.38, u_scale=0.70,
            act_lo=3, act_hi=7,
            dir_scale=0.50,
            prec_mu=0.2, prec_sd=1.0,
            motif_density=0.80, isolated_prob=0.20,
            smooth_range=(1.5, 4.5),
            re_r2_range=(0.55, 0.85),
            tf_rho_range=(0.50, 0.82),
            drop_range=(0.25, 0.40), eval_drop_range=(0.08, 0.18),
            bridge_stay=(0.78, 0.92), move_stay=(0.78, 0.90),
            zero_trans_prob=0.30,
            retain_range=(0.45, 0.72),
            keep_range=(0.86, 0.96),
            shift_scale=0.50,
            burst_range=(0.12, 0.20),
            noise_sd_range=(0.22, 0.34),
            cov_rho_range=(0.45, 0.75),
        ),
        # Regime 3 (LIMIT: 0.497, 0.545, 0.468, 0.497, 0.445) -> target PM ~ [0.398, 0.436, 0.374, 0.398, 0.356]
        3: dict(
            dk_choices=[(5, 2), (6, 2), (4, 3), (7, 2)],
            n_range=(3, 6),
            w_scale=0.32, v_scale=0.38, u_scale=0.70,
            act_lo=3, act_hi=7,
            dir_scale=0.48,
            prec_mu=0.0, prec_sd=0.8,
            motif_density=0.70, isolated_prob=0.15,
            smooth_range=(0.8, 2.5),
            re_r2_range=(0.25, 0.55),
            tf_rho_range=(-0.45, 0.55),
            drop_range=(0.10, 0.22), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.85, 0.95), move_stay=(0.82, 0.94),
            zero_trans_prob=0.25,
            retain_range=(0.55, 0.82),
            keep_range=(0.90, 0.98),
            shift_scale=0.65,
            burst_range=(0.16, 0.25),
            noise_sd_range=(0.26, 0.40),
            cov_rho_range=(0.75, 0.90),
        ),
        # Regime 4 (LIMIT: 0.353, 0.377, 0.329, 0.345, 0.315) -> target PM ~ [0.282, 0.302, 0.263, 0.276, 0.252]
        4: dict(
            dk_choices=[(6, 2), (7, 2), (8, 1), (9, 1), (10, 1), (11, 1), (4, 3), (5, 4)],
            n_range=(4, 7),
            w_scale=0.32, v_scale=0.38, u_scale=0.70,
            act_lo=4, act_hi=8,
            dir_scale=0.52,
            prec_mu=0.1, prec_sd=0.9,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(1.0, 3.0),
            re_r2_range=(0.45, 0.75),
            tf_rho_range=(0.25, 0.70),
            drop_range=(0.12, 0.24), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.78, 0.92), move_stay=(0.78, 0.92),
            zero_trans_prob=0.20,
            retain_range=(0.45, 0.75),
            keep_range=(0.88, 0.96),
            shift_scale=0.55,
            burst_range=(0.12, 0.20),
            noise_sd_range=(0.18, 0.28),
            cov_rho_range=(0.60, 0.85),
        ),
    }
    run_calib(CFGS, n_streams=100, seed=2026)
