"""Third-pass calibration harness: tuning all 4 regimes to ~18-22% headroom on all 25 SLA cells
and verifying EVERY ablation (including NO_HMM, NAIV_DRP, NO_MOTIF, DECOUP, EX_MAP, NO_BURST, DIAG_COV, NO_CARRY) fails!"""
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
from sim_calibrate_v2 import make_ablated_solver


def generate_stream_v3(rng, cfg):
    """Generate a 6-release stream strictly obeying CONTRACT.md with coherent direction & standardized RE."""
    dk_choices = cfg["dk_choices"]
    d, k = dk_choices[int(rng.integers(len(dk_choices)))]
    t = d // 2
    r = d - t
    n_lo, n_hi = cfg["n_range"]

    # Atlas parameters
    w = rng.standard_normal((64, d)) * cfg.get("w_scale", 0.20)
    b = rng.standard_normal(64) * cfg.get("b_scale", 0.15)
    v = rng.standard_normal((16, 64)) * cfg.get("v_scale", 0.25)
    c = rng.standard_normal(16) * cfg.get("c_scale", 0.12)
    u = rng.standard_normal((1, 16)) * cfg.get("u_scale", 0.45)
    h = rng.standard_normal(1) * 0.10

    # direction nonzero in 1..8 hidden rows, with optional shared-factor coherence across columns
    n_act = int(rng.integers(cfg["act_lo"], cfg["act_hi"] + 1))
    act_rows = rng.choice(64, size=n_act, replace=False)
    direction = np.zeros((64, d), dtype=np.float64)
    coh = cfg.get("dir_coherence", 0.0)
    if coh > 0.0:
        # Shared hidden-row signature + independent component so motif Laplacian couples columns strongly
        shared = rng.standard_normal((n_act, 1))
        indep = rng.standard_normal((n_act, d))
        raw_dir = np.sqrt(coh) * shared + np.sqrt(1.0 - coh) * indep
    else:
        raw_dir = rng.standard_normal((n_act, d))
    direction[act_rows] = raw_dir * cfg["dir_scale"]

    # Precision and motif graph
    precision = np.exp(rng.normal(cfg.get("prec_mu", -0.2), cfg.get("prec_sd", 0.9), size=(64, d)))
    motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < cfg.get("motif_density", 0.75))
    if rng.random() < cfg.get("isolated_prob", 0.15):
        motif[rng.integers(r), :] = 0.0
    smooth = float(rng.uniform(*cfg["smooth_range"]))

    # Standardized RE law: Var((x@load)_j) + scatter_j^2 ~= 1.0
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


def run_calib(cfgs, n_streams=100, seed=3030):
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
        streams = [generate_stream_v3(rng, cfgs[rid]) for _ in range(n_streams)]
        lim = CONTRACT_LIMITS[rid]
        print(f"\n=== Regime {rid} (LIMIT: {np.round(lim, 3)}) ===")
        for name, fn in solvers:
            t0 = time.perf_counter()
            loss = eval_solver_on_regime(streams, fn)
            dt = time.perf_counter() - t0
            res[name].append(loss)
            hr = (lim - loss) / lim * 100.0
            fails = int((loss > lim).sum())
            if name == "EXACT_PM":
                extra = f"HR%={np.round(hr,1)} min={hr.min():+5.1f}% max={hr.max():+5.1f}% (~{dt*896/n_streams:.0f}s/896)"
            else:
                extra = f"fails={fails}/5 maxOver={(loss-lim).max():+.3f}"
            print(f"  {name}: {np.round(loss, 4)}  {extra}")

    lim_p = CONTRACT_LIMITS["pooled"]
    print(f"\n=== POOLED (LIMIT: {np.round(lim_p, 3)}) ===")
    for name, _ in solvers:
        lp = np.mean(res[name], axis=0)
        hr = (lim_p - lp) / lim_p * 100.0
        fails = int((lp > lim_p).sum())
        if name == "EXACT_PM":
            extra = f"HR%={np.round(hr,1)} min={hr.min():+5.1f}% max={hr.max():+5.1f}%"
        else:
            extra = f"fails={fails}/5 maxOver={(lp-lim_p).max():+.3f}"
        print(f"  {name}: {np.round(lp, 4)}  {extra}")


if __name__ == "__main__":
    CFGS = {
        # Regime 1 (LIMIT: [0.568, 0.621, 0.556, 0.581, 0.515]) -> target PM ~ [0.454, 0.497, 0.445, 0.465, 0.412]
        1: dict(
            dk_choices=[(5, 2), (6, 2), (5, 3)],
            n_range=(3, 5),
            w_scale=0.18, b_scale=0.15, v_scale=0.30, c_scale=0.12, u_scale=0.55,
            act_lo=3, act_hi=7,
            dir_scale=0.60, dir_coherence=0.35,
            prec_mu=-0.8, prec_sd=0.8,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(1.5, 4.0),
            re_r2_range=(0.20, 0.45),
            tf_rho_range=(0.2, 0.65),
            drop_range=(0.12, 0.25), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.86, 0.96), move_stay=(0.86, 0.95),
            zero_trans_prob=0.25,
            retain_range=(0.62, 0.88),
            keep_range=(0.90, 0.98),
            shift_scale=1.10,
            burst_range=(0.18, 0.26),
            noise_sd_range=(0.36, 0.52),
            cov_rho_range=(0.68, 0.86),
        ),
        # Regime 2 (LIMIT: [0.431, 0.474, 0.415, 0.442, 0.371]) -> target PM ~ [0.345, 0.379, 0.332, 0.354, 0.297]
        # Severe dropout + tight TF->RE + unsticky scrambling + coherent motif prior!
        2: dict(
            dk_choices=[(5, 2), (6, 2), (4, 2), (7, 2)],
            n_range=(4, 6),
            w_scale=0.18, b_scale=0.15, v_scale=0.30, c_scale=0.12, u_scale=0.55,
            act_lo=3, act_hi=7,
            dir_scale=0.62, dir_coherence=0.75,
            prec_mu=-0.9, prec_sd=1.0,
            motif_density=0.85, isolated_prob=0.15,
            smooth_range=(3.5, 7.5),
            re_r2_range=(0.90, 0.97),
            tf_rho_range=(0.60, 0.86),
            drop_range=(0.34, 0.50), eval_drop_range=(0.08, 0.18),
            bridge_stay=(0.12, 0.30), move_stay=(0.12, 0.30),
            zero_trans_prob=0.25,
            retain_range=(0.48, 0.76),
            keep_range=(0.82, 0.94),
            shift_scale=0.70,
            burst_range=(0.12, 0.20),
            noise_sd_range=(0.30, 0.44),
            cov_rho_range=(0.50, 0.78),
        ),
        # Regime 3 (LIMIT: [0.497, 0.545, 0.468, 0.497, 0.445]) -> target PM ~ [0.398, 0.436, 0.374, 0.398, 0.356]
        # Weak TF->RE + very sticky 12-state HMM + strong shift + high cov_rho + heavy carryover!
        3: dict(
            dk_choices=[(5, 2), (6, 2), (4, 3), (7, 2)],
            n_range=(3, 6),
            w_scale=0.18, b_scale=0.15, v_scale=0.30, c_scale=0.12, u_scale=0.55,
            act_lo=3, act_hi=7,
            dir_scale=0.60, dir_coherence=0.35,
            prec_mu=-0.8, prec_sd=0.8,
            motif_density=0.70, isolated_prob=0.15,
            smooth_range=(1.0, 3.0),
            re_r2_range=(0.08, 0.25),
            tf_rho_range=(-0.45, 0.55),
            drop_range=(0.10, 0.22), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.90, 0.97), move_stay=(0.88, 0.96),
            zero_trans_prob=0.30,
            retain_range=(0.58, 0.85),
            keep_range=(0.93, 0.99),
            shift_scale=1.35,
            burst_range=(0.16, 0.25),
            noise_sd_range=(0.36, 0.52),
            cov_rho_range=(0.76, 0.90),
        ),
        # Regime 4 (LIMIT: [0.353, 0.377, 0.329, 0.345, 0.315]) -> target PM ~ [0.282, 0.302, 0.263, 0.276, 0.252]
        # Full domain spread + sharper precision + coupled stresses!
        4: dict(
            dk_choices=[(6, 2), (7, 2), (8, 1), (9, 1), (10, 1), (11, 1), (4, 3), (5, 4)],
            n_range=(4, 7),
            w_scale=0.18, b_scale=0.15, v_scale=0.30, c_scale=0.12, u_scale=0.55,
            act_lo=4, act_hi=8,
            dir_scale=0.62, dir_coherence=0.45,
            prec_mu=-0.8, prec_sd=0.9,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(1.5, 4.0),
            re_r2_range=(0.45, 0.75),
            tf_rho_range=(0.25, 0.70),
            drop_range=(0.15, 0.28), eval_drop_range=(0.05, 0.15),
            bridge_stay=(0.82, 0.94), move_stay=(0.82, 0.94),
            zero_trans_prob=0.25,
            retain_range=(0.55, 0.80),
            keep_range=(0.90, 0.97),
            shift_scale=1.05,
            burst_range=(0.14, 0.22),
            noise_sd_range=(0.30, 0.44),
            cov_rho_range=(0.65, 0.85),
        ),
    }
    run_calib(CFGS, n_streams=100, seed=3030)
