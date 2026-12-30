"""Fourth-pass calibration harness: dialing all 4 regimes to 17-22% headroom on all 25 SLA cells
while ensuring ALL 9 ablations (including NO_HMM, RESET_BRIDGE, NAIV_DRP, NO_MOTIF, DECOUP, EX_MAP,
NO_BURST, DIAG_COV, NO_CARRY) fail decisively!"""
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
from sim_calibrate_v3 import generate_stream_v3


def solver_reset_bridge(case):
    """Exact within-release HMM + joint (z0, z1) + PM, but ignores bridge & keep[0] across releases."""
    c = dict(case)
    if int(c['epoch']) > 0:
        c['bridge'] = np.full((6, 6), 1.0 / 6.0, dtype=np.float64)
        k_copy = c['keep'].copy()
        k_copy[0] = 0.5
        c['keep'] = k_copy
    return bayes_infer(c, "exact_pm")


def run_calib(cfgs, n_streams=120, seed=4040):
    solvers = [
        ("EXACT_PM", lambda c: bayes_infer(c, "exact_pm")),
        ("EX_MAP  ", lambda c: bayes_infer(c, "exact_map")),
        ("DECOUP  ", solver_decoupled_plugin),
        ("NO_HMM  ", solver_reset_hmm),
        ("NO_BRDG ", solver_reset_bridge),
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

    print("\n=== SUMMARY: TOTAL FAILED CELLS OUT OF 25 ===")
    for name, _ in solvers:
        tot_fail = 0
        fail_regimes = 0
        for idx, rid in enumerate((1, 2, 3, 4)):
            f = int((res[name][idx] > CONTRACT_LIMITS[rid]).sum())
            tot_fail += f
            if f > 0:
                fail_regimes += 1
        lp = np.mean(res[name], axis=0)
        fp = int((lp > CONTRACT_LIMITS["pooled"]).sum())
        tot_fail += fp
        print(f"  {name}: {tot_fail:2d}/25 cells failed ({fail_regimes}/4 regimes, pooled {fp}/5)")


if __name__ == "__main__":
    CFGS = {
        # Regime 1 (LIMIT: [0.568, 0.621, 0.556, 0.581, 0.515]) -> target PM ~ [0.455, 0.497, 0.445, 0.465, 0.412]
        # Heavy carryover + high burst + correlated cov + strong shift/HMM
        1: dict(
            dk_choices=[(5, 2), (6, 2), (5, 3)],
            n_range=(3, 5),
            w_scale=0.14, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.62,
            act_lo=3, act_hi=7,
            dir_scale=0.68, dir_coherence=0.45,
            prec_mu=-1.1, prec_sd=0.8,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(1.5, 4.0),
            re_r2_range=(0.15, 0.35),
            tf_rho_range=(0.2, 0.65),
            drop_range=(0.12, 0.25), eval_drop_range=(0.05, 0.15),
            start_conc=0.25,
            bridge_stay=(0.88, 0.96), move_stay=(0.88, 0.96),
            zero_trans_prob=0.25,
            retain_range=(0.62, 0.88),
            keep_range=(0.92, 0.98),
            shift_scale=1.10,
            burst_range=(0.18, 0.26),
            noise_sd_range=(0.28, 0.40),
            cov_rho_range=(0.68, 0.86),
        ),
        # Regime 2 (LIMIT: [0.431, 0.474, 0.415, 0.442, 0.371]) -> target PM ~ [0.345, 0.379, 0.332, 0.354, 0.297]
        # Severe dropout + tight TF->RE + unsticky scrambling + coherent motif prior
        2: dict(
            dk_choices=[(5, 2), (6, 2), (4, 2), (7, 2)],
            n_range=(4, 6),
            w_scale=0.14, b_scale=0.12, v_scale=0.38, c_scale=0.10, u_scale=0.65,
            act_lo=3, act_hi=7,
            dir_scale=0.72, dir_coherence=0.80,
            prec_mu=-1.3, prec_sd=1.0,
            motif_density=0.85, isolated_prob=0.15,
            smooth_range=(4.0, 8.5),
            re_r2_range=(0.93, 0.985),
            tf_rho_range=(0.65, 0.88),
            drop_range=(0.35, 0.52), eval_drop_range=(0.06, 0.16),
            start_conc=1.5,
            bridge_stay=(0.08, 0.22), move_stay=(0.08, 0.22),
            zero_trans_prob=0.25,
            retain_range=(0.48, 0.76),
            keep_range=(0.82, 0.94),
            shift_scale=0.70,
            burst_range=(0.14, 0.22),
            noise_sd_range=(0.20, 0.30),
            cov_rho_range=(0.55, 0.80),
        ),
        # Regime 3 (LIMIT: [0.497, 0.545, 0.468, 0.497, 0.445]) -> target PM ~ [0.398, 0.436, 0.374, 0.398, 0.356]
        # Concentrated start + very sticky cross-release HMM + weak TF->RE + strong shift + high cov_rho + heavy carryover
        3: dict(
            dk_choices=[(5, 2), (6, 2), (4, 3), (7, 2)],
            n_range=(3, 6),
            w_scale=0.14, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.62,
            act_lo=3, act_hi=7,
            dir_scale=0.68, dir_coherence=0.40,
            prec_mu=-1.1, prec_sd=0.8,
            motif_density=0.70, isolated_prob=0.15,
            smooth_range=(1.0, 3.0),
            re_r2_range=(0.04, 0.14),
            tf_rho_range=(-0.45, 0.55),
            drop_range=(0.10, 0.22), eval_drop_range=(0.05, 0.15),
            start_conc=0.12,
            bridge_stay=(0.93, 0.985), move_stay=(0.92, 0.98),
            zero_trans_prob=0.30,
            retain_range=(0.58, 0.85),
            keep_range=(0.95, 0.995),
            shift_scale=1.25,
            burst_range=(0.16, 0.25),
            noise_sd_range=(0.28, 0.40),
            cov_rho_range=(0.76, 0.90),
        ),
        # Regime 4 (LIMIT: [0.353, 0.377, 0.329, 0.345, 0.315]) -> target PM ~ [0.282, 0.302, 0.263, 0.276, 0.252]
        # Full domain spread (d up to 11, k up to 4) + sharper precision + coupled stresses
        4: dict(
            dk_choices=[(6, 2), (7, 2), (8, 1), (9, 1), (10, 1), (11, 1), (4, 3), (5, 4)],
            n_range=(4, 7),
            w_scale=0.14, b_scale=0.12, v_scale=0.38, c_scale=0.10, u_scale=0.65,
            act_lo=4, act_hi=8,
            dir_scale=0.72, dir_coherence=0.50,
            prec_mu=-1.2, prec_sd=0.9,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(1.5, 4.0),
            re_r2_range=(0.35, 0.65),
            tf_rho_range=(0.25, 0.70),
            drop_range=(0.15, 0.28), eval_drop_range=(0.05, 0.15),
            start_conc=0.30,
            bridge_stay=(0.86, 0.95), move_stay=(0.86, 0.95),
            zero_trans_prob=0.25,
            retain_range=(0.55, 0.80),
            keep_range=(0.92, 0.98),
            shift_scale=0.95,
            burst_range=(0.14, 0.22),
            noise_sd_range=(0.22, 0.32),
            cov_rho_range=(0.68, 0.86),
        ),
    }
    run_calib(CFGS, n_streams=120, seed=4040)
