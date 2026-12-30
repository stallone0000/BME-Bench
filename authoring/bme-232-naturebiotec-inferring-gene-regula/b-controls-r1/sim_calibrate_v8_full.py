"""Full 896-stream verification of the 4 final hidden regimes (Role B blind calibration)."""
import time
import numpy as np
import torch
import sys
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/work")
from bayes_ref import bayes_infer
from sim_calibrate import (
    CONTRACT_LIMITS,
    eval_solver_on_regime,
    solver_decoupled_plugin,
    solver_reset_hmm,
)
from sim_calibrate_v2 import make_ablated_solver
from sim_calibrate_v3 import generate_stream_v3

FINAL_CFGS = {
    # Regime 1 (LIMIT: [0.568, 0.621, 0.556, 0.581, 0.515])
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
        re_r2_range=(0.08, 0.24),
        tf_rho_range=(0.2, 0.65),
        drop_range=(0.12, 0.25), eval_drop_range=(0.03, 0.10),
        start_conc=0.12,
        bridge_stay=(0.92, 0.98), move_stay=(0.90, 0.97),
        zero_trans_prob=0.25,
        retain_range=(0.62, 0.88),
        keep_range=(0.94, 0.99),
        shift_scale=1.35,
        burst_range=(0.18, 0.26),
        noise_sd_range=(0.305, 0.43),
        cov_rho_range=(0.68, 0.86),
    ),
    # Regime 2 (LIMIT: [0.431, 0.474, 0.415, 0.442, 0.371])
    # Severe dropout + tight correlated TF->RE scrambling + coherent motif prior
    2: dict(
        dk_choices=[(5, 2), (6, 2), (4, 2), (7, 2)],
        n_range=(4, 6),
        w_scale=0.13, b_scale=0.12, v_scale=0.40, c_scale=0.10, u_scale=0.68,
        act_lo=3, act_hi=7,
        dir_scale=0.72, dir_coherence=0.82,
        prec_mu=-1.3, prec_sd=1.0,
        motif_density=0.85, isolated_prob=0.15,
        smooth_range=(5.0, 9.5),
        re_r2_range=(0.945, 0.99),
        tf_rho_range=(0.65, 0.88),
        drop_range=(0.38, 0.54), eval_drop_range=(0.03, 0.10),
        start_conc=1.5,
        bridge_stay=(0.08, 0.22), move_stay=(0.08, 0.22),
        zero_trans_prob=0.25,
        retain_range=(0.50, 0.78),
        keep_range=(0.82, 0.94),
        shift_scale=0.80,
        burst_range=(0.14, 0.22),
        noise_sd_range=(0.28, 0.40),
        cov_rho_range=(0.55, 0.80),
    ),
    # Regime 3 (LIMIT: [0.497, 0.545, 0.468, 0.497, 0.445])
    # Concentrated start + very sticky cross-release HMM + weak TF->RE + strong shift + high cov_rho + heavy carryover
    3: dict(
        dk_choices=[(5, 2), (6, 2), (4, 3), (7, 2)],
        n_range=(2, 4),
        w_scale=0.13, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.60,
        act_lo=3, act_hi=7,
        dir_scale=0.68, dir_coherence=0.40,
        prec_mu=-1.1, prec_sd=0.8,
        motif_density=0.70, isolated_prob=0.15,
        smooth_range=(1.0, 3.0),
        re_r2_range=(0.008, 0.045),
        tf_rho_range=(-0.45, 0.55),
        drop_range=(0.10, 0.22), eval_drop_range=(0.03, 0.10),
        start_conc=0.025,
        bridge_stay=(0.96, 0.995), move_stay=(0.95, 0.992),
        zero_trans_prob=0.35,
        retain_range=(0.58, 0.85),
        keep_range=(0.975, 0.996),
        shift_scale=1.75,
        burst_range=(0.16, 0.25),
        noise_sd_range=(0.20, 0.29),
        cov_rho_range=(0.76, 0.90),
    ),
    # Regime 4 (LIMIT: [0.353, 0.377, 0.329, 0.345, 0.315])
    # Full domain spread (d up to 11, k up to 4) + 4..8 active rows + coupled stresses
    4: dict(
        dk_choices=[(6, 2), (7, 2), (8, 1), (9, 1), (10, 1), (11, 1), (4, 3), (5, 4)],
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
        shift_scale=1.15,
        burst_range=(0.16, 0.24),
        noise_sd_range=(0.31, 0.44),
        cov_rho_range=(0.70, 0.88),
    ),
}

if __name__ == "__main__":
    # Verify exact_pm + key strong controls on FULL 896 streams/regime!
    SEEDS = {1: 232101, 2: 232202, 3: 232303, 4: 232404}
    pm_list = []
    map_list = []
    dec_list = []
    nhmm_list = []
    ndrp_list = []
    nmot_list = []
    tot_t = 0.0
    for rid in (1, 2, 3, 4):
        rng = np.random.default_rng(SEEDS[rid])
        streams = [generate_stream_v3(rng, FINAL_CFGS[rid]) for _ in range(896)]
        lim = CONTRACT_LIMITS[rid]
        t0 = time.perf_counter()
        l_pm = eval_solver_on_regime(streams, lambda c: bayes_infer(c, "exact_pm"))
        dt = time.perf_counter() - t0
        tot_t += dt
        hr = (lim - l_pm) / lim * 100.0
        pm_list.append(l_pm)
        print(f"\n=== Regime {rid} (896 streams, exact_pm={dt:.1f}s) ===")
        print(f"  LIMIT   : {np.round(lim, 4)}")
        print(f"  EXACT_PM: {np.round(l_pm, 4)}  HR%={np.round(hr, 1)}  min={hr.min():+5.1f}% max={hr.max():+5.1f}%")
        # Check targeted ablations per regime to save time
        l_map = eval_solver_on_regime(streams, lambda c: bayes_infer(c, "exact_map"))
        map_list.append(l_map)
        print(f"  EX_MAP  : {np.round(l_map, 4)}  fails={(l_map > lim).sum()}/5")
        if rid in (1, 3, 4):
            l_dec = eval_solver_on_regime(streams, solver_decoupled_plugin)
            print(f"  DECOUP  : {np.round(l_dec, 4)}  fails={(l_dec > lim).sum()}/5")
        if rid == 3:
            l_nh = eval_solver_on_regime(streams, solver_reset_hmm)
            print(f"  NO_HMM  : {np.round(l_nh, 4)}  fails={(l_nh > lim).sum()}/5")
        if rid == 2:
            l_nd = eval_solver_on_regime(streams, make_ablated_solver("naive_drop"))
            l_nm = eval_solver_on_regime(streams, make_ablated_solver("no_motif"))
            print(f"  NAIV_DRP: {np.round(l_nd, 4)}  fails={(l_nd > lim).sum()}/5")
            print(f"  NO_MOTIF: {np.round(l_nm, 4)}  fails={(l_nm > lim).sum()}/5")
    lim_p = CONTRACT_LIMITS["pooled"]
    pm_p = np.mean(pm_list, axis=0)
    map_p = np.mean(map_list, axis=0)
    hr_p = (lim_p - pm_p) / lim_p * 100.0
    print(f"\n=== POOLED (total exact_pm={tot_t:.1f}s) ===")
    print(f"  LIMIT   : {np.round(lim_p, 4)}")
    print(f"  EXACT_PM: {np.round(pm_p, 4)}  HR%={np.round(hr_p, 1)}  min={hr_p.min():+5.1f}% max={hr_p.max():+5.1f}%")
    print(f"  EX_MAP  : {np.round(map_p, 4)}  fails={(map_p > lim_p).sum()}/5")
