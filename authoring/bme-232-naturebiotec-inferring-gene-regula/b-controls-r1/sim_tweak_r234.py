"""Quick 896-stream tweak verification for Regimes 2, 3, 4."""
import time
import numpy as np
import sys
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/work")
from bayes_ref import bayes_infer
from sim_calibrate import CONTRACT_LIMITS, eval_solver_on_regime, solver_reset_hmm, solver_decoupled_plugin
from sim_calibrate_v2 import make_ablated_solver
from sim_calibrate_v3 import generate_stream_v3

CFGS_TWEAK = {
    2: dict(
        dk_choices=[(5, 2), (6, 2), (4, 2), (7, 2)],
        n_range=(4, 6),
        w_scale=0.13, b_scale=0.12, v_scale=0.40, c_scale=0.10, u_scale=0.68,
        act_lo=3, act_hi=7,
        dir_scale=0.72, dir_coherence=0.74,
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
        noise_sd_range=(0.255, 0.365),
        cov_rho_range=(0.55, 0.80),
    ),
    3: dict(
        dk_choices=[(5, 2), (6, 2), (4, 3), (7, 2)],
        n_range=(2, 4),
        w_scale=0.13, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.60,
        act_lo=3, act_hi=7,
        dir_scale=0.68, dir_coherence=0.40,
        prec_mu=-1.1, prec_sd=0.8,
        motif_density=0.70, isolated_prob=0.15,
        smooth_range=(1.0, 3.0),
        re_r2_range=(0.005, 0.035),
        tf_rho_range=(-0.45, 0.55),
        drop_range=(0.10, 0.22), eval_drop_range=(0.03, 0.10),
        start_conc=0.02,
        bridge_stay=(0.96, 0.995), move_stay=(0.95, 0.992),
        zero_trans_prob=0.35,
        retain_range=(0.58, 0.85),
        keep_range=(0.975, 0.996),
        shift_scale=0.95,
        burst_range=(0.16, 0.25),
        noise_sd_range=(0.215, 0.31),
        cov_rho_range=(0.76, 0.90),
    ),
    4: dict(
        dk_choices=[(6, 2), (7, 2), (8, 2), (4, 3), (5, 3), (4, 4), (5, 4), (10, 1), (11, 1)],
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
        noise_sd_range=(0.295, 0.42),
        cov_rho_range=(0.70, 0.88),
    ),
}

SEEDS = {2: 232202, 3: 232303, 4: 232404}
for rid in (2, 3, 4):
    rng = np.random.default_rng(SEEDS[rid])
    streams = [generate_stream_v3(rng, CFGS_TWEAK[rid]) for _ in range(896)]
    lim = CONTRACT_LIMITS[rid]
    t0 = time.perf_counter()
    l_pm = eval_solver_on_regime(streams, lambda c: bayes_infer(c, "exact_pm"))
    dt = time.perf_counter() - t0
    hr = (lim - l_pm) / lim * 100.0
    print(f"\n=== Regime {rid} (896 streams, exact_pm={dt:.1f}s) ===")
    print(f"  LIMIT   : {np.round(lim, 4)}")
    print(f"  EXACT_PM: {np.round(l_pm, 4)}  HR%={np.round(hr, 1)}  min={hr.min():+5.1f}% max={hr.max():+5.1f}%")
    if rid == 2:
        l_nd = eval_solver_on_regime(streams, make_ablated_solver("naive_drop"))
        l_nm = eval_solver_on_regime(streams, make_ablated_solver("no_motif"))
        print(f"  NAIV_DRP: {np.round(l_nd, 4)}  fails={(l_nd > lim).sum()}/5")
        print(f"  NO_MOTIF: {np.round(l_nm, 4)}  fails={(l_nm > lim).sum()}/5")
    elif rid == 3:
        l_nh = eval_solver_on_regime(streams, solver_reset_hmm)
        l_map = eval_solver_on_regime(streams, lambda c: bayes_infer(c, "exact_map"))
        print(f"  NO_HMM  : {np.round(l_nh, 4)}  fails={(l_nh > lim).sum()}/5")
        print(f"  EX_MAP  : {np.round(l_map, 4)}  fails={(l_map > lim).sum()}/5")
    elif rid == 4:
        l_map = eval_solver_on_regime(streams, lambda c: bayes_infer(c, "exact_map"))
        l_dec = eval_solver_on_regime(streams, solver_decoupled_plugin)
        print(f"  EX_MAP  : {np.round(l_map, 4)}  fails={(l_map > lim).sum()}/5")
        print(f"  DECOUP  : {np.round(l_dec, 4)}  fails={(l_dec > lim).sum()}/5")
