"""Calibrate 12 hidden biomedical regimes for 16-24% oracle headroom and decisive strong-baseline failure."""
import time
import numpy as np
import torch
from nets.HMultimodalNet import HMultimodalNet
from verify_math import frechet_midpoint, exact_loglik_and_posterior
from calibrate_regimes import (
    CEILINGS, patch_model_exact, make_structured_cov, make_source_transitions,
    sample_regime, compute_tables, score_tracks,
    solve_reference_two_track, solve_single_track_mmse, solve_wave_only_two_track
)


def solve_greedy_two_track(case, bank, q, tabs):
    """Strong baseline 3: Exact posterior + greedy/myopic step-by-step two-track (no future DP)."""
    B, T = case["mask"].shape
    weights = dict(wave=1.0 / 0.205, gap=1.4 / 0.0336, change=1.0 / 0.0185,
                   routing=1.1 / 0.0485, latent=1.0 / 0.0353, readout=1.0 / 0.0309)
    s_chg = np.sqrt(weights["change"] / 3.0)
    s_rot = np.sqrt(weights["routing"] / (36.0 * tabs["V_A"]))
    s_lat = np.sqrt(weights["latent"] / (8.0 * tabs["V_L"]))
    s_rdo = np.sqrt(weights["readout"] / (5.0 * tabs["V_R"]))
    Phi_e = np.concatenate([tabs["J"] * s_chg, tabs["A"] * s_rot, tabs["L"] * s_lat, tabs["R"] * s_rdo], axis=1)
    G_e = Phi_e @ Phi_e.T
    N_e = np.diag(G_e)
    W27 = [tabs["F_wave"][m, :27] for m in range(3)]
    G_w = [((W27[m] @ W27[m].T) / (100.0 * tabs["ms"][m])) for m in range(3)]
    N_w = [np.diag(G_w[m]) for m in range(3)]
    total_miss = sum(int(np.sum(((case["mask"] >> m) & 1) == 0)) for m in range(3))
    gap_mult = (B * T * 3.0) / max(total_miss, 1)
    q_mat = q.reshape(B, T, 27, 27)
    node_marg = np.zeros((B, T + 1, 27), dtype=np.float64)
    node_marg[:, 0] = q_mat[:, 0].sum(axis=2)
    node_marg[:, 1:] = q_mat.sum(axis=2)
    dot_e = (q @ Phi_e) @ Phi_e.T
    dot_w = [node_marg[:, 1:] @ G_w[m] for m in range(3)]

    tracks = np.empty((B, T + 1, 2), dtype=np.int64)
    ui, uj = np.triu_indices(27)
    for b in range(B):
        # Greedy pick initial pair from node_marg[b, 0] (top-2 or argmax)
        top0 = np.argsort(-node_marg[b, 0])[:2]
        a, bb = int(top0[0]), int(top0[1]) if node_marg[b, 0, top0[1]] > 0.25 else int(top0[0])
        tracks[b, 0, 0] = a
        tracks[b, 0, 1] = bb
        for t in range(T):
            mv = int(case["mask"][b, t])
            lw = [weights["wave"] / 3.0 + (weights["gap"] * gap_mult / 3.0 if not ((mv >> m) & 1) else 0.0)
                  for m in range(3)]
            cw = np.zeros((27, 27), dtype=np.float64)
            for m in range(3):
                cw += lw[m] * (0.25 * (N_w[m][:, None] + N_w[m][None, :]) + 0.5 * G_w[m]
                               - dot_w[m][b, t][:, None] - dot_w[m][b, t][None, :])
            # Given fixed (a, bb), pick (c, d) minimizing edge cost + wave cost
            e_a = 27 * a + np.arange(27)
            e_b = 27 * bb + np.arange(27)
            lin_a = 0.25 * N_e[e_a] - dot_e[b, t, e_a]
            lin_b = 0.25 * N_e[e_b] - dot_e[b, t, e_b]
            cost = cw + lin_a[:, None] + lin_b[None, :] + 0.5 * G_e[np.ix_(e_a, e_b)]
            idx = int(np.argmin(cost))
            a, bb = idx // 27, idx % 27
            tracks[b, t + 1, 0] = a
            tracks[b, t + 1, 1] = bb
    return tracks


def solve_decoupled_diagcov_two_track(case, bank, tabs):
    """Strong baseline 4: Decoupled inference (diagonal covariance + memoryless Markov microstate) + full 2-track DP."""
    case_approx = dict(case)
    # Replace full 300x300 cov with diagonal variance only
    cov_diag = np.zeros_like(case["cov"])
    for h in range(4):
        cov_diag[h] = np.diag(np.diag(case["cov"][h]))
    case_approx["cov"] = cov_diag
    # Ignore semi-Markov dwell (collapse to geometric/1-step renewal)
    case_approx["dwell"] = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (5, 1))
    _, q_approx = exact_loglik_and_posterior(case_approx)
    return solve_reference_two_track(case, bank, q_approx, tabs, beam_k=10)


def solve_nodelay_two_track(case, bank, tabs):
    """Strong baseline 5: Ignores inter-packet delay overlap (clamps delay to 1) + full 2-track DP."""
    case_approx = dict(case)
    case_approx["delay"] = np.ones_like(case["delay"])
    _, q_approx = exact_loglik_and_posterior(case_approx)
    return solve_reference_two_track(case, bank, q_approx, tabs, beam_k=10)


def build_calibrated_12_configs():
    """12 distinct biomedical regimes calibrated to hit 16-24% headroom across all 12 CONTRACT ceilings."""
    renew_std = np.array([
        [0.00, 0.55, 0.20, 0.15, 0.10],
        [0.35, 0.00, 0.25, 0.25, 0.15],
        [0.15, 0.45, 0.00, 0.20, 0.20],
        [0.10, 0.30, 0.25, 0.00, 0.35],
        [0.10, 0.25, 0.45, 0.20, 0.00],
    ])
    renew_frag = np.array([
        [0.00, 0.30, 0.25, 0.20, 0.25],
        [0.25, 0.00, 0.30, 0.20, 0.25],
        [0.20, 0.25, 0.00, 0.25, 0.30],
        [0.15, 0.25, 0.25, 0.00, 0.35],
        [0.20, 0.25, 0.30, 0.25, 0.00],
    ])
    dwell_std = np.array([
        [0.08, 0.22, 0.35, 0.35],
        [0.12, 0.28, 0.35, 0.25],
        [0.25, 0.35, 0.25, 0.15],
        [0.12, 0.23, 0.35, 0.30],
        [0.20, 0.35, 0.28, 0.17],
    ])
    dwell_short = np.array([
        [0.42, 0.35, 0.18, 0.05],
        [0.38, 0.35, 0.17, 0.10],
        [0.46, 0.32, 0.15, 0.07],
        [0.34, 0.38, 0.18, 0.10],
        [0.45, 0.33, 0.15, 0.07],
    ])
    dwell_long = np.array([
        [0.04, 0.08, 0.33, 0.55],
        [0.04, 0.12, 0.34, 0.50],
        [0.08, 0.18, 0.34, 0.40],
        [0.04, 0.12, 0.30, 0.54],
        [0.08, 0.18, 0.34, 0.40],
    ])
    ret_mild = [
        [0.01, 0.01, 0.01, 0.04, 0.01, 0.04, 0.04, 0.84],
        [0.02, 0.02, 0.02, 0.06, 0.02, 0.06, 0.06, 0.74],
        [0.03, 0.03, 0.03, 0.09, 0.03, 0.09, 0.09, 0.61],
        [0.05, 0.05, 0.05, 0.11, 0.05, 0.11, 0.11, 0.47],
    ]
    ret_heavy = [
        [0.02, 0.02, 0.02, 0.08, 0.02, 0.08, 0.08, 0.68],
        [0.03, 0.04, 0.04, 0.11, 0.04, 0.11, 0.11, 0.52],
        [0.06, 0.07, 0.07, 0.13, 0.07, 0.13, 0.12, 0.35],
        [0.10, 0.09, 0.09, 0.13, 0.09, 0.13, 0.12, 0.25],
    ]
    ret_blackout = [
        [0.05, 0.02, 0.02, 0.05, 0.02, 0.05, 0.05, 0.74],
        [0.10, 0.03, 0.03, 0.07, 0.03, 0.07, 0.07, 0.60],
        [0.18, 0.04, 0.04, 0.08, 0.04, 0.08, 0.08, 0.46],
        [0.28, 0.05, 0.05, 0.08, 0.05, 0.08, 0.08, 0.33],
    ]

    cfgs = [
        dict(idx=0, name="R01_nocturnal_architecture", family="architecture", B=128, T=32,
             curvature=[0.8, 1.1, 1.5], delay=[[18, 25, 14], [34, 42, 28], [52, 31, 47], [65, 58, 39]],
             mix_offdiag=0.14, mix_diag=(0.88, 1.12), noise_std=4.3, hw_noise_mult=[0.85, 1.0, 1.18, 1.38],
             rho_t=0.45, cross_corr=0.22, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.68, hw_stay=0.70, gain_range=(0.80, 1.25)),
        dict(idx=1, name="R02_microstate_fragmentation", family="architecture", B=128, T=32,
             curvature=[0.7, 1.3, 1.8], delay=[[22, 35, 19], [48, 24, 53], [61, 44, 29], [33, 72, 64]],
             mix_offdiag=0.16, mix_diag=(0.85, 1.15), noise_std=3.8, hw_noise_mult=[0.90, 1.0, 1.15, 1.30],
             rho_t=0.40, cross_corr=0.25, retain=ret_mild, renew=renew_frag, dwell=dwell_short,
             stay_prob=0.58, hw_stay=0.62, gain_range=(0.75, 1.30)),

        dict(idx=2, name="R03_asymmetric_lead_dropout", family="dropout", B=144, T=32,
             curvature=[0.9, 1.4, 1.2], delay=[[27, 41, 33], [55, 19, 62], [38, 67, 25], [71, 49, 58]],
             mix_offdiag=0.18, mix_diag=(0.85, 1.15), noise_std=3.9, hw_noise_mult=[0.85, 1.0, 1.20, 1.35],
             rho_t=0.38, cross_corr=0.22, retain=ret_heavy, renew=renew_std, dwell=dwell_std,
             stay_prob=0.70, hw_stay=0.68, gain_range=(0.80, 1.25)),
        dict(idx=3, name="R04_telemetry_blackout", family="dropout", B=144, T=36,
             curvature=[1.1, 0.7, 2.0], delay=[[15, 30, 45], [40, 55, 20], [60, 25, 70], [35, 65, 50]],
             mix_offdiag=0.15, mix_diag=(0.88, 1.12), noise_std=3.8, hw_noise_mult=[0.85, 1.0, 1.22, 1.40],
             rho_t=0.42, cross_corr=0.20, retain=ret_blackout, renew=renew_std, dwell=dwell_long,
             stay_prob=0.72, hw_stay=0.74, gain_range=(0.80, 1.25)),

        dict(idx=4, name="R05_ocular_myogenic_crosstalk", family="crosstalk", B=128, T=32,
             curvature=[0.6, 1.5, 2.2], delay=[[24, 38, 16], [51, 29, 44], [63, 47, 32], [39, 69, 54]],
             mix_offdiag=0.26, mix_diag=(0.82, 1.18), heavy_xtalk=True,
             noise_std=4.5, hw_noise_mult=[0.88, 1.0, 1.15, 1.30],
             rho_t=0.45, cross_corr=0.35, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.68, hw_stay=0.68, gain_range=(0.75, 1.30)),
        dict(idx=5, name="R06_impedance_polarity_shift", family="crosstalk", B=128, T=36,
             curvature=[1.3, 0.8, 1.7], delay=[[19, 46, 28], [43, 21, 59], [68, 37, 24], [31, 64, 73]],
             mix_offdiag=0.22, mix_diag=(0.75, 1.25), invert_h3=True,
             noise_std=4.1, hw_noise_mult=[0.85, 1.0, 1.20, 1.38],
             rho_t=0.38, cross_corr=0.30, retain=ret_mild, renew=renew_frag, dwell=dwell_std,
             stay_prob=0.66, hw_stay=0.65, gain_range=(0.65, 1.45)),

        dict(idx=6, name="R07_extreme_boundary_delays", family="delay", B=128, T=32,
             curvature=[0.85, 1.25, 1.9], delay=[[1, 99, 50], [98, 2, 12], [7, 88, 99], [95, 11, 3]],
             mix_offdiag=0.16, mix_diag=(0.88, 1.12), noise_std=4.0, hw_noise_mult=[0.90, 1.0, 1.15, 1.30],
             rho_t=0.40, cross_corr=0.22, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.66, hw_stay=0.66, gain_range=(0.80, 1.25)),
        dict(idx=7, name="R08_staggered_multirate_skew", family="delay", B=144, T=36,
             curvature=[1.0, 1.6, 0.75], delay=[[14, 78, 42], [82, 19, 65], [28, 86, 15], [74, 33, 89]],
             mix_offdiag=0.18, mix_diag=(0.85, 1.15), noise_std=3.9, hw_noise_mult=[0.88, 1.0, 1.18, 1.32],
             rho_t=0.48, cross_corr=0.25, retain=ret_mild, renew=renew_std, dwell=dwell_short,
             stay_prob=0.62, hw_stay=0.60, gain_range=(0.75, 1.35)),

        dict(idx=8, name="R09_colored_hum_crosscorr", family="noise_cov", B=128, T=32,
             curvature=[0.75, 1.15, 2.4], delay=[[30, 45, 22], [58, 32, 48], [26, 64, 39], [70, 29, 55]],
             mix_offdiag=0.15, mix_diag=(0.88, 1.12), noise_std=4.6, hw_noise_mult=[0.85, 1.0, 1.15, 1.32],
             rho_t=0.82, cross_corr=0.55, hum_amp=0.60, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.68, hw_stay=0.68, gain_range=(0.80, 1.25)),
        dict(idx=9, name="R10_low_snr_gain_drift", family="noise_cov", B=144, T=36,
             curvature=[1.2, 0.9, 1.6], delay=[[21, 36, 49], [44, 27, 61], [66, 52, 18], [38, 75, 43]],
             mix_offdiag=0.15, mix_diag=(0.85, 1.15), noise_std=4.2, hw_noise_mult=[0.85, 1.0, 1.18, 1.35],
             rho_t=0.50, cross_corr=0.28, retain=ret_mild, renew=renew_std, dwell=dwell_long,
             stay_prob=0.70, hw_stay=0.70, gain_range=(0.55, 1.65)),

        dict(idx=10, name="R11_anisotropic_curvature", family="curvature", B=160, T=40,
             curvature=[0.28, 1.35, 4.20], delay=[[16, 48, 31], [53, 22, 67], [37, 73, 19], [69, 41, 56]],
             mix_offdiag=0.17, mix_diag=(0.85, 1.15), noise_std=4.1, hw_noise_mult=[0.88, 1.0, 1.16, 1.32],
             rho_t=0.45, cross_corr=0.25, retain=ret_mild, renew=renew_std, dwell=dwell_std,
             stay_prob=0.68, hw_stay=0.68, gain_range=(0.75, 1.30)),
        dict(idx=11, name="R12_high_curvature_full_envelope", family="curvature", B=192, T=48,
             curvature=[2.1, 3.6, 5.2], delay=[[23, 57, 17], [62, 28, 49], [41, 76, 33], [79, 39, 64]],
             mix_offdiag=0.19, mix_diag=(0.82, 1.18), noise_std=3.8, hw_noise_mult=[0.88, 1.0, 1.18, 1.34],
             rho_t=0.52, cross_corr=0.30, retain=ret_heavy, renew=renew_frag, dwell=dwell_std,
             stay_prob=0.68, hw_stay=0.66, gain_range=(0.70, 1.35)),
    ]
    return cfgs


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    patch_model_exact()

    cfgs = build_calibrated_12_configs()
    solvers = ["ref", "single", "wave_only", "greedy", "diag_markov", "nodelay"]
    results = {s: [] for s in solvers}

    for cfg in cfgs:
        case, C_true = sample_regime(cfg, seed=189000 + cfg["idx"] * 97)
        model = HMultimodalNet(case["curvature"])
        bank = tuple(x.numpy() for x in model(case["waves"]))
        tabs = compute_tables(case, bank)
        _, q = exact_loglik_and_posterior(case)

        tr = {
            "ref": solve_reference_two_track(case, bank, q, tabs, beam_k=10),
            "single": solve_single_track_mmse(case, bank, q, tabs),
            "wave_only": solve_wave_only_two_track(case, bank, q, tabs),
            "greedy": solve_greedy_two_track(case, bank, q, tabs),
            "diag_markov": solve_decoupled_diagcov_two_track(case, bank, tabs),
            "nodelay": solve_nodelay_two_track(case, bank, tabs),
        }
        for s in solvers:
            sc = score_tracks(tr[s], C_true, case["mask"], q, tabs)
            results[s].append(sc)
        r = results["ref"][-1]
        print(f"{cfg['name']:32s} | REF: W={r['wave']:.4f} G={r['gap']:.4f} C={r['change']:.4f} "
              f"R={r['routing']:.4f} L={r['latent']:.4f} O={r['readout']:.4f}")

    keys = ["wave", "gap", "change", "routing", "latent", "readout"]
    print("\n=== POOLED & MAX REGIME SUMMARY ===")
    hdr = f"{'Metric':8s} {'PoolC':6s} {'RegC':6s} | {'RefP':6s} {'HRp':5s} {'RefM':6s} {'HRm':5s} | " + " ".join(f"{s[:9]:>9s}" for s in solvers[1:])
    print(hdr)
    for k in keys:
        pc, rc = CEILINGS[k]
        rp = np.mean([x[k] for x in results["ref"]])
        rm = np.max([x[k] for x in results["ref"]])
        hrp = 100 * (pc - rp) / pc
        hrm = 100 * (rc - rm) / rc
        others = " ".join(f"{np.mean([x[k] for x in results[s]]):9.4f}" for s in solvers[1:])
        print(f"{k:8s} {pc:6.4f} {rc:6.4f} | {rp:6.4f} {hrp:4.1f}% {rm:6.4f} {hrm:4.1f}% | {others}")

    print("\n=== FAIL COUNT PER SOLVER (out of 12 ceilings: 6 pooled + 6 max-regime) ===")
    for s in solvers:
        fails = []
        for k in keys:
            pc, rc = CEILINGS[k]
            p_val = np.mean([x[k] for x in results[s]])
            m_val = np.max([x[k] for x in results[s]])
            if p_val > pc:
                fails.append(f"{k}_pool({p_val:.4f}>{pc:.4f})")
            if m_val > rc:
                fails.append(f"{k}_reg({m_val:.4f}>{rc:.4f})")
        print(f"{s:14s}: {len(fails):2d} failures -> {', '.join(fails)}")


if __name__ == "__main__":
    main()
