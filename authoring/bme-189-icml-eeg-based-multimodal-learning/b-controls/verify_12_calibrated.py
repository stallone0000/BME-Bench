"""Full 12-regime final calibration check with 6 strong baselines before freezing tests/."""
import time
import numpy as np
import torch
from nets.HMultimodalNet import HMultimodalNet
from verify_math import exact_loglik_and_posterior
from calibrate_regimes import (
    CEILINGS, patch_model_exact, compute_tables, score_tracks,
    solve_reference_two_track, solve_single_track_mmse, solve_wave_only_two_track
)
from sweep_calibrate import (
    solve_greedy_two_track, solve_decoupled_diagcov_two_track,
    solve_nodelay_two_track, build_calibrated_12_configs
)
from test_blend import sample_regime_v2


def solve_causal_filter_two_track(case, bank, tabs):
    """Strong baseline 6: Causal forward-filter only (no backward smoothing / no future packets) + 2-track DP."""
    # Recompute forward-only edge marginals (ignoring future packets y_{t+1:T-1})
    waves = case["waves"]
    y = case["y"]
    gain = case["gain"]
    mask = case["mask"]
    delay = case["delay"]
    mix = case["mix"]
    cov = case["cov"]
    retain = case["retain"]
    p0 = case["p0"]
    renew = case["renew"]
    dwell = case["dwell"]
    init = case["init"]
    source = case["source"]
    h0 = case["h0"]
    contact = case["contact"]
    B, T = mask.shape

    src_pair = np.empty((4, 3, 9, 100), dtype=np.float64)
    for h in range(4):
        for m in range(3):
            d = int(delay[h, m])
            for u in range(3):
                for v in range(3):
                    idx = 3 * u + v
                    src_pair[h, m, idx, :d] = waves[m, u, 100 - d:]
                    src_pair[h, m, idx, d:] = waves[m, v, :100 - d]
    e_idx = np.arange(729)
    ci, cj = e_idx // 27, e_idx % 27
    p0_idx = 3 * (ci // 9) + (cj // 9)
    p1_idx = 3 * ((ci // 3) % 3) + ((cj // 3) % 3)
    p2_idx = 3 * (ci % 3) + (cj % 3)
    obs_info = {}
    for mv in range(8):
        obs_ch = [o for o in range(3) if (mv >> o) & 1]
        if not obs_ch:
            obs_info[mv] = None
            continue
        obs_idx = np.concatenate([np.arange(100 * o, 100 * o + 100) for o in obs_ch])
        n_obs = len(obs_idx)
        logdet = np.empty(4)
        phi_inv = np.empty((4, 3, 9, n_obs))
        gram = np.empty((4, 3, 3, 9, 9))
        chol_L = np.empty((4, n_obs, n_obs))
        for h in range(4):
            C_sub = cov[h][np.ix_(obs_idx, obs_idx)]
            L = np.linalg.cholesky(C_sub)
            chol_L[h] = L
            logdet[h] = 2.0 * np.log(np.diag(L)).sum()
            phis = []
            for m in range(3):
                phi_m = (mix[h, obs_ch, m][None, :, None] * src_pair[h, m, :, None, :]).reshape(9, n_obs)
                phis.append(phi_m)
                z = np.linalg.solve(L, phi_m.T)
                phi_inv[h, m] = np.linalg.solve(L.T, z).T
            for m1 in range(3):
                for m2 in range(3):
                    gram[h, m1, m2] = phis[m1] @ phi_inv[h, m2].T
        obs_info[mv] = (obs_idx, n_obs, logdet, chol_L, phi_inv, gram)

    log_retain = np.log(np.clip(retain, 1e-300, 1.0))
    L_log = np.empty((B, T, 4, 729))
    y_flat = y.reshape(B, T, 300)
    for mv in range(8):
        pos = np.argwhere(mask == mv)
        if len(pos) == 0:
            continue
        bs, ts = pos[:, 0], pos[:, 1]
        if mv == 0:
            L_log[bs, ts] = log_retain[:, 0][None, :, None]
            continue
        obs_idx, n_obs, logdet, chol_L, phi_inv, gram = obs_info[mv]
        y_sel = y_flat[bs, ts][:, obs_idx]
        g_sel = gain[bs, ts]
        const = -0.5 * n_obs * np.log(2.0 * np.pi)
        out = np.empty((len(bs), 4, 729))
        for h in range(4):
            z = np.linalg.solve(chol_L[h], y_sel.T)
            y_quad = np.sum(z * z, axis=0)
            lin0 = g_sel[:, 0:1] * (y_sel @ phi_inv[h, 0].T)
            lin1 = g_sel[:, 1:2] * (y_sel @ phi_inv[h, 1].T)
            lin2 = g_sel[:, 2:3] * (y_sel @ phi_inv[h, 2].T)
            d0 = (g_sel[:, 0:1] ** 2) * np.diag(gram[h, 0, 0])[None, :]
            d1 = (g_sel[:, 1:2] ** 2) * np.diag(gram[h, 1, 1])[None, :]
            d2 = (g_sel[:, 2:3] ** 2) * np.diag(gram[h, 2, 2])[None, :]
            c01 = (2.0 * g_sel[:, 0] * g_sel[:, 1])[:, None] * gram[h, 0, 1][p0_idx, p1_idx][None, :]
            c02 = (2.0 * g_sel[:, 0] * g_sel[:, 2])[:, None] * gram[h, 0, 2][p0_idx, p2_idx][None, :]
            c12 = (2.0 * g_sel[:, 1] * g_sel[:, 2])[:, None] * gram[h, 1, 2][p1_idx, p2_idx][None, :]
            q_form = (y_quad[:, None] - 2.0 * (lin0[:, p0_idx] + lin1[:, p1_idx] + lin2[:, p2_idx])
                      + d0[:, p0_idx] + d1[:, p1_idx] + d2[:, p2_idx] + c01 + c02 + c12)
            out[:, h, :] = log_retain[h, mv] + const - 0.5 * logdet[h] - 0.5 * q_form
        L_log[bs, ts] = out

    L_max = L_log.max(axis=(2, 3), keepdims=True)
    L_prob = np.exp(L_log - L_max).reshape(B, T, 4, 27, 27)
    T_mr = np.zeros((5, 4, 5, 4))
    for s in range(5):
        for r_idx in range(1, 4):
            T_mr[s, r_idx, s, r_idx - 1] = 1.0
        for s_next in range(5):
            T_mr[s, 0, s_next, :] = renew[s, s_next] * dwell[s_next, :]
    T_mr_flat = T_mr.reshape(20, 20)

    h_init = np.einsum("h,shk->sk", h0, contact)
    ta0 = p0[:, None, None, None] * dwell[:, :, None, None] * h_init[:, None, :, None] * init[:, None, None, :]
    ta = np.broadcast_to(ta0[None], (B, 5, 4, 4, 27)).copy()

    q_filt = np.empty((B, T, 729))
    for t in range(T):
        W_t = source[None, :, None, :, :] * L_prob[:, t, None, :, :, :]
        # Causal filtered edge distribution: sum_{s, r, h} ta[b,s,r,h,i] * W_t[b,s,h,i,j]
        ta_sh = ta.sum(axis=2)  # (B, 5, 4, 27)
        edge_f = np.einsum("bshi,bshij->bij", ta_sh, W_t).reshape(B, 729)
        edge_f /= edge_f.sum(axis=1, keepdims=True)
        q_filt[:, t] = edge_f

        alpha = np.einsum("bsrhi,bshij->bsrhj", ta, W_t)
        alpha /= alpha.sum(axis=(1, 2, 3, 4), keepdims=True)
        if t < T - 1:
            a_mr = np.einsum("bmhj,mn->bnhj", alpha.reshape(B, 20, 4, 27), T_mr_flat).reshape(B, 5, 4, 4, 27)
            ta = np.einsum("bsrhi,shk->bsrki", a_mr, contact)

    return solve_reference_two_track(case, bank, q_filt, tabs, beam_k=10)


def build_final_12_configs():
    cfgs = build_calibrated_12_configs()
    # Apply tuned noise_mult=0.95 and stay_add=+0.05 across all 12 regimes,
    # with minor per-regime balance adjustments so every regime sits cleanly in sweet spot.
    per_reg_noise = [0.96, 0.90, 0.96, 0.96, 0.94, 0.96, 0.96, 0.92, 0.92, 0.98, 0.96, 0.92]
    per_reg_stay =  [0.05, 0.08, 0.04, 0.04, 0.05, 0.05, 0.05, 0.06, 0.05, 0.04, 0.05, 0.05]
    per_reg_blend = [0.46, 0.45, 0.46, 0.46, 0.46, 0.46, 0.46, 0.45, 0.46, 0.46, 0.46, 0.46]
    for i, c in enumerate(cfgs):
        c["noise_std"] = round(c["noise_std"] * per_reg_noise[i], 4)
        c["stay_prob"] = round(min(0.84, c["stay_prob"] + per_reg_stay[i]), 4)
        c["blend_alpha"] = per_reg_blend[i]
    return cfgs


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    patch_model_exact()

    cfgs = build_final_12_configs()
    solvers = ["ref", "single", "wave_only", "greedy", "causal", "diag_markov"]
    results = {s: [] for s in solvers}

    t0 = time.perf_counter()
    for cfg in cfgs:
        case, C_true = sample_regime_v2(cfg, seed=189100 + cfg["idx"] * 131, blend_alpha=cfg["blend_alpha"])
        model = HMultimodalNet(case["curvature"])
        bank = tuple(x.numpy() for x in model(case["waves"]))
        tabs = compute_tables(case, bank)
        _, q = exact_loglik_and_posterior(case)

        tr = {
            "ref": solve_reference_two_track(case, bank, q, tabs, beam_k=10),
            "single": solve_single_track_mmse(case, bank, q, tabs),
            "wave_only": solve_wave_only_two_track(case, bank, q, tabs),
            "greedy": solve_greedy_two_track(case, bank, q, tabs),
            "causal": solve_causal_filter_two_track(case, bank, tabs),
            "diag_markov": solve_decoupled_diagcov_two_track(case, bank, tabs),
        }
        for s in solvers:
            results[s].append(score_tracks(tr[s], C_true, case["mask"], q, tabs))
        r = results["ref"][-1]
        print(f"{cfg['name']:32s} | REF: W={r['wave']:.4f} G={r['gap']:.4f} C={r['change']:.4f} "
              f"R={r['routing']:.4f} L={r['latent']:.4f} O={r['readout']:.4f}")

    keys = ["wave", "gap", "change", "routing", "latent", "readout"]
    print(f"\nElapsed: {time.perf_counter()-t0:.1f}s")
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
