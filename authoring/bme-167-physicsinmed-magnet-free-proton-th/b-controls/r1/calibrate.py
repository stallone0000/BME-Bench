"""Fast vectorized calibration harness for the 6 hidden regimes."""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.optimize import minimize

from ref_physics import (
    HEAT_TAU_MS,
    POOLED_LIMITS,
    REGIME_LIMITS,
    load_beam_table,
    ref_beams,
    replay_case,
)
from phantom_gen import build_six_regimes


def solve_strong_baseline(case: dict, beams: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Competent classical baseline:
    1) Per-slot greedy (g, r) selection maximizing target/distal ratio & low motion variance
    2) Continuous L-BFGS-B regularized least-squares for target + interim + distal (ignoring heat!)
    3) Nearest q/8 quantization.
    """
    gates = case["gates"]
    delay = case["delay"]
    live = case["live"]
    stage = case["stage"]
    lab = case["lab"]
    N, G = gates.shape
    R = delay.shape[1]
    S = live.shape[0]
    GR = G * R

    t_mask = lab == 0
    d_mask = lab == 1

    ids = np.zeros(N, dtype=np.int64)
    for i in range(N):
        act = np.where(live[:, i] == 1)[0]
        k0 = i * GR
        B_sub = beams[act, k0:k0 + GR, :]
        T_sub = B_sub[:, :, t_mask]
        D_sub = B_sub[:, :, d_mask]
        t_mean = T_sub.mean(axis=(0, 2))
        d_rms = np.sqrt(np.mean(D_sub ** 2, axis=(0, 2)))
        t_std = np.sqrt(np.mean((T_sub - T_sub.mean(axis=0, keepdims=True)) ** 2, axis=(0, 2)))
        score = t_mean - 0.16 * d_rms - 1.5 * t_std
        ids[i] = k0 + int(np.argmax(score))

    sel = beams[:, ids, :]
    sel_t = sel[:, :, t_mask]
    sel_d = sel[:, :, d_mask]
    Mt = sel_t.shape[2]
    Md = sel_d.shape[2]
    L0 = (live * (stage == 0)[None, :]).astype(np.float64)
    L1 = (live * (stage <= 1)[None, :]).astype(np.float64)
    L2 = live.astype(np.float64)

    def obj_and_grad(w: np.ndarray):
        C0 = np.einsum("si,siv->sv", L0 * w[None, :], sel_t)
        C1 = np.einsum("si,siv->sv", L1 * w[None, :], sel_t)
        C2 = np.einsum("si,siv->sv", L2 * w[None, :], sel_t)
        B2 = np.einsum("si,siv->sv", L2 * w[None, :], sel_d)

        e2 = C2 - 10.0
        e0 = C0 - (10.0 / 3.0)
        e1 = C1 - (20.0 / 3.0)
        m2 = C2 - C2.mean(axis=0, keepdims=True)

        f = (
            1.0 * np.mean(e2 ** 2)
            + 5.0 * np.mean(m2 ** 2)
            + 0.02 * np.mean(B2 ** 2)
            + 0.8 * 0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))
        )
        g2 = (2.0 / (S * Mt)) * np.einsum("sv,siv->si", e2 + 5.0 * m2, sel_t)
        gd = (2.0 * 0.02 / (S * Md)) * np.einsum("sv,siv->si", B2, sel_d)
        g0 = (0.8 / (S * Mt)) * np.einsum("sv,siv->si", e0, sel_t)
        g1 = (0.8 / (S * Mt)) * np.einsum("sv,siv->si", e1, sel_t)
        grad = (g2 * L2 + gd * L2 + g0 * L0 + g1 * L1).sum(axis=0)
        return float(f), grad

    w0 = np.full(N, 0.5, dtype=np.float64)
    res = minimize(obj_and_grad, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * N, options={"maxiter": 250})
    w_q = np.clip(np.round(res.x * 8.0), 0, 20) / 8.0
    return ids, w_q


def solve_strong_qp_projection_baseline(case: dict, beams: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Very strong classical baseline (gpt-6.2-sol medium caliber):
    1) Full K-column continuous L-BFGS-B over ALL (g, r) columns simultaneously with
       target + motion + distal + interim + linear heat-cost penalties
    2) Project each slot i to its dominant column (argmax weight)
    3) Re-optimize continuous weights on the projected columns with exact path-heat hinge
    4) Round to nearest q/8 (no discrete joint (g, r, q) combinatorial polish).
    """
    gates = case["gates"]
    delay = case["delay"]
    dwell = case["dwell"]
    origin = case["origin"]
    loss = case["loss"]
    live = case["live"]
    stage = case["stage"]
    lab = case["lab"]
    N, G = gates.shape
    R = delay.shape[1]
    S = live.shape[0]
    GR = G * R
    K = N * GR

    t_mask = lab == 0
    d_mask = lab == 1
    Mt = int(np.sum(t_mask))
    Md = int(np.sum(d_mask))

    # Broadcast live/stage across GR columns per slot
    L0_k = np.repeat((live * (stage == 0)[None, :]).astype(np.float64), GR, axis=1)
    L1_k = np.repeat((live * (stage <= 1)[None, :]).astype(np.float64), GR, axis=1)
    L2_k = np.repeat(live.astype(np.float64), GR, axis=1)
    bt = beams[:, :, t_mask]  # (S, K, Mt)
    bd = beams[:, :, d_mask]  # (S, K, Md)
    loss_k = np.tile(loss[:, None, :], (1, G, 1)).reshape(K)

    def fn_full(x: np.ndarray):
        C0 = np.einsum("sk,skv->sv", L0_k * x[None, :], bt)
        C1 = np.einsum("sk,skv->sv", L1_k * x[None, :], bt)
        C2 = np.einsum("sk,skv->sv", L2_k * x[None, :], bt)
        B2 = np.einsum("sk,skv->sv", L2_k * x[None, :], bd)
        e2 = C2 - 10.0
        e0 = C0 - (10.0 / 3.0)
        e1 = C1 - (20.0 / 3.0)
        m2 = C2 - C2.mean(axis=0, keepdims=True)
        f = (
            2.5 * np.mean(e2 ** 2)
            + 30.0 * np.mean(m2 ** 2)
            + 0.035 * np.mean(B2 ** 2)
            + 2.5 * 0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))
            + 0.015 * float(np.sum((loss_k * x) ** 2))
        )
        g2 = (5.0 / (S * Mt)) * np.einsum("sv,skv->sk", e2, bt)
        gm = (60.0 / (S * Mt)) * np.einsum("sv,skv->sk", m2, bt)
        gd = (0.07 / (S * Md)) * np.einsum("sv,skv->sk", B2, bd)
        g0 = (2.5 / (S * Mt)) * np.einsum("sv,skv->sk", e0, bt)
        g1 = (2.5 / (S * Mt)) * np.einsum("sv,skv->sk", e1, bt)
        grad = ((g2 + gm + gd) * L2_k + g0 * L0_k + g1 * L1_k).sum(axis=0) + 0.03 * (loss_k ** 2) * x
        return float(f), grad

    res1 = minimize(fn_full, np.full(K, 0.5 / GR), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * K, options={"maxiter": 140})
    x_mat = res1.x.reshape(N, GR)
    loc = np.argmax(x_mat, axis=1)
    ids = np.arange(N, dtype=np.int64) * GR + loc

    # Step 2: Re-fit continuous weights on chosen ids with exact path-heat hinge
    sel_t = beams[:, ids, :][:, :, t_mask]
    sel_d = beams[:, ids, :][:, :, d_mask]
    L0 = (live * (stage == 0)[None, :]).astype(np.float64)
    L1 = (live * (stage <= 1)[None, :]).astype(np.float64)
    L2 = live.astype(np.float64)
    g_s = loc // R
    r_s = loc % R
    ends = origin + gates[np.arange(N), g_s] + delay[np.arange(N), r_s] + dwell
    losses = loss[np.arange(N), r_s]
    M_paths = []
    for s in range(S):
        ps = np.where(live[s] == 1)[0]
        diff = ends[ps, None] - ends[ps][None, :]
        M = np.tril(np.exp(-np.maximum(diff, 0.0) / HEAT_TAU_MS)) * losses[ps][None, :]
        M_paths.append((ps, M))

    def fn_refit(w: np.ndarray):
        C0 = np.einsum("si,siv->sv", L0 * w[None, :], sel_t)
        C1 = np.einsum("si,siv->sv", L1 * w[None, :], sel_t)
        C2 = np.einsum("si,siv->sv", L2 * w[None, :], sel_t)
        B2 = np.einsum("si,siv->sv", L2 * w[None, :], sel_d)
        e2 = C2 - 10.0
        e0 = C0 - (10.0 / 3.0)
        e1 = C1 - (20.0 / 3.0)
        m2 = C2 - C2.mean(axis=0, keepdims=True)
        f = (
            2.5 * np.mean(e2 ** 2)
            + 30.0 * np.mean(m2 ** 2)
            + 0.035 * np.mean(B2 ** 2)
            + 2.5 * 0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))
        )
        g2 = (5.0 / (S * Mt)) * np.einsum("sv,siv->si", e2, sel_t)
        gm = (60.0 / (S * Mt)) * np.einsum("sv,siv->si", m2, sel_t)
        gd = (0.07 / (S * Md)) * np.einsum("sv,siv->si", B2, sel_d)
        g0 = (2.5 / (S * Mt)) * np.einsum("sv,siv->si", e0, sel_t)
        g1 = (2.5 / (S * Mt)) * np.einsum("sv,siv->si", e1, sel_t)
        grad = ((g2 + gm + gd) * L2 + g0 * L0 + g1 * L1).sum(axis=0)
        for ps, M in M_paths:
            over = np.maximum(M @ w[ps] - 2.75, 0.0)
            if np.any(over > 0):
                f += 4.0 * float(np.sum(over ** 2))
                grad[ps] += 8.0 * (M.T @ over)
        return float(f), grad

    w_init = np.clip(x_mat.sum(axis=1), 0.0, 2.5)
    res2 = minimize(fn_refit, w_init, jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * N, options={"maxiter": 200})
    w_q = np.clip(np.round(res2.x * 8.0), 0, 20) / 8.0
    return ids, w_q


def solve_independent_oracle(case: dict, beams: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast independent blind coupled optimizer (L-BFGS-B warmstart + vectorized discrete coordinate descent)."""
    gates = case["gates"]
    delay = case["delay"]
    dwell = case["dwell"]
    origin = case["origin"]
    loss = case["loss"]
    live = case["live"]
    stage = case["stage"]
    lab = case["lab"]
    N, G = gates.shape
    R = delay.shape[1]
    S = live.shape[0]
    GR = G * R

    t_mask = lab == 0
    d_mask = lab == 1
    e_mask = lab == 2
    Mt = int(np.sum(t_mask))
    Md = int(np.sum(d_mask))

    slot_scens = [np.where(live[:, i] == 1)[0] for i in range(N)]
    path_slots = [np.where(live[s] == 1)[0] for s in range(S)]

    # Precompute all candidate end times & losses: shape (N, GR)
    g_idx = np.arange(GR) // R
    r_idx = np.arange(GR) % R
    all_ends = origin[:, None] + gates[:, g_idx] + delay[:, r_idx] + dwell[:, None]  # (N, GR)
    all_loss = loss[:, r_idx]  # (N, GR)

    # 1. Warmstart from full-K continuous L-BFGS-B projection (avoids greedy local minima!)
    ids, w_q0 = solve_strong_qp_projection_baseline(case, beams)
    w = w_q0.copy()
    loc = ids % GR
    L0 = (live * (stage == 0)[None, :]).astype(np.float64)
    L1 = (live * (stage <= 1)[None, :]).astype(np.float64)
    L2 = live.astype(np.float64)

    # 3. Vectorized exact discrete coordinate descent!
    beams_t = beams[:, :, t_mask]  # (S, K, Mt)
    beams_d = beams[:, :, d_mask]  # (S, K, Md)
    beams_e = beams[:, :, e_mask]  # (S, K, Me)

    C0_t = np.einsum("si,siv->sv", L0 * w[None, :], beams_t[:, ids, :])
    C1_t = np.einsum("si,siv->sv", L1 * w[None, :], beams_t[:, ids, :])
    C2_t = np.einsum("si,siv->sv", L2 * w[None, :], beams_t[:, ids, :])
    C2_d = np.einsum("si,siv->sv", L2 * w[None, :], beams_d[:, ids, :])
    C2_e = np.einsum("si,siv->sv", L2 * w[None, :], beams_e[:, ids, :])

    # Precompute path positions for each slot
    slot_pos_in_path = {}
    for s in range(S):
        for pos, i_slot in enumerate(path_slots[s]):
            slot_pos_in_path[(s, int(i_slot))] = pos

    def path_heats_matrix(cur_loc: np.ndarray, cur_w: np.ndarray):
        ends = all_ends[np.arange(N), cur_loc]
        losses = all_loss[np.arange(N), cur_loc]
        # Return max heat per path
        pmax = np.zeros(S, dtype=np.float64)
        for s in range(S):
            ps = path_slots[s]
            H = 0.0
            u = 0.0
            mx = 0.0
            for idx_i in ps:
                e = ends[idx_i]
                H = H * math.exp(-(e - u) / HEAT_TAU_MS) + losses[idx_i] * cur_w[idx_i]
                u = e
                if H > mx:
                    mx = H
            pmax[s] = mx
        return pmax

    # Fast batch heat evaluator when ONLY slot i changes to (cand_loc[C], cand_w[C]):
    def batch_peak_heat_for_slot(i: int, cand_loc: np.ndarray, cand_w: np.ndarray, cur_loc: np.ndarray, cur_w: np.ndarray, cur_pmax: np.ndarray) -> np.ndarray:
        """Exact peak heat across all S paths for a batch of C candidates at slot i."""
        C_cnt = len(cand_loc)
        ends = all_ends[np.arange(N), cur_loc]
        losses = all_loss[np.arange(N), cur_loc]
        act = slot_scens[i]
        # Non-active paths keep their cur_pmax
        inact_mask = np.ones(S, dtype=bool)
        inact_mask[act] = False
        base_mx = float(np.max(cur_pmax[inact_mask])) if np.any(inact_mask) else 0.0
        out_mx = np.full(C_cnt, base_mx, dtype=np.float64)

        e_cand = all_ends[i, cand_loc]  # (C,)
        l_cand = all_loss[i, cand_loc]  # (C,)
        dep_cand = l_cand * cand_w      # (C,)

        for s in act:
            ps = path_slots[s]
            pos = slot_pos_in_path[(int(s), i)]
            # Prefix up to pos-1 (scalar!)
            H_pre = 0.0
            u_pre = 0.0
            mx_pre = 0.0
            for p_idx in range(pos):
                ii = ps[p_idx]
                e = ends[ii]
                H_pre = H_pre * math.exp(-(e - u_pre) / HEAT_TAU_MS) + losses[ii] * cur_w[ii]
                u_pre = e
                if H_pre > mx_pre:
                    mx_pre = H_pre

            # At slot i (vector of size C)
            H_vec = H_pre * np.exp(-(e_cand - u_pre) / HEAT_TAU_MS) + dep_cand
            mx_vec = np.maximum(mx_pre, H_vec)
            u_vec = e_cand

            # Suffix pos+1..end (vector of size C)
            for p_idx in range(pos + 1, len(ps)):
                ii = ps[p_idx]
                e_next = ends[ii]
                H_vec = H_vec * np.exp(-(e_next - u_vec) / HEAT_TAU_MS) + losses[ii] * cur_w[ii]
                u_vec = e_next
                mx_vec = np.maximum(mx_vec, H_vec)

            out_mx = np.maximum(out_mx, mx_vec)
        return out_mx

    def score_batch(t_rms, m_rms, d_rms, i_rms, h_max, mx_t, mx_d, mx_e):
        rt = t_rms / POOLED_LIMITS["target"]
        rm = m_rms / POOLED_LIMITS["motion"]
        rd = d_rms / POOLED_LIMITS["distal"]
        ri = i_rms / POOLED_LIMITS["interim"]
        rh = h_max / POOLED_LIMITS["heat"]
        rmax = np.maximum.reduce([rt, rm, rd, ri, rh])
        sc = rt**2 + rm**2 + rd**2 + ri**2 + rh**2 + 3.0 * (rmax**4)
        sc += 50.0 * np.maximum(mx_t - 13.0, 0.0)**2
        sc += 50.0 * np.maximum(mx_d - 9.8, 0.0)**2
        sc += 50.0 * np.maximum(mx_e - 12.2, 0.0)**2
        return sc

    cur_pmax = path_heats_matrix(loc, w)

    for sweep in range(8):
        improved = 0
        for i in range(N):
            act = slot_scens[i]
            p_i = int(stage[i])
            old_id = int(ids[i])
            old_loc = int(loc[i])
            old_w = float(w[i])
            old_q = int(round(old_w * 8.0))
            k0 = i * GR

            # Remove slot i
            if old_w > 0.0:
                dt_old = old_w * beams_t[act, old_id]
                dd_old = old_w * beams_d[act, old_id]
                de_old = old_w * beams_e[act, old_id]
                C2_t[act] -= dt_old
                C2_d[act] -= dd_old
                C2_e[act] -= de_old
                if p_i == 0:
                    C0_t[act] -= dt_old
                    C1_t[act] -= dt_old
                elif p_i == 1:
                    C1_t[act] -= dt_old

            # Estimate good q per local col
            Bt = beams_t[act, k0:k0 + GR, :]  # (Sa, GR, Mt)
            Bd = beams_d[act, k0:k0 + GR, :]  # (Sa, GR, Md)
            Be = beams_e[act, k0:k0 + GR, :]  # (Sa, GR, Me)
            res2 = 10.0 - C2_t[act]
            num = np.einsum("sv,skv->k", res2, Bt)
            den = np.einsum("skv,skv->k", Bt, Bt) + 1e-12
            if p_i == 0:
                num = num + 0.5 * np.einsum("sv,skv->k", (10.0 / 3.0) - C0_t[act], Bt) + 0.5 * np.einsum("sv,skv->k", (20.0 / 3.0) - C1_t[act], Bt)
                den = den * 2.0
            elif p_i == 1:
                num = num + 0.5 * np.einsum("sv,skv->k", (20.0 / 3.0) - C1_t[act], Bt)
                den = den * 1.5
            q_est = np.clip(np.round((num / den) * 8.0).astype(np.int64), 0, 20)

            # Build candidate list (loc, q) of size C (~150)
            cand_locs = []
            cand_qs = []
            for lc in range(GR):
                qe = int(q_est[lc])
                qs = {0, max(0, qe - 2), max(0, qe - 1), qe, min(20, qe + 1), min(20, qe + 2)}
                if lc == old_loc:
                    qs.add(old_q)
                for qv in sorted(qs):
                    cand_locs.append(lc)
                    cand_qs.append(qv)
            cand_locs = np.array(cand_locs, dtype=np.int64)
            cand_qs = np.array(cand_qs, dtype=np.int64)
            cand_ws = cand_qs / 8.0
            C_cnt = len(cand_locs)

            # Compute exact peak heat for all C candidates in one vectorized pass
            h_batch = batch_peak_heat_for_slot(i, cand_locs, cand_ws, loc, w, cur_pmax)

            # Vectorized dose metrics for all C candidates!
            # Inactive scenarios contribute constant squared error!
            inact = np.setdiff1d(np.arange(S), act)
            # Base sums on inactive scenarios
            inact_t_sq = float(np.sum((C2_t[inact] - 10.0) ** 2)) if len(inact) else 0.0
            inact_d_sq = float(np.sum(C2_d[inact] ** 2)) if len(inact) else 0.0
            inact_i0_sq = float(np.sum((C0_t[inact] - 10.0 / 3.0) ** 2)) if len(inact) else 0.0
            inact_i1_sq = float(np.sum((C1_t[inact] - 20.0 / 3.0) ** 2)) if len(inact) else 0.0
            inact_mx_t = float(np.max(C2_t[inact])) if len(inact) else 0.0
            inact_mx_d = float(np.max(C2_d[inact])) if len(inact) else 0.0
            inact_mx_e = float(np.max(C2_e[inact])) if len(inact) else 0.0
            inact_sum_t = np.sum(C2_t[inact], axis=0) if len(inact) else np.zeros(Mt)
            inact_sum_t2 = np.sum(C2_t[inact] ** 2, axis=0) if len(inact) else np.zeros(Mt)

            # Active scenario doses for each candidate: (C, Sa, M)
            d_t = cand_ws[:, None, None] * np.transpose(Bt[:, cand_locs, :], (1, 0, 2))  # (C, Sa, Mt)
            d_d = cand_ws[:, None, None] * np.transpose(Bd[:, cand_locs, :], (1, 0, 2))  # (C, Sa, Md)
            d_e = cand_ws[:, None, None] * np.transpose(Be[:, cand_locs, :], (1, 0, 2))  # (C, Sa, Me)

            c2t_a = C2_t[act][None, :, :] + d_t  # (C, Sa, Mt)
            c2d_a = C2_d[act][None, :, :] + d_d
            c2e_a = C2_e[act][None, :, :] + d_e

            t_rms = np.sqrt((inact_t_sq + np.sum((c2t_a - 10.0) ** 2, axis=(1, 2))) / (S * Mt))
            d_rms = np.sqrt((inact_d_sq + np.sum(c2d_a ** 2, axis=(1, 2))) / (S * Md))

            # Motion RMS: mean_v( (1/S)*sum_s T^2 - ((1/S)*sum_s T)^2 )
            sum_t = inact_sum_t[None, :] + np.sum(c2t_a, axis=1)        # (C, Mt)
            sum_t2 = inact_sum_t2[None, :] + np.sum(c2t_a ** 2, axis=1) # (C, Mt)
            var_t = np.maximum(sum_t2 / S - (sum_t / S) ** 2, 0.0)
            m_rms = np.sqrt(np.mean(var_t, axis=1))

            # Interim RMS
            if p_i == 0:
                c0t_a = C0_t[act][None, :, :] + d_t
                c1t_a = C1_t[act][None, :, :] + d_t
                i_sq = inact_i0_sq + np.sum((c0t_a - 10.0 / 3.0) ** 2, axis=(1, 2)) + inact_i1_sq + np.sum((c1t_a - 20.0 / 3.0) ** 2, axis=(1, 2))
            elif p_i == 1:
                c1t_a = C1_t[act][None, :, :] + d_t
                i_sq = float(np.sum((C0_t - 10.0 / 3.0) ** 2)) + inact_i1_sq + np.sum((c1t_a - 20.0 / 3.0) ** 2, axis=(1, 2))
            else:
                i_sq = np.full(C_cnt, float(np.sum((C0_t - 10.0 / 3.0) ** 2) + np.sum((C1_t - 20.0 / 3.0) ** 2)))
            i_rms = np.sqrt(i_sq / (2.0 * S * Mt))

            mx_t = np.maximum(inact_mx_t, np.max(c2t_a, axis=(1, 2)))
            mx_d = np.maximum(inact_mx_d, np.max(c2d_a, axis=(1, 2)))
            mx_e = np.maximum(inact_mx_e, np.max(c2e_a, axis=(1, 2)))

            scores = score_batch(t_rms, m_rms, d_rms, i_rms, h_batch, mx_t, mx_d, mx_e)
            best_idx = int(np.argmin(scores))
            new_loc = int(cand_locs[best_idx])
            new_q = int(cand_qs[best_idx])
            new_w = new_q / 8.0
            new_id = k0 + new_loc

            ids[i] = new_id
            loc[i] = new_loc
            w[i] = new_w
            if new_w > 0.0:
                dt_new = new_w * beams_t[act, new_id]
                dd_new = new_w * beams_d[act, new_id]
                de_new = new_w * beams_e[act, new_id]
                C2_t[act] += dt_new
                C2_d[act] += dd_new
                C2_e[act] += de_new
                if p_i == 0:
                    C0_t[act] += dt_new
                    C1_t[act] += dt_new
                elif p_i == 1:
                    C1_t[act] += dt_new

            if new_loc != old_loc or new_q != old_q:
                improved += 1
                cur_pmax = path_heats_matrix(loc, w)

        if improved == 0:
            break

    return ids, w


def evaluate_suite(solver_fn, label: str, cases, lid, lsig):
    t0 = time.perf_counter()
    rows = []
    for reg, name, c in cases:
        beams = ref_beams(c, lid, lsig)
        ids, w = solver_fn(c, beams)
        rep = replay_case(c, beams, ids, w)
        rows.append((reg, name, rep))
    dt = time.perf_counter() - t0
    print(f"\n=== {label} (elapsed {dt:.2f}s) ===")
    print(f"{'Case':8s} {'Regime':28s} {'Targ':>6s} {'Mot':>6s} {'Dist':>6s} {'Int':>6s} {'Heat':>6s} {'Safe':>5s} {'MxD':>5s} {'MxE':>5s} {'D95':>5s} {'V95':>5s}")
    for reg, name, r in rows:
        print(
            f"{name:8s} {reg:28s} {r['target']:6.3f} {r['motion']:6.3f} {r['distal']:6.2f} "
            f"{r['interim']:6.3f} {r['heat']:6.3f} {str(r['safety_ok']):>5s} "
            f"{r['max_distal_all']:5.2f} {r['max_entrance_all']:5.2f} {r['min_d95_all']:5.2f} {r['min_v95_all']:5.1f}"
        )
    for m in ("target", "motion", "distal", "interim", "heat"):
        vals = [r[m] for _, _, r in rows]
        pooled = float(np.mean(vals))
        reg_max = max(max(rows[2 * k][2][m], rows[2 * k + 1][2][m]) for k in range(6))
        p_lim = POOLED_LIMITS[m]
        r_lim = REGIME_LIMITS[m]
        p_hd = (1.0 - pooled / p_lim) * 100.0
        r_hd = (1.0 - reg_max / r_lim) * 100.0
        ok = (pooled <= p_lim) and (reg_max <= r_lim)
        print(f"  {m:8s}: pooled={pooled:.4f} / {p_lim:.3f} ({p_hd:+5.1f}%) | reg_max={reg_max:.4f} / {r_lim:.3f} ({r_hd:+5.1f}%) | {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    lid, lsig = load_beam_table("/workspace/Simulations/beam.dat")
    cases = build_six_regimes()
    evaluate_suite(solve_strong_qp_projection_baseline, "STRONG QP-PROJECTION BASELINE", cases, lid, lsig)
    evaluate_suite(solve_independent_oracle, "INDEPENDENT BLIND ORACLE", cases, lid, lsig)
