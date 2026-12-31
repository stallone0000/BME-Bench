"""Fast block-structured joint GN calibration benchmark for our 12-regime phantom."""
from __future__ import annotations

import time
import numpy as np
import steering
import selectivity
import b_phantom

LIMITS = dict(
    drive_pooled=0.00625,
    drive_worst=0.00785,
    threshold_pooled=0.01160,
    threshold_worst=0.01410,
    miss_pooled=0.00198,
    miss_worst=0.00255,
    false_pooled=0.00131,
    false_worst=0.00193,
    curve_pooled=0.01125,
    curve_worst=0.01425,
)


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    w = np.maximum(v - theta, 0.0)
    return w / w.sum()


def _project_gain(g: np.ndarray) -> np.ndarray:
    g = np.clip(g, 0.2, 3.5)
    for _ in range(15):
        diff = 1.0 - g.mean()
        if abs(diff) < 1e-12:
            break
        free = ((g > 0.2 + 1e-12) | (diff > 0)) & ((g < 3.5 - 1e-12) | (diff < 0))
        if not np.any(free):
            break
        g[free] = np.clip(g[free] + diff * len(g) / free.sum(), 0.2, 3.5)
    return g


def _tukey_weights(r: np.ndarray, scale: float, c: float = 4.2) -> np.ndarray:
    u = np.abs(r) / max(scale * c, 1e-6)
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def _huber_weights(r: np.ndarray, delta: float) -> np.ndarray:
    ar = np.abs(r)
    return np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))


def _l1_weights(r: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return 1.0 / np.maximum(np.abs(r), eps)


def _peak_and_jac_epoch(bank: np.ndarray, offsets: np.ndarray,
                        m_vec: np.ndarray, g_vec: np.ndarray,
                        pat: np.ndarray):
    P = bank.shape[0]
    F = len(offsets) - 1
    M = pat.shape[0]
    A = np.tensordot(m_vec, bank, axes=([0], [1]))  # (P, 20)
    gw = g_vec[:, None] * pat.T  # (20, M)
    U = A @ gw  # (P, M)
    absU = np.abs(U)

    lens = np.diff(offsets)
    if np.all(lens == lens[0]):
        Lf = int(lens[0])
        idx = np.argmax(absU.reshape(F, Lf, M), axis=1)
        p_star = offsets[:-1, None] + idx
    else:
        p_star = np.empty((F, M), dtype=np.int64)
        for f in range(F):
            s0, s1 = offsets[f], offsets[f + 1]
            p_star[f] = s0 + np.argmax(absU[s0:s1], axis=0)

    m_grid = np.arange(M)[None, :]
    vals = U[p_star, m_grid]
    D = np.maximum(np.abs(vals), 1e-6)
    sgn = np.where(vals >= 0.0, 1.0, -1.0)
    inv_D = sgn / D

    U_banks = (bank.reshape(P * 4, 20) @ gw).reshape(P, 4, M)
    dU_dm = U_banks[p_star, :, m_grid]            # (F, M, 4)
    dU_dg = A[p_star] * pat[None, :, :]           # (F, M, 20)
    dlogD_dm = dU_dm * inv_D[:, :, None]
    dlogD_dlg = (dU_dg * g_vec[None, None, :]) * inv_D[:, :, None]
    return D, dlogD_dm, dlogD_dlg


def _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs):
    D = steering.drives(bank, offsets, mix, gain, pattern)
    tau = np.exp(log_tau)
    pred_sd = log_rho[None, :, None] + np.log1p(tau[None, :, None] / width[:, None, :])
    raw = log_y + np.log(D) - pred_sd  # (E, F, M)
    wt = np.where(obs, w_obs, 0.0)
    wt_sum = np.sum(wt, axis=1) + 1e-12  # (E, M)
    se = np.sum(wt * raw, axis=1) / wt_sum
    se = se - np.mean(se, axis=1, keepdims=True)
    res = raw - se[:, None, :]
    loss = float(np.sum(wt * res * res))
    return D, se, res, loss


def _joint_gn_step_fast(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
                        damping: float = 1e-3, update_field: bool = True):
    """Fast block-structured joint Gauss-Newton step eliminating s_e via exact Schur complement."""
    E, F, M = log_y.shape
    wt = np.where(obs, w_obs, 0.0)
    wt_sum = np.sum(wt, axis=1) + 1e-12  # (E, M)

    tau = np.exp(log_tau)
    ratio = tau[None, :, None] / width[:, None, :]
    pred_sd = log_rho[None, :, None] + np.log1p(ratio)
    j_lt = -ratio / (1.0 + ratio)  # (E, F, M)

    off_field = 24 * E if update_field else 0
    P_dim = off_field + 2 * F
    H = np.zeros((P_dim, P_dim), dtype=np.float64)
    g_rhs = np.zeros(P_dim, dtype=np.float64)

    # Notice: J_proj = J - Jbar_c, where Jbar_c[m] = Jbar[m] - mean_m'(Jbar[m'])
    # Let P_m = Jbar[m], meanP = mean_m(Jbar).
    # For any two columns u, v:
    # sum_{f,m} w_{f,m} (u_{f,m} - u_c[m]) (v_{f,m} - v_c[m])
    # = sum_{f,m} w u v - sum_m W_m (u_bar[m] v_c[m] + v_bar[m] u_c[m] - u_c[m] v_c[m])
    # Even simpler and exact: compute J^T W J (sparse!) and subtract the rank-M Schur term!
    # Wait: let's verify exact matrix identity for zero-mean constraint on s_e:
    # s_e = Q u_bar where Q = I_M - (1/M) 1 1^T, u_bar = W_M^{-1} (S^T W J)
    # Wait: r_proj = r - S s_e, J_proj = J - S Q W_M^{-1} S^T W J
    # So J_proj^T W J_proj = J^T W J - J^T W S (W_M^{-1} Q^T W_M + W_M Q W_M^{-1} - W_M^{-1} Q^T W_M Q W_M^{-1}) ...
    # Easier: form M x n_loc matrix B = Jbar_c (tiny: 96 x 168!) and A = Jbar (96 x 168!):
    # J_proj^T W J_proj = J^T W J - (A^T (W_M * B) + B^T (W_M * A) - B^T (W_M * B))!
    # Let's double check:
    # sum_{f,m} w_{f,m} (J - B) (J - B)^T
    # = sum_{f,m} w J J^T - sum_m (sum_f w J) B_m^T - sum_m B_m (sum_f w J)^T + sum_m W_m B_m B_m^T
    # Since sum_f w_{f,m} J_{f,m} = W_m A_m:
    # = J^T W J - A^T (W_m B) - B^T (W_m A) + B^T (W_m B) !! EXACT TO MACHINE PRECISION AND O(M * P^2)!!
    cur_loss = 0.0
    for e in range(E):
        if update_field:
            D_e, dm_e, dlg_e = _peak_and_jac_epoch(bank, offsets, mix[e], gain[e], pattern[e])
            Jf = np.concatenate([dm_e, dlg_e], axis=2)  # (F, M, 24)
        else:
            D_e = steering.drives(bank, offsets, mix[e:e+1], gain[e:e+1], pattern[e:e+1])[0]
            Jf = None

        raw_e = log_y[e] + np.log(D_e) - pred_sd[e]
        wt_e = wt[e]          # (F, M)
        ws_e = wt_sum[e]      # (M,)
        se = np.sum(wt_e * raw_e, axis=0) / ws_e
        se = se - se.mean()
        r_e = raw_e - se[None, :]
        cur_loss += float(np.sum(wt_e * r_e * r_e))

        # Local indices: [field (24 if update_field), lr (F), lt (F)]
        n_f = 24 if update_field else 0
        n_loc = n_f + 2 * F
        H_loc = np.zeros((n_loc, n_loc), dtype=np.float64)
        rhs_loc = np.zeros(n_loc, dtype=np.float64)

        # Build A (M, n_loc) = Jbar and J^T W J + J^T W r directly using block structure
        A_mat = np.zeros((M, n_loc), dtype=np.float64)
        w_r = wt_e * r_e  # (F, M)

        if update_field:
            Jf2 = Jf.reshape(F * M, 24)
            wf = wt_e.reshape(F * M)
            Jfw = Jf2 * wf[:, None]
            H_loc[:24, :24] = Jfw.T @ Jf2
            rhs_loc[:24] = -(Jfw.T @ r_e.reshape(F * M))
            # Cross blocks field vs (lr, lt):
            # lr_f col has -1 on fiber f -> sum_m w_{f,m} Jf[f,m,:] * (-1)
            H_f_lr = -np.sum(wt_e[:, :, None] * Jf, axis=1)             # (F, 24)
            H_f_lt = np.sum((wt_e * j_lt[e])[:, :, None] * Jf, axis=1)  # (F, 24)
            H_loc[:24, 24:24+F] = H_f_lr.T
            H_loc[24:24+F, :24] = H_f_lr
            H_loc[:24, 24+F:] = H_f_lt.T
            H_loc[24+F:, :24] = H_f_lt
            A_mat[:, :24] = np.sum(wt_e[:, :, None] * Jf, axis=0) / ws_e[:, None]

        # Fiber diagonal blocks (lr, lt):
        d_rr = np.sum(wt_e, axis=1)                        # (F,)
        d_rt = -np.sum(wt_e * j_lt[e], axis=1)             # (F,)
        d_tt = np.sum(wt_e * j_lt[e] * j_lt[e], axis=1)    # (F,)
        idx_f = np.arange(F)
        H_loc[n_f + idx_f, n_f + idx_f] = d_rr
        H_loc[n_f + idx_f, n_f + F + idx_f] = d_rt
        H_loc[n_f + F + idx_f, n_f + idx_f] = d_rt
        H_loc[n_f + F + idx_f, n_f + F + idx_f] = d_tt

        rhs_loc[n_f : n_f + F] = np.sum(w_r, axis=1)                 # -(-1 * w_r) = +w_r
        rhs_loc[n_f + F :] = -np.sum(w_r * j_lt[e], axis=1)

        # A_mat for lr and lt: (M, F)
        A_mat[:, n_f : n_f + F] = (-wt_e / ws_e[None, :]).T
        A_mat[:, n_f + F :] = ((wt_e * j_lt[e]) / ws_e[None, :]).T

        B_mat = A_mat - np.mean(A_mat, axis=0, keepdims=True)  # (M, n_loc)
        wA = ws_e[:, None] * A_mat
        wB = ws_e[:, None] * B_mat
        # Subtract Schur correction: A^T (W B) + B^T (W A) - B^T (W B)
        AB = A_mat.T @ wB
        H_loc -= (AB + AB.T - B_mat.T @ wB)
        # Also subtract B^T (sum_f w_{f,m} r_{f,m}) from rhs_loc (remember rhs = -(J - B)^T W r)
        wr_sum_m = np.sum(w_r, axis=0)  # (M,)
        rhs_loc += B_mat.T @ wr_sum_m

        if update_field:
            idx_map = np.concatenate([
                np.arange(e * 4, (e + 1) * 4),
                np.arange(E * 4 + e * 20, E * 4 + (e + 1) * 20),
                np.arange(off_field, off_field + 2 * F),
            ])
        else:
            idx_map = np.arange(2 * F)
        H[np.ix_(idx_map, idx_map)] += H_loc
        g_rhs[idx_map] += rhs_loc

    # Equality constraints
    C_rows = []
    if update_field:
        for e in range(E):
            row_m = np.zeros(P_dim)
            row_m[e * 4 : (e + 1) * 4] = 1.0
            C_rows.append(row_m)
            row_g = np.zeros(P_dim)
            row_g[E * 4 + e * 20 : E * 4 + (e + 1) * 20] = gain[e]
            C_rows.append(row_g)
            # Only freeze boundary component if its gradient is strictly worse than active components' mean!
            m_grad = g_rhs[e * 4 : (e + 1) * 4]
            active_m = mix[e] > 1e-6
            if np.any(active_m):
                lam_est = float(np.mean(m_grad[active_m]))
                for b in range(4):
                    if mix[e, b] <= 1e-6 and m_grad[b] < lam_est - 1e-6:
                        row_b = np.zeros(P_dim)
                        row_b[e * 4 + b] = 1.0
                        C_rows.append(row_b)

    # Levenberg-Marquardt damping retry loop (ensures monotone decrease without blowing up!)
    lam = damping
    for _lm in range(6):
        Hd = H.copy()
        Hd[np.arange(P_dim), np.arange(P_dim)] += lam * (1.0 + np.maximum(np.diag(H), 1e-3))
        try:
            if C_rows:
                C = np.asarray(C_rows, dtype=np.float64)
                nc = C.shape[0]
                K = np.zeros((P_dim + nc, P_dim + nc), dtype=np.float64)
                K[:P_dim, :P_dim] = Hd
                K[:P_dim, P_dim:] = C.T
                K[P_dim:, :P_dim] = C
                b_kkt = np.zeros(P_dim + nc, dtype=np.float64)
                b_kkt[:P_dim] = g_rhs
                sol = np.linalg.solve(K, b_kkt)[:P_dim]
            else:
                sol = np.linalg.solve(Hd, g_rhs)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        if update_field:
            dm = np.clip(sol[: 4 * E].reshape(E, 4), -0.35, 0.35)
            dlg = np.clip(sol[4 * E : 24 * E].reshape(E, 20), -0.5, 0.5)
        else:
            dm = np.zeros_like(mix)
            dlg = np.zeros_like(gain)
        dlr = np.clip(sol[off_field : off_field + F], -0.5, 0.5)
        dlt = np.clip(sol[off_field + F :], -0.7, 0.7)

        for step in (1.0, 0.5, 0.25):
            if update_field:
                m_try = np.array([_project_simplex(mix[e] + step * dm[e]) for e in range(E)])
                g_try = np.array([_project_gain(gain[e] * np.exp(step * dlg[e])) for e in range(E)])
            else:
                m_try, g_try = mix, gain
            lr_try = np.clip(log_rho + step * dlr, np.log(0.5), np.log(180.0))
            lt_try = np.clip(log_tau + step * dlt, np.log(15.0), np.log(1200.0))
            _, _, _, loss_try = _eval_full_res(bank, offsets, m_try, g_try, lr_try, lt_try, pattern, width, log_y, obs, w_obs)
            if loss_try < cur_loss - 1e-12:
                return m_try, g_try, lr_try, lt_try, True
        lam *= 10.0

    return mix, gain, log_rho, log_tau, False


def solve_study(study: dict, mode: str = "principled") -> dict:
    bank, offsets = steering.load_af(study["xyz"], study["lengths"], study["ve"])
    measured = study["measured"]
    pattern = study["pattern"]
    width = study["width"]
    E, F, M = measured.shape
    obs = np.isfinite(measured) & (measured > 0)
    log_y = np.where(obs, np.log(np.where(obs, measured, 1.0)), 0.0)

    mix = np.full((E, 4), 0.25, dtype=np.float64)
    gain = np.ones((E, 20), dtype=np.float64)
    log_rho = np.full(F, np.log(22.0), dtype=np.float64)
    log_tau = np.full(F, np.log(160.0), dtype=np.float64)

    if mode == "decoupled_static":
        w_obs = np.ones_like(log_y)
        for it in range(10):
            _, _, log_rho, log_tau, _ = _joint_gn_step_fast(
                bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
                damping=1e-3, update_field=False
            )
            _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
            mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.015)
            w_obs = _huber_weights(res, 1.345 * mad) if it < 4 else _tukey_weights(res, mad, c=4.0)
        return dict(mix=mix, gain=gain, rho=np.exp(log_rho), tau=np.exp(log_tau))

    # Warm-start (log_rho, log_tau) at uniform mix/gain
    w_obs = np.ones_like(log_y)
    for it in range(3):
        _, _, log_rho, log_tau, _ = _joint_gn_step_fast(
            bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
            damping=1e-2, update_field=False
        )
        _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
        mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.03)
        w_obs = _huber_weights(res, 1.345 * mad)

    # Probe simplex candidates for mix initialization per epoch
    candidates = [
        np.array([0.25, 0.25, 0.25, 0.25]),
        np.array([0.70, 0.10, 0.10, 0.10]),
        np.array([0.10, 0.70, 0.10, 0.10]),
        np.array([0.10, 0.10, 0.70, 0.10]),
        np.array([0.10, 0.10, 0.10, 0.70]),
    ]
    pred_sd = log_rho[None, :, None] + np.log1p(np.exp(log_tau)[None, :, None] / width[:, None, :])
    for e in range(E):
        best_l = np.inf
        best_m = mix[e].copy()
        for cand in candidates:
            pe = steering.drives(bank, offsets, cand[None, :], gain[e:e+1], pattern[e:e+1])[0]
            re = log_y[e] + np.log(pe) - pred_sd[e]
            se = np.nanmedian(np.where(obs[e], re, np.nan), axis=0)
            se = np.nan_to_num(se, nan=0.0)
            se -= se.mean()
            diff = (re - se[None, :])[obs[e]]
            loss = float(np.mean(np.minimum(np.abs(diff), 0.25)))
            if loss < best_l:
                best_l = loss
                best_m = cand.copy()
        mix[e] = best_m

    if mode == "decoupled_2stage":
        # Stage 1: fit mix/gain with fixed initial (rho, tau) using Huber
        for it in range(10):
            _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
            mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.02)
            w_obs = _huber_weights(res, 1.345 * mad)
            m_new, g_new, _, _, _ = _joint_gn_step_fast(
                bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
                damping=1e-3, update_field=True
            )
            mix, gain = m_new, g_new
        # Stage 2: fit (rho, tau) with fixed mix/gain using Tukey
        for it in range(8):
            _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
            mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.015)
            w_obs = _tukey_weights(res, mad, c=4.0)
            _, _, log_rho, log_tau, _ = _joint_gn_step_fast(
                bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
                damping=1e-4, update_field=False
            )
        return dict(mix=mix, gain=gain, rho=np.exp(log_rho), tau=np.exp(log_tau))

    # Stage 1: Converge fully with Huber IRLS (10 iters) so mix/gain/rho/tau are in the exact global basin!
    for it in range(10):
        _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
        mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.015)
        if mode == "l1_joint":
            w_obs = _l1_weights(res, max(0.05 * mad, 1e-4))
        else:
            w_obs = _huber_weights(res, 1.345 * mad)
        mix, gain, log_rho, log_tau, _ = _joint_gn_step_fast(
            bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
            damping=1e-3 if it < 4 else 1e-5, update_field=True
        )

    # Stage 2: Refinement (Huber/L1 stay on Huber/L1; principled switches to redescending Tukey biweight!)
    for it in range(8):
        _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
        mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.012)
        if mode == "huber_joint":
            w_obs = _huber_weights(res, 1.345 * mad)
        elif mode == "l1_joint":
            w_obs = _l1_weights(res, max(0.05 * mad, 1e-4))
        else:
            c_val = 4.685 if it < 3 else 3.8
            w_obs = _tukey_weights(res, mad, c=c_val)
        mix, gain, log_rho, log_tau, _ = _joint_gn_step_fast(
            bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
            damping=1e-5, update_field=True
        )

    return dict(mix=mix, gain=gain, rho=np.exp(log_rho), tau=np.exp(log_tau))


def evaluate_mode(mode: str, n_preps: int = 6):
    t0 = time.perf_counter()
    reg_scores = []
    act_fracs = []
    mask_fracs = []
    for r_idx, cfg in enumerate(b_phantom.REGIMES):
        preps = []
        for p_idx in range(n_preps):
            study, truth = b_phantom.generate_preparation(r_idx, p_idx)
            pred = solve_study(study, mode=mode)
            sc = b_phantom.score_preparation(study, truth, pred)
            preps.append(sc)
            act_fracs.append(sc["active_frac"])
            mask_fracs.append(sc["mask_frac"])
        rm = {k: float(np.mean([p[k] for p in preps])) for k in ("drive", "threshold", "miss", "false", "curve")}
        rm["miss_prio"] = (2.0 * rm["miss"] + rm["false"]) / 3.0
        rm["false_prio"] = (rm["miss"] + 2.0 * rm["false"]) / 3.0
        rm["name"] = cfg["name"]
        reg_scores.append(rm)
    elapsed = time.perf_counter() - t0

    summary = dict(
        drive_pooled=float(np.mean([r["drive"] for r in reg_scores])),
        drive_worst=float(np.max([r["drive"] for r in reg_scores])),
        threshold_pooled=float(np.mean([r["threshold"] for r in reg_scores])),
        threshold_worst=float(np.max([r["threshold"] for r in reg_scores])),
        miss_pooled=float(np.mean([r["miss"] for r in reg_scores])),
        miss_worst=float(np.max([r["miss_prio"] for r in reg_scores])),
        false_pooled=float(np.mean([r["false"] for r in reg_scores])),
        false_worst=float(np.max([r["false_prio"] for r in reg_scores])),
        curve_pooled=float(np.mean([r["curve"] for r in reg_scores])),
        curve_worst=float(np.max([r["curve"] for r in reg_scores])),
    )
    print(f"\n=== MODE: {mode} (n_preps={n_preps}, elapsed={elapsed:.1f}s) ===", flush=True)
    print(f"Active frac: min={min(act_fracs):.3f}, mean={np.mean(act_fracs):.3f}, max={max(act_fracs):.3f} | "
          f"Mask frac: min={min(mask_fracs):.3f}, mean={np.mean(mask_fracs):.3f}", flush=True)
    fails = 0
    for k, lim in LIMITS.items():
        val = summary[k]
        ok = val <= lim
        if not ok:
            fails += 1
        headroom = (lim - val) / lim * 100.0
        print(f"  {k:18s}: {val:.6f}  (limit {lim:.5f})  {'PASS' if ok else 'FAIL'}  headroom={headroom:+.1f}%", flush=True)
    print(f"  TOTAL FAILS: {fails}/10", flush=True)
    print("  Per-regime breakdown (drive / thresh / miss_prio / false_prio / curve):", flush=True)
    for r in reg_scores:
        print(f"    {r['name']:32s}: D={r['drive']:.5f}  T={r['threshold']:.5f}  Mp={r['miss_prio']:.5f}  Fp={r['false_prio']:.5f}  C={r['curve']:.5f}", flush=True)


if __name__ == "__main__":
    import sys
    n_p = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    modes = sys.argv[2:] if len(sys.argv) > 2 else ["principled", "huber_joint", "l1_joint", "decoupled_2stage", "decoupled_static"]
    for m in modes:
        evaluate_mode(m, n_preps=n_p)
