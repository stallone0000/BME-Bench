"""Control 4: Strong competent baseline.
A genuinely competent, bug-free full solver implementing:
  - exact pRF subject_maps
  - exact AR(1) temporal whitening & Woodbury spatial whitening
  - exact nuisance projection
  - exact latent SMS paired-plane navigator search (u, a)
  - robust slab-fault detection & EM imputation
  - exact nonlinear fast adaptation Q, slow load S within runs, and delayed venous drainage
  - exact gaze offset registration O[r, b]
  - joint L-BFGS MAP optimization with analytic adjoints
ONLY omitting cross-run slow vascular carryover (resetting S=0 at each test run boundary,
a classic competent per-run modeling shortcut)."""
from pathlib import Path

HELPER_CODE = r'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

def build_maps_exact(scan, tuning):
    xy, sigma, gaze = scan["xy"], scan["sigma"], scan["gaze"]
    g_pts = np.linspace(-3.5, 3.5, 8)
    xx, yy = np.meshgrid(g_pts, g_pts)
    gx, gy = xx.ravel(), yy.ravel()
    cx = gaze[:, None, 0] + xy[None, :, 0]
    cy = gaze[:, None, 1] + xy[None, :, 1]
    d2 = (gx[None, None, :] - cx[:, :, None]) ** 2 + (gy[None, None, :] - cy[:, :, None]) ** 2
    d2 -= d2.min(axis=-1, keepdims=True)
    kern = np.exp(-d2 / (2.0 * sigma[None, :, None] ** 2))
    g = kern / kern.sum(axis=-1, keepdims=True)
    J, V = gaze.shape[0], xy.shape[0]
    M = np.empty((J, V, 128), dtype=np.float64)
    M[:, :, :64] = g * tuning[None, :, 0:1]
    M[:, :, 64:] = g * tuning[None, :, 1:2]
    return np.ascontiguousarray(M)

def apply_mixing(D, run, u_seg, a_seg):
    seg, leak, alias = run["segment"], run["leak"], run["alias"]
    A = np.empty_like(D)
    for s in range(int(seg.max()) + 1):
        m = (seg == s)
        f = leak[m, u_seg[s]][:, None]
        A[m] = (1.0 - f) * D[m] + f * D[m][:, alias[a_seg[s]]]
    return A

def build_temporal_whiten(keep, rho, z):
    idx = np.where(keep)[0]
    m = len(idx)
    r_val = float(rho)
    dt = np.diff(idx)
    a = r_val ** dt
    s = np.sqrt(np.maximum(1.0 - a * a, 1e-12))
    L_inv = np.zeros((m, m), dtype=np.float64)
    L_inv[0, 0] = 1.0
    for k in range(1, m):
        L_inv[k, k] = 1.0 / s[k - 1]
        L_inv[k, k - 1] = -a[k - 1] / s[k - 1]
    Qz, _ = np.linalg.qr(L_inv @ z[idx])
    P_op = L_inv - Qz @ (Qz.T @ L_inv)
    return idx, L_inv, Qz, P_op

def build_spatial_inv(noise, modes):
    inv_d = 1.0 / (noise * noise)
    L = modes.shape[1]
    DinvU = inv_d[:, None] * modes
    core_cho = cho_factor(np.eye(L) + modes.T @ DinvU)
    def apply_Sinv(R):
        t1 = R * inv_d[None, :]
        sol = cho_solve(core_cho, (R @ DinvU).T).T
        return t1 - sol @ DinvU.T
    return inv_d, apply_Sinv

def calibrate_strong(localizer):
    xy, sigma, group = localizer["xy"], localizer["sigma"], localizer["group"]
    noise, modes, rho = localizer["noise"], localizer["modes"], localizer["rho"]
    gaze, known = localizer["gaze"], localizer["known"]
    run = localizer["runs"][0]
    V, E, T = len(sigma), len(run["slot"]), run["y"].shape[0]
    idx, L_inv, Qz, P_op = build_temporal_whiten(run["keep"], rho, run["z"])
    inv_d, apply_Sinv = build_spatial_inv(noise, modes)

    g_pts = np.linspace(-3.5, 3.5, 8)
    xx, yy = np.meshgrid(g_pts, g_pts)
    gx, gy = xx.ravel(), yy.ravel()
    j = run["options"][0, run["look"]]
    cx = gaze[j, 0][:, None] + xy[None, :, 0]
    cy = gaze[j, 1][:, None] + xy[None, :, 1]
    d2 = (gx[None, None, :] - cx[:, :, None]) ** 2 + (gy[None, None, :] - cy[:, :, None]) ** 2
    d2 -= d2.min(axis=-1, keepdims=True)
    kern = np.exp(-d2 / (2.0 * sigma[None, :, None] ** 2))
    g_ev = kern / kern.sum(axis=-1, keepdims=True)
    U_ev = known[run["slot"]]
    phi0 = np.einsum("evp,ep->ev", g_ev, U_ev[:, :64])
    phi1 = np.einsum("evp,ep->ev", g_ev, U_ev[:, 64:])

    G = run["h"].shape[0]
    g_idx = [np.where(group == g)[0] for g in range(G)]
    h, delayed, drain = run["h"], run["delayed"], run["drain"]
    strength, tonic = run["strength"], run["tonic"]
    retain, wash = run["retain"], run["wash"]
    base, divert = run["base"], run["divert"]
    seg, leak, alias = run["segment"], run["leak"], run["alias"]
    n_seg, n_align = int(seg.max()) + 1, alias.shape[0]
    y_obs = run["y"][idx]
    y_proj = P_op @ y_obs
    z_t = L_inv @ run["z"][idx]

    def fwd_D(W):
        d = phi0 * W[None, :, 0] + phi1 * W[None, :, 1]
        H = (d * d) / (0.64 + d * d)
        Q_cur, S_cur = np.zeros(V), np.zeros(V)
        b, B_del = np.empty((E, V)), np.empty((E, V))
        for e in range(E):
            be = d[e] / (1.0 + strength * Q_cur + tonic * S_cur)
            b[e] = be
            B_del[e] = be * (base + divert * (0.6 * H[e] + 0.4 * S_cur))
            if e < E - 1:
                Q_cur = retain[e] * Q_cur + (1.0 - retain[e]) * H[e]
            S_cur = wash[e] * S_cur + (1.0 - wash[e]) * H[e]
        b_p = b - B_del
        D = np.zeros((T, V))
        for g in range(G):
            gi = g_idx[g]
            if len(gi):
                D[:, gi] += h[g] @ b_p[:, gi]
                D[:, drain[gi]] += delayed[g] @ B_del[:, gi]
        return D

    def make_obj(u_seg, a_seg, y_em):
        def fn(W_flat):
            W = W_flat.reshape(V, 2)
            d = phi0 * W[None, :, 0] + phi1 * W[None, :, 1]
            denom_H = 0.64 + d * d
            H = (d * d) / denom_H
            Q_cur, S_cur = np.zeros(V), np.zeros(V)
            b, B_del = np.empty((E, V)), np.empty((E, V))
            inv_den, frac = np.empty((E, V)), np.empty((E, V))
            for e in range(E):
                inv_den[e] = 1.0 / (1.0 + strength * Q_cur + tonic * S_cur)
                be = d[e] * inv_den[e]
                b[e] = be
                fr = base + divert * (0.6 * H[e] + 0.4 * S_cur)
                frac[e] = fr
                B_del[e] = be * fr
                if e < E - 1:
                    Q_cur = retain[e] * Q_cur + (1.0 - retain[e]) * H[e]
                S_cur = wash[e] * S_cur + (1.0 - wash[e]) * H[e]
            b_p = b - B_del
            D = np.zeros((T, V))
            for g in range(G):
                gi = g_idx[g]
                if len(gi):
                    D[:, gi] += h[g] @ b_p[:, gi]
                    D[:, drain[gi]] += delayed[g] @ B_del[:, gi]
            A = apply_mixing(D, run, u_seg, a_seg)
            R_proj = P_op @ (A[idx] - y_em)
            SR = apply_Sinv(R_proj)
            loss = 0.5 * float(np.sum(R_proj * SR))
            gA = np.zeros((T, V))
            gA[idx] = P_op.T @ SR
            gD = np.zeros((T, V))
            for s_i in range(n_seg):
                m_s = (seg == s_i)
                f = leak[m_s, u_seg[s_i]][:, None]
                gD[m_s] = (1.0 - f) * gA[m_s] + f * gA[m_s][:, alias[a_seg[s_i]]]
            gb_p, gB_del = np.empty((E, V)), np.zeros((E, V))
            for g in range(G):
                gi = g_idx[g]
                if len(gi):
                    gb_p[:, gi] = h[g].T @ gD[:, gi]
                    gB_del[:, gi] = delayed[g].T @ gD[:, drain[gi]]
            gb = gb_p + gB_del * frac
            gH = gB_del * b * divert * 0.6
            gS_direct = gB_del * b * divert * 0.4
            gQ_next, gS_next = np.zeros(V), np.zeros(V)
            gd = np.empty((E, V))
            for e in range(E - 1, -1, -1):
                gH_e = gH[e] + (1.0 - wash[e]) * gS_next + ((1.0 - retain[e]) * gQ_next if e < E - 1 else 0.0)
                gS_e = gS_direct[e] + wash[e] * gS_next - gb[e] * b[e] * inv_den[e] * tonic
                gQ_e = (retain[e] * gQ_next if e < E - 1 else 0.0) - gb[e] * b[e] * inv_den[e] * strength
                gd[e] = gb[e] * inv_den[e] + gH_e * (1.28 * d[e] / (denom_H[e] * denom_H[e]))
                gQ_next, gS_next = gQ_e, gS_e
            gW = np.empty((V, 2))
            gW[:, 0] = np.sum(gd * phi0, axis=0)
            gW[:, 1] = np.sum(gd * phi1, axis=0)
            return loss, gW.ravel()
        return fn

    W_cur = np.zeros((V, 2))
    for g in range(G):
        gi = g_idx[g]
        if not len(gi):
            continue
        hg = h[g][idx]
        for v in gi:
            Xp = P_op @ np.stack([hg @ phi0[:, v], hg @ phi1[:, v]], axis=-1)
            W_cur[v] = np.linalg.lstsq(Xp, y_proj[:, v], rcond=None)[0]
    W_cur = np.clip(W_cur, -1.8, 1.8)
    u_seg = np.zeros(n_seg, dtype=np.int64)
    a_seg = np.zeros(n_seg, dtype=np.int64)
    y_em = y_obs.copy()
    has_slabs = (V >= 24 and V % 24 == 0)

    for it in range(3 if has_slabs else 1):
        D = fwd_D(W_cur)
        A_cur = apply_mixing(D, run, u_seg, a_seg)
        beta_hat = np.linalg.lstsq(z_t, L_inv @ (y_em - A_cur[idx]), rcond=None)[0]
        y_clean = y_obs - run["z"][idx] @ beta_hat
        seg_obs = seg[idx]
        for s_i in range(n_seg):
            m_s = (seg_obs == s_i)
            if not np.any(m_s):
                continue
            best_sc, best_ua = np.inf, (0, 0)
            D_s, y_s = D[idx[m_s]], y_clean[m_s]
            for u_c in range(2):
                f = leak[idx[m_s], u_c][:, None]
                for a_c in range(n_align):
                    diff = y_s - ((1.0 - f) * D_s + f * D_s[:, alias[a_c]])
                    sc = float(np.sum(np.minimum((diff * diff) * inv_d[None, :], 9.0)))
                    if sc < best_sc:
                        best_sc, best_ua = sc, (u_c, a_c)
            u_seg[s_i], a_seg[s_i] = best_ua
        A_cur = apply_mixing(D, run, u_seg, a_seg)
        if has_slabs:
            res_raw = y_obs - A_cur[idx] - run["z"][idx] @ beta_hat
            n_sl = V // 24
            slab_means = ((res_raw ** 2) * inv_d[None, :]).reshape(len(idx), n_sl, 24).mean(axis=2)
            slab_med = np.median(slab_means, axis=1, keepdims=True)
            is_fault = (slab_means > np.maximum(3.0, 2.5 * slab_med + 1.5))
            y_em = y_obs.copy()
            if np.any(is_fault):
                f_vox = np.repeat(is_fault, 24, axis=1)
                y_em[f_vox] = A_cur[idx][f_vox] + (run["z"][idx] @ beta_hat)[f_vox]
                beta_hat = np.linalg.lstsq(z_t, L_inv @ (y_em - A_cur[idx]), rcond=None)[0]
                y_em[f_vox] = A_cur[idx][f_vox] + (run["z"][idx] @ beta_hat)[f_vox]
        res = minimize(make_obj(u_seg, a_seg, y_em), W_cur.ravel(), method="L-BFGS-B", jac=True,
                       options={"maxiter": 35, "ftol": 1e-10, "gtol": 1e-6})
        W_cur = res.x.reshape(V, 2)
    return np.ascontiguousarray(W_cur, dtype=np.float64)

def recover_strong_no_carryover(scan, maps):
    group = scan["group"]
    noise, modes, rho, cov = scan["noise"], scan["modes"], scan["rho"], scan["cov"]
    runs = scan["runs"]
    R, V, N = len(runs), maps.shape[1], len(runs[0]["slot"])
    B, K, G = int(runs[0]["epoch"].max()) + 1, runs[0]["options"].shape[0], runs[0]["h"].shape[0]
    g_idx = [np.where(group == g)[0] for g in range(G)]
    L_cov = np.linalg.cholesky(cov)
    run_ops = [build_temporal_whiten(runs[r]["keep"], rho, runs[r]["z"]) for r in range(R)]
    inv_d, apply_Sinv = build_spatial_inv(noise, modes)
    has_slabs = (V >= 24 and V % 24 == 0)

    def fwd_single_run(r, O_r, X):
        run = runs[r]
        slot = run["slot"]
        j = run["options"][O_r[run["epoch"]], run["look"]]
        d = np.einsum("evk,ek->ev", maps[j], X[slot])
        H = (d * d) / (0.64 + d * d)
        strength, tonic = run["strength"], run["tonic"]
        retain, wash = run["retain"], run["wash"]
        base, divert = run["base"], run["divert"]
        drain, h, delayed = run["drain"], run["h"], run["delayed"]
        T = h.shape[1]
        Q_cur, S_cur = np.zeros(V), np.zeros(V)  # <-- omits cross-run S carryover!
        b, B_del = np.empty((N, V)), np.empty((N, V))
        for e in range(N):
            be = d[e] / (1.0 + strength * Q_cur + tonic * S_cur)
            b[e] = be
            B_del[e] = be * (base + divert * (0.6 * H[e] + 0.4 * S_cur))
            if e < N - 1:
                Q_cur = retain[e] * Q_cur + (1.0 - retain[e]) * H[e]
            S_cur = wash[e] * S_cur + (1.0 - wash[e]) * H[e]
        b_p = b - B_del
        D = np.zeros((T, V))
        for g in range(G):
            gi = g_idx[g]
            if len(gi):
                D[:, gi] += h[g] @ b_p[:, gi]
                D[:, drain[gi]] += delayed[g] @ B_del[:, gi]
        return D

    def make_obj(run_indices, O_mat, u_list, a_list, y_em_list):
        # Whitened parameterization X = Z @ L_cov.T for fast L-BFGS convergence!
        def fn(Z_flat):
            Z = Z_flat.reshape(N, 128)
            X = Z @ L_cov.T
            loss = 0.5 * float(np.sum(Z * Z))
            gX = np.zeros_like(X)
            for r in run_indices:
                run = runs[r]
                idx, L_inv, Qz, P_op = run_ops[r]
                slot = run["slot"]
                j = run["options"][O_mat[r, run["epoch"]], run["look"]]
                M_ev = maps[j]
                d = np.einsum("evk,ek->ev", M_ev, X[slot])
                denom_H = 0.64 + d * d
                H = (d * d) / denom_H
                strength, tonic = run["strength"], run["tonic"]
                retain, wash = run["retain"], run["wash"]
                base, divert = run["base"], run["divert"]
                drain, h, delayed = run["drain"], run["h"], run["delayed"]
                T = h.shape[1]
                Q_cur, S_cur = np.zeros(V), np.zeros(V)  # omits cross-run carryover
                b, B_del = np.empty((N, V)), np.empty((N, V))
                inv_den, frac = np.empty((N, V)), np.empty((N, V))
                for e in range(N):
                    inv_den[e] = 1.0 / (1.0 + strength * Q_cur + tonic * S_cur)
                    be = d[e] * inv_den[e]
                    b[e] = be
                    fr = base + divert * (0.6 * H[e] + 0.4 * S_cur)
                    frac[e] = fr
                    B_del[e] = be * fr
                    if e < N - 1:
                        Q_cur = retain[e] * Q_cur + (1.0 - retain[e]) * H[e]
                    S_cur = wash[e] * S_cur + (1.0 - wash[e]) * H[e]
                b_p = b - B_del
                D = np.zeros((T, V))
                for g in range(G):
                    gi = g_idx[g]
                    if len(gi):
                        D[:, gi] += h[g] @ b_p[:, gi]
                        D[:, drain[gi]] += delayed[g] @ B_del[:, gi]
                A = apply_mixing(D, run, u_list[r], a_list[r])
                R_proj = P_op @ (A[idx] - y_em_list[r])
                SR = apply_Sinv(R_proj)
                loss += 0.5 * float(np.sum(R_proj * SR))
                gA = np.zeros((T, V))
                gA[idx] = P_op.T @ SR
                seg, leak, alias = run["segment"], run["leak"], run["alias"]
                gD = np.zeros_like(gA)
                for s_i in range(int(seg.max()) + 1):
                    m_s = (seg == s_i)
                    f = leak[m_s, u_list[r][s_i]][:, None]
                    gD[m_s] = (1.0 - f) * gA[m_s] + f * gA[m_s][:, alias[a_list[r][s_i]]]
                gb_p, gB_del = np.empty((N, V)), np.zeros((N, V))
                for g in range(G):
                    gi = g_idx[g]
                    if len(gi):
                        gb_p[:, gi] = h[g].T @ gD[:, gi]
                        gB_del[:, gi] = delayed[g].T @ gD[:, drain[gi]]
                gb = gb_p + gB_del * frac
                gH = gB_del * b * divert * 0.6
                gS_direct = gB_del * b * divert * 0.4
                gQ_next, gS_next = np.zeros(V), np.zeros(V)
                gd = np.empty((N, V))
                for e in range(N - 1, -1, -1):
                    gH_e = gH[e] + (1.0 - wash[e]) * gS_next + ((1.0 - retain[e]) * gQ_next if e < N - 1 else 0.0)
                    gS_e = gS_direct[e] + wash[e] * gS_next - gb[e] * b[e] * inv_den[e] * tonic
                    gQ_e = (retain[e] * gQ_next if e < N - 1 else 0.0) - gb[e] * b[e] * inv_den[e] * strength
                    gd[e] = gb[e] * inv_den[e] + gH_e * (1.28 * d[e] / (denom_H[e] * denom_H[e]))
                    gQ_next, gS_next = gQ_e, gS_e
                np.add.at(gX, slot, np.einsum("ev,evk->ek", gd, M_ev))
            gZ = Z + gX @ L_cov
            return loss, gZ.ravel()
        return fn

    O_cur = np.zeros((R, B), dtype=np.int64)
    u_list = [np.zeros(int(r["segment"].max()) + 1, dtype=np.int64) for r in runs]
    a_list = [np.zeros(int(r["segment"].max()) + 1, dtype=np.int64) for r in runs]
    y_em_list = [runs[r]["y"][run_ops[r][0]].copy() for r in range(R)]
    Z_cur = np.zeros((N, 128), dtype=np.float64)

    def update_seg_faults(r_indices, X_est, O_est):
        for r in r_indices:
            run = runs[r]
            idx, L_inv, Qz, P_op = run_ops[r]
            y_obs = run["y"][idx]
            D = fwd_single_run(r, O_est[r], X_est)
            z_t = L_inv @ run["z"][idx]
            A_cur = apply_mixing(D, run, u_list[r], a_list[r])
            beta_hat = np.linalg.lstsq(z_t, L_inv @ (y_em_list[r] - A_cur[idx]), rcond=None)[0]
            y_clean = y_obs - run["z"][idx] @ beta_hat
            seg_obs = run["segment"][idx]
            leak, alias = run["leak"], run["alias"]
            n_align = alias.shape[0]
            for s_i in range(int(run["segment"].max()) + 1):
                m_s = (seg_obs == s_i)
                if not np.any(m_s):
                    continue
                best_sc, best_ua = np.inf, (0, 0)
                D_s, y_s = D[idx[m_s]], y_clean[m_s]
                for u_c in range(2):
                    f = leak[idx[m_s], u_c][:, None]
                    for a_c in range(n_align):
                        diff = y_s - ((1.0 - f) * D_s + f * D_s[:, alias[a_c]])
                        sc = float(np.sum(np.minimum((diff * diff) * inv_d[None, :], 9.0)))
                        if sc < best_sc:
                            best_sc, best_ua = sc, (u_c, a_c)
                u_list[r][s_i], a_list[r][s_i] = best_ua
            A_cur = apply_mixing(D, run, u_list[r], a_list[r])
            if has_slabs:
                res_raw = y_obs - A_cur[idx] - run["z"][idx] @ beta_hat
                n_sl = V // 24
                slab_means = ((res_raw ** 2) * inv_d[None, :]).reshape(len(idx), n_sl, 24).mean(axis=2)
                slab_med = np.median(slab_means, axis=1, keepdims=True)
                is_fault = (slab_means > np.maximum(3.0, 2.5 * slab_med + 1.5))
                y_em = y_obs.copy()
                if np.any(is_fault):
                    f_vox = np.repeat(is_fault, 24, axis=1)
                    y_em[f_vox] = A_cur[idx][f_vox] + (run["z"][idx] @ beta_hat)[f_vox]
                    beta_hat = np.linalg.lstsq(z_t, L_inv @ (y_em - A_cur[idx]), rcond=None)[0]
                    y_em[f_vox] = A_cur[idx][f_vox] + (run["z"][idx] @ beta_hat)[f_vox]
                y_em_list[r] = y_em

    if R == 1:
        res = minimize(make_obj([0], O_cur, u_list, a_list, y_em_list), Z_cur.ravel(),
                       method="L-BFGS-B", jac=True, options={"maxiter": 20})
        X_cur = res.x.reshape(N, 128) @ L_cov.T
        return np.ascontiguousarray(O_cur, dtype=np.int64), np.ascontiguousarray(X_cur, dtype=np.float64)

    for it in range(2):
        res = minimize(make_obj([0], O_cur, u_list, a_list, y_em_list), Z_cur.ravel(),
                       method="L-BFGS-B", jac=True, options={"maxiter": 25})
        Z_cur = res.x.reshape(N, 128)
        update_seg_faults([0], Z_cur @ L_cov.T, O_cur)

    for r in range(1, R):
        run = runs[r]
        idx, L_inv, Qz, P_op = run_ops[r]
        y_obs = run["y"][idx]
        z_t = L_inv @ run["z"][idx]
        seg_obs = run["segment"][idx]
        n_seg, n_align = int(run["segment"].max()) + 1, run["alias"].shape[0]
        leak, alias = run["leak"], run["alias"]
        X_est = Z_cur @ L_cov.T
        for b_i in range(B):
            best_sc, best_k = np.inf, 0
            for k_c in range(K):
                O_r = O_cur[r].copy()
                O_r[b_i] = k_c
                D_r = fwd_single_run(r, O_r, X_est)
                beta_hat = np.linalg.lstsq(z_t, L_inv @ (y_obs - D_r[idx]), rcond=None)[0]
                y_clean = y_obs - run["z"][idx] @ beta_hat
                sc_tot = 0.0
                for s_i in range(n_seg):
                    m_s = (seg_obs == s_i)
                    if not np.any(m_s):
                        continue
                    D_s, y_s = D_r[idx[m_s]], y_clean[m_s]
                    best_s = np.inf
                    for u_c in range(2):
                        f = leak[idx[m_s], u_c][:, None]
                        for a_c in range(n_align):
                            diff = y_s - ((1.0 - f) * D_s + f * D_s[:, alias[a_c]])
                            s_val = float(np.sum(np.minimum((diff * diff) * inv_d[None, :], 9.0)))
                            if s_val < best_s:
                                best_s = s_val
                    sc_tot += best_s
                if sc_tot < best_sc:
                    best_sc, best_k = sc_tot, k_c
            O_cur[r, b_i] = best_k

    update_seg_faults(list(range(R)), Z_cur @ L_cov.T, O_cur)
    for it in range(3):
        res = minimize(make_obj(list(range(R)), O_cur, u_list, a_list, y_em_list), Z_cur.ravel(),
                       method="L-BFGS-B", jac=True, options={"maxiter": 35 if it < 2 else 60, "ftol": 1e-10})
        Z_cur = res.x.reshape(N, 128)
        update_seg_faults(list(range(R)), Z_cur @ L_cov.T, O_cur)

    X_cur = Z_cur @ L_cov.T
    return np.ascontiguousarray(O_cur, dtype=np.int64), np.ascontiguousarray(X_cur, dtype=np.float64)
'''

def install(workspace: Path):
    (workspace / "strong_helper.py").write_text(HELPER_CODE, encoding="utf-8")
    bme_path = workspace / "brain_moe_encoder.py"
    src = bme_path.read_text(encoding="utf-8")
    src = src.replace(
        '    def calibrate(self, localizer):\n        raise NotImplementedError("calibrate")',
        '    def calibrate(self, localizer):\n        from strong_helper import calibrate_strong\n        return calibrate_strong(localizer)',
    )
    src = src.replace(
        '    def recover(self, scan, maps):\n        raise NotImplementedError("recover")',
        '    def recover(self, scan, maps):\n        from strong_helper import recover_strong_no_carryover\n        return recover_strong_no_carryover(scan, maps)',
    )
    bme_path.write_text(src, encoding="utf-8")

    r_path = workspace / "routers.py"
    rsrc = r_path.read_text(encoding="utf-8")
    rsrc = rsrc.replace(
        '    def subject_maps(self, scan, tuning):\n        raise NotImplementedError("subject_maps")',
        '    def subject_maps(self, scan, tuning):\n        from strong_helper import build_maps_exact\n        return build_maps_exact(scan, tuning)',
    )
    r_path.write_text(rsrc, encoding="utf-8")


if __name__ == "__main__":
    install(Path("/workspace"))
