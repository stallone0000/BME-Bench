"""Independent blind reference solver built strictly from CONTRACT.md."""
import math
import numpy as np
from scipy.optimize import minimize_scalar
import torch


def _cox_nll(a: float, score: np.ndarray, labels: np.ndarray) -> float:
    ev = labels[:, 0] > 0.5
    t = labels[:, 1]
    order = np.argsort(-t, kind="mergesort")
    t_s = t[order]
    s_s = score[order]
    e_s = ev[order]
    av = float(a) * s_s
    m = float(np.max(av))
    csum = np.cumsum(np.exp(av - m))
    n = len(t_s)
    end_idx = np.empty(n, dtype=np.int64)
    cur = n - 1
    for k in range(n - 1, -1, -1):
        if k == n - 1 or t_s[k] != t_s[k + 1]:
            cur = k
        end_idx[k] = cur
    return float(np.mean((np.log(csum[end_idx]) + m - av)[e_s]))


class CoxLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def get_R_matrix(survival_time):
        return survival_time[None, :] >= survival_time[:, None]

    def neg_par_log_likelihood(self, pred, labels):
        survival_time = labels[:, 1]
        survival_event = labels[:, 0].reshape((-1, 1))
        pred = pred.reshape((-1, 1))
        n_observed = torch.sum(survival_event)
        R_matrix = self.get_R_matrix(survival_time).to(pred)
        risk_set_sum = R_matrix.mm(torch.exp(pred))
        diff = pred - torch.log(risk_set_sum)
        return (-(torch.transpose(diff, 0, 1).mm(survival_event)) / n_observed).reshape((-1,))

    def forward(self, y_pred, labels, **_):
        return self.neg_par_log_likelihood(y_pred, labels)

    def calibrate(self, score, labels):
        score = np.asarray(score, dtype=np.float64).reshape(-1)
        labels = np.asarray(labels, dtype=np.float64)
        grid = np.linspace(0.25, 2.0, 71)
        g_vals = [_cox_nll(float(a), score, labels) for a in grid]
        idx_min = int(np.argmin(g_vals))
        lo = float(grid[max(0, idx_min - 1)])
        hi = float(grid[min(len(grid) - 1, idx_min + 1)])
        res = minimize_scalar(
            lambda a: _cox_nll(a, score, labels),
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-12},
        )
        cands = [0.25, float(grid[idx_min]), float(res.x), 2.0]
        vals = [_cox_nll(c, score, labels) for c in cands]
        mv = min(vals)
        b = min(c for c, v in zip(cands, vals) if v <= mv + 1e-13)

        ev = labels[:, 0] > 0.5
        t = labels[:, 1]
        order = np.argsort(-t, kind="mergesort")
        t_s, s_s, e_s = t[order], score[order], ev[order]
        av = b * s_s
        m = float(np.max(av))
        csum = np.cumsum(np.exp(av - m))
        n = len(t_s)
        end_idx = np.empty(n, dtype=np.int64)
        cur = n - 1
        for k in range(n - 1, -1, -1):
            if k == n - 1 or t_s[k] != t_s[k + 1]:
                cur = k
            end_idx[k] = cur
        D = csum[end_idx] * math.exp(m)
        inv_D = np.where(e_s, 1.0 / D, 0.0)
        h = np.array([float(np.sum(inv_D[t_s <= u])) for u in (12.0, 36.0, 60.0)], dtype=np.float64)
        return float(b), h


def _fit_panel_em_single_start(central, local, gamma_init, g_init, o_init, n_iter=20):
    N, S, D = central.shape
    B, nb = 20, 40
    g = g_init.copy()
    o = o_init.copy()
    gamma = gamma_init.copy()
    w_cell = np.ones((N, S, D), dtype=np.float64)
    A = np.zeros((2, S, D, D), dtype=np.float64)
    c_off = np.zeros((2, S, D), dtype=np.float64)
    L_tech = np.zeros((2, S, D, 2), dtype=np.float64)
    var_eps = np.full((2, S, D), 0.05 ** 2, dtype=np.float64)
    t_hat_v = np.zeros((2, N, 2), dtype=np.float64)
    Z_aug = np.concatenate([central, np.ones((N, S, 1), dtype=np.float64)], axis=2)
    u = np.empty_like(local)
    total_ll = -1e18

    for it in range(n_iter):
        for j in range(B):
            sl = slice(j * nb, (j + 1) * nb)
            u[sl] = (local[sl] - o[j]) / g[j]

        for v in (0, 1):
            gv = gamma if v == 1 else (1.0 - gamma)
            tv_c = np.einsum("nk,sdk->nsd", t_hat_v[v], L_tech[v]) if it > 0 else 0.0
            u_clean = u - tv_c
            for m in range(S):
                Zm = Z_aug[:, m, :]
                um = u_clean[:, m, :]
                for d in range(D):
                    wt = gv * w_cell[:, m, d]
                    Ztw = Zm.T * wt[None, :]
                    coef = np.linalg.solve(Ztw @ Zm + 1e-5 * np.eye(D + 1), Ztw @ um[:, d])
                    A[v, m, d] = coef[:D]
                    c_off[v, m, d] = coef[D]

        pred_v = np.zeros((2, N, S, D), dtype=np.float64)
        for v in (0, 1):
            for m in range(S):
                pred_v[v, :, m, :] = central[:, m, :] @ A[v, m].T + c_off[v, m][None, :]

        for v in (0, 1):
            gv = gamma if v == 1 else (1.0 - gamma)
            rv = (u - pred_v[v]).reshape(N, 48)
            wf = w_cell.reshape(N, 48)
            if it == 0:
                rv_c = np.clip(rv, -1.5, 1.5)
                C_v = (rv_c.T * gv[None, :]) @ rv_c / max(float(gv.sum()), 1.0)
                evals, evecs = np.linalg.eigh(C_v)
                s2 = max(float(np.median(evals[:-2])), 1e-4)
                Lv = evecs[:, -2:] * np.sqrt(np.maximum(evals[-2:] - s2, 1e-4))[None, :]
            else:
                Lv = L_tech[v].reshape(48, 2)
            ve = var_eps[v].reshape(48)
            for _sub in range(2):
                prec_cells = wf / ve[None, :]
                P_t = np.eye(2)[None] + np.einsum("nd,dk,dl->nkl", prec_cells, Lv, Lv)
                t_v = np.linalg.solve(P_t, ((prec_cells * rv) @ Lv)[:, :, None])[:, :, 0]
                cov_t = np.linalg.inv(P_t)
                w_tot = gv[:, None] * wf
                Et2 = t_v[:, :, None] * t_v[:, None, :] + cov_t
                H_L = np.einsum("nd,nkl->dkl", w_tot, Et2) + 1e-4 * np.eye(2)[None]
                b_L = np.einsum("nd,nk->dk", w_tot * rv, t_v)
                Lv = np.linalg.solve(H_L, b_L[:, :, None])[:, :, 0]
                res2 = (rv - t_v @ Lv.T) ** 2 + np.einsum("nkl,dk,dl->nd", cov_t, Lv, Lv)
                inlier = gv[:, None] * (wf > 0.30).astype(float)
                ve = np.sum(inlier * np.minimum(res2, 0.25), axis=0) / np.maximum(np.sum(inlier, axis=0), 1.0)
                ve = np.clip(ve, 0.012 ** 2, 0.25 ** 2)
            t_hat_v[v] = t_v
            L_tech[v] = Lv.reshape(S, D, 2)
            var_eps[v] = ve.reshape(S, D)

        u_pred = np.zeros((N, S, D), dtype=np.float64)
        for v in (0, 1):
            gv = (gamma if v == 1 else (1.0 - gamma))[:, None, None]
            u_pred += gv * (pred_v[v] + np.einsum("nk,sdk->nsd", t_hat_v[v], L_tech[v]))

        for j in range(B):
            sl = slice(j * nb, (j + 1) * nb)
            xp, yp, wp = u_pred[sl], local[sl], w_cell[sl]
            sw = wp.sum(0) + 1e-8
            mx = (wp * xp).sum(0) / sw
            my = (wp * yp).sum(0) / sw
            dx, dy = xp - mx[None], yp - my[None]
            gj = np.clip((wp * dx * dy).sum(0) / ((wp * dx * dx).sum(0) + 1e-5), 0.15, 6.0)
            g[j] = gj
            o[j] = my - gj * mx

        gm = np.exp(np.mean(np.log(g), axis=0))
        g /= gm[None]
        beta = np.mean(o / g, axis=0)
        o -= g * beta[None]
        A *= gm[None, :, :, None]
        L_tech *= gm[None, :, :, None]
        var_eps *= (gm ** 2)[None, :, :]
        c_off = c_off * gm[None, :, :] + beta[None, :, :]

        for v in (0, 1):
            for m in range(S):
                pred_v[v, :, m, :] = central[:, m, :] @ A[v, m].T + c_off[v, m][None, :]
        for j in range(B):
            sl = slice(j * nb, (j + 1) * nb)
            u[sl] = (local[sl] - o[j]) / g[j]

        ll = np.zeros((2, N), dtype=np.float64)
        res_abs = np.zeros((2, N, 48), dtype=np.float64)
        for v in (0, 1):
            Lv = L_tech[v].reshape(48, 2)
            ve = var_eps[v].reshape(48)
            rv = (u - pred_v[v]).reshape(N, 48)
            w_tmp = np.ones((N, 48), dtype=np.float64)
            for _ in range(3):
                pc = w_tmp / ve[None, :]
                Pt = np.eye(2)[None] + np.einsum("nd,dk,dl->nkl", pc, Lv, Lv)
                tv = np.linalg.solve(Pt, ((pc * rv) @ Lv)[:, :, None])[:, :, 0]
                zr = (rv - tv @ Lv.T) / np.sqrt(ve)[None, :]
                w_tmp = np.where(np.abs(zr) > 4.0, 1e-4, 4.0 / (3.0 + zr ** 2))
            sig = np.sqrt(ve)[None, :]
            ll[v] = np.sum(-2.0 * np.log1p(zr ** 2 / 3.0) - np.log(sig), axis=1) - 0.5 * np.sum(tv ** 2, axis=1)
            res_abs[v] = np.abs(zr)

        pi_b = np.array([np.clip(np.mean(gamma[j * nb:(j + 1) * nb]), 0.08, 0.92) for j in range(B)])
        prior_logit = np.repeat(np.log(pi_b / (1.0 - pi_b)), nb) if it >= 3 else 0.0
        logit = np.clip(ll[1] - ll[0] + prior_logit, -30.0, 30.0)
        gamma = 1.0 / (1.0 + np.exp(-logit))
        m_ll = np.maximum(ll[0], ll[1])
        total_ll = float(np.sum(m_ll + np.log(np.exp(ll[0] - m_ll) + np.exp(ll[1] - m_ll))))
        zw = np.where((gamma >= 0.5)[:, None], res_abs[1], res_abs[0])
        w_cell = np.where(zw.reshape(N, S, D) > 4.5, 1e-4, (4.0 / (3.0 + zw ** 2)).reshape(N, S, D))

    return total_ll, g, o, A, c_off, L_tech, var_eps


def _fit_panel_em(central, local):
    N, S, D = central.shape
    B, nb = 20, 40
    g0 = np.ones((B, S, D), dtype=np.float64)
    o0 = np.zeros((B, S, D), dtype=np.float64)
    for j in range(B):
        sl = slice(j * nb, (j + 1) * nb)
        med = np.median(local[sl], axis=0)
        mad = np.median(np.abs(local[sl] - med[None]), axis=0) * 1.4826
        g0[j] = np.maximum(mad, 0.25)
        o0[j] = med
    g0 /= np.exp(np.mean(np.log(g0), axis=0))[None]
    o0 -= g0 * np.mean(o0 / g0, axis=0)[None]
    u0 = np.empty_like(local)
    for j in range(B):
        sl = slice(j * nb, (j + 1) * nb)
        u0[sl] = (local[sl] - o0[j]) / g0[j]

    Z_aug = np.concatenate([central, np.ones((N, S, 1), dtype=np.float64)], axis=2)
    res_all = np.zeros((N, 48), dtype=np.float64)
    for m in range(S):
        W, _, _, _ = np.linalg.lstsq(Z_aug[:, m, :], u0[:, m, :], rcond=None)
        res_all[:, m * 16:(m + 1) * 16] = u0[:, m, :] - Z_aug[:, m, :] @ W
    R_clip = np.clip(res_all, -2.5, 2.5)
    R_clip -= np.median(R_clip, axis=0, keepdims=True)
    Z_flat = np.clip(central.reshape(N, 48), -3.0, 3.0)
    feat1 = np.hstack([R_clip, R_clip * Z_flat])
    _, _, Vt1 = np.linalg.svd(feat1, full_matrices=False)
    feat2 = R_clip * Z_flat
    _, _, Vt2 = np.linalg.svd(feat2, full_matrices=False)

    inits = [
        np.clip((feat1 @ Vt1[0] >= np.median(feat1 @ Vt1[0])).astype(float), 0.05, 0.95),
        np.clip((feat2 @ Vt2[0] >= np.median(feat2 @ Vt2[0])).astype(float), 0.05, 0.95),
    ]
    best = None
    for gi in inits:
        cand = _fit_panel_em_single_start(central, local, gi, g0, o0, n_iter=20)
        if best is None or cand[0] > best[0]:
            best = cand
    _, g, o, A, c_off, L_tech, var_eps = best
    return g, o, A, c_off, L_tech, var_eps


def _estimate_panel_bio_and_focal_rate(central):
    N, S, D = central.shape
    Z = central.reshape(N, 48).copy()
    mu = np.median(Z, axis=0)
    U = Z - mu[None, :]
    for _ in range(5):
        C = (U.T @ U) / N
        evals, evecs = np.linalg.eigh(C)
        med_ev = float(np.median(evals))
        k = int(np.clip(np.sum(evals > max(0.08, 3.2 * med_ev)), 6, 15))
        P = evecs[:, -k:]
        proj = U @ P @ P.T
        res = U - proj
        sd = np.maximum(np.median(np.abs(res), axis=0) * 1.4826, 0.06)
        out = np.abs(res) > 5.0 * sd[None, :]
        U = np.where(out, proj, Z - mu[None, :])
        mu = np.mean(Z - np.where(out, res, 0.0), axis=0)

    C = (U.T @ U) / N
    evals, evecs = np.linalg.eigh(C)
    med_ev = float(np.median(evals))
    k = int(np.clip(np.sum(evals > max(0.08, 3.2 * med_ev)), 6, 15))
    P = evecs[:, -k:]
    res_raw = (Z - mu[None, :]) - (Z - mu[None, :]) @ P @ P.T
    sd = np.maximum(np.median(np.abs(res_raw), axis=0) * 1.4826, 0.06)
    z_res = np.abs(res_raw) / sd[None, :]
    max_per_stream = np.max(z_res.reshape(N, S, D), axis=2)
    p_focal_est = float(np.clip(np.mean(max_per_stream > 6.0), 0.025, 0.35))
    Sigma = (U.T @ U) / N + 1e-4 * np.eye(48)
    return mu, Sigma, p_focal_est


def _eval_hypothesis(S_base, Ao, r0, faults, focals, pen_fault, pen_focal, pen_burst_extra, obs_streams, tau2=6.76):
    """Exact Gaussian marginal log-likelihood for a given (faults, focals) set."""
    M = len(r0)
    S = S_base.copy()
    if faults:
        S[faults, faults] += tau2
    for j in focals:
        a = Ao[:, j]
        S += tau2 * np.outer(a, a)
    Lc = np.linalg.cholesky(S)
    ld = 2.0 * float(np.sum(np.log(np.diag(Lc))))
    yc = np.linalg.solve(Lc, r0)
    # Count faults per stream so burst faults (>1 in a stream) have lower marginal prior penalty
    f_pen = 0.0
    if faults:
        counts = [0, 0, 0]
        for k in faults:
            counts[obs_streams[k]] += 1
        for c in counts:
            if c > 0:
                f_pen += pen_fault + (c - 1) * pen_burst_extra
    return -0.5 * (ld + float(yc @ yc)) - f_pen - len(focals) * pen_focal


def _decode_patient_version(r0, Ao, Lo, vo, obs_idx, Sigma_c, U_bio, pen_fault, pen_focal, pen_burst_extra):
    """Burst-proof IRLS pre-screen + exact fault-vs-focal subset selection + unbiased GLS reconstruction."""
    M = len(r0)
    obs_streams = obs_idx // 16
    S_base = Ao @ Sigma_c @ Ao.T + Lo @ Lo.T + np.diag(vo)

    # 1. Fast burst-proof IRLS pre-screen against [A_o U_bio, L_o]
    F_mat = np.hstack([Ao @ U_bio, Lo])
    w_irls = np.ones(M, dtype=np.float64)
    I_reg = np.eye(F_mat.shape[1], dtype=np.float64) * 0.03
    for _ in range(4):
        FtW = F_mat.T * w_irls[None, :]
        th = np.linalg.solve(FtW @ F_mat + I_reg, FtW @ r0)
        res = r0 - F_mat @ th
        w_irls = 1.0 / np.maximum(1.0, (np.abs(res) / 0.35) ** 2)
    res_irls = r0 - F_mat @ th

    # Fast path: clean patient (check exact Mahalanobis residual too)
    max_res = float(np.max(np.abs(res_irls)))
    if max_res < 0.52:
        Lc = np.linalg.cholesky(S_base)
        ld = 2.0 * float(np.sum(np.log(np.diag(Lc))))
        yc = np.linalg.solve(Lc, r0)
        alpha = np.linalg.solve(Lc.T, yc)
        # Double-check standardized leave-one-out residual before accepting clean path
        inv_L = np.linalg.solve(Lc, np.eye(M))
        diag_P = np.sum(inv_L ** 2, axis=0)
        loo_z = np.abs(alpha) / np.sqrt(np.maximum(diag_P, 1e-12))
        if float(np.max(loo_z)) < 3.8:
            ll = -0.5 * (ld + float(yc @ yc))
            dz = Sigma_c @ (Ao.T @ alpha)
            return ll, dz

    # 2. Initialize tentative fault set from IRLS (robust to 5-coord same-sign bursts!)
    faults = sorted(int(k) for k in np.nonzero(np.abs(res_irls) > 0.65)[0])
    if len(faults) > 16:
        faults = sorted(int(k) for k in np.argsort(-np.abs(res_irls))[:16])
    focals = []

    best_score = _eval_hypothesis(S_base, Ao, r0, faults, focals, pen_fault, pen_focal, pen_burst_extra, obs_streams)

    # 3. For each active stream, test focal hypothesis (replacing 0, 1, or subset of tentative faults in that stream)
    for m in range(3):
        m_obs_pos = [k for k in range(M) if obs_streams[k] == m]
        if not m_obs_pos:
            continue
        m_faults = [k for k in faults if obs_streams[k] == m]
        # Also trigger focal search if max |res_irls| in stream m > 0.50 (could be focal on masked coord!)
        m_max_r = max(abs(float(res_irls[k])) for k in m_obs_pos)
        if not m_faults and m_max_r < 0.50:
            continue

        # Base without stream-m faults to score focal columns quickly via rank-1 formula
        other_faults = [k for k in faults if obs_streams[k] != m]
        # Test each focal coordinate j in stream m against current faults
        # Candidate fault subsets for stream m when focal j is active:
        #   - remove all m_faults (pure focal, no fault in stream m)
        #   - remove only the fault at coordinate j (if j is in m_faults; focal + other faults in stream m!)
        best_m_score = best_score
        best_m_faults = faults
        best_m_focals = focals

        # Precompute precision matrix for (other_faults, focals) to shortlist top 3 focal columns in stream m
        S_sub = S_base.copy()
        if other_faults:
            S_sub[other_faults, other_faults] += 6.76
        for jf in focals:
            a = Ao[:, jf]
            S_sub += 6.76 * np.outer(a, a)
        P_sub = np.linalg.inv(S_sub)
        Pr_sub = P_sub @ r0
        Am = Ao[:, m * 16:(m + 1) * 16]
        PAm = P_sub @ Am
        aPa = np.einsum("ij,ij->j", Am, PAm)
        aPr = Am.T @ Pr_sub
        q_scores = (aPr ** 2) / (aPa + 1.0 / 6.76) - np.log(1.0 + 6.76 * np.maximum(aPa, 0.0))
        top_js = [m * 16 + int(j_loc) for j_loc in np.argsort(-q_scores)[:3]]
        # Also include global coords of any m_faults (up to 3 strongest)
        for kf in sorted(m_faults, key=lambda k: -abs(float(res_irls[k])))[:3]:
            gcol = int(obs_idx[kf])
            if gcol not in top_js:
                top_js.append(gcol)

        for j in top_js:
            # Option 1: focal j replaces ALL m_faults (pure focal, including neighbor bleed)
            if len(m_faults) <= 3:
                sc1 = _eval_hypothesis(S_base, Ao, r0, other_faults, focals + [j], pen_fault, pen_focal, pen_burst_extra, obs_streams)
                if sc1 > best_m_score:
                    best_m_score = sc1
                    best_m_faults = other_faults
                    best_m_focals = focals + [j]
            # Option 2: focal j replaces ONLY fault at coord j (focal alongside other faults in stream m)
            if m_faults:
                f_wo_j = [k for k in faults if int(obs_idx[k]) != j]
                if len(f_wo_j) != len(other_faults):
                    sc2 = _eval_hypothesis(S_base, Ao, r0, f_wo_j, focals + [j], pen_fault, pen_focal, pen_burst_extra, obs_streams)
                    if sc2 > best_m_score:
                        best_m_score = sc2
                        best_m_faults = f_wo_j
                        best_m_focals = focals + [j]

        best_score = best_m_score
        faults = best_m_faults
        focals = best_m_focals

    # 4. Exact greedy forward + backward polish on faults (and optional focal swap)
    for _ in range(6):
        S_cur = S_base.copy()
        if faults:
            S_cur[faults, faults] += 6.76
        for jf in focals:
            a = Ao[:, jf]
            S_cur += 6.76 * np.outer(a, a)
        P_cur = np.linalg.inv(S_cur)
        Pr_cur = P_cur @ r0
        diag_P = np.diag(P_cur)

        # Forward check: is there an unflagged fault?
        gain_add = 0.5 * ((Pr_cur ** 2) / (diag_P + 1.0 / 6.76) - np.log(1.0 + 6.76 * diag_P))
        stream_f_cnt = [sum(1 for k in faults if obs_streams[k] == m) for m in range(3)]
        for k in range(M):
            pen_k = pen_burst_extra if stream_f_cnt[obs_streams[k]] >= 1 else pen_fault
            gain_add[k] -= pen_k
        for k in faults:
            gain_add[k] = -1e9
        best_add_k = int(np.argmax(gain_add))
        improved = False
        if float(gain_add[best_add_k]) > 0.0 and len(faults) < 16:
            cand_f = sorted(faults + [best_add_k])
            sc = _eval_hypothesis(S_base, Ao, r0, cand_f, focals, pen_fault, pen_focal, pen_burst_extra, obs_streams)
            if sc > best_score + 1e-6:
                best_score = sc
                faults = cand_f
                improved = True

        # Backward check: should any tentative fault be dropped?
        if not improved and faults:
            best_drop = None
            best_drop_sc = best_score
            for k in faults:
                cand_f = [kf for kf in faults if kf != k]
                sc = _eval_hypothesis(S_base, Ao, r0, cand_f, focals, pen_fault, pen_focal, pen_burst_extra, obs_streams)
                if sc > best_drop_sc + 1e-6:
                    best_drop_sc = sc
                    best_drop = cand_f
            if best_drop is not None:
                best_score = best_drop_sc
                faults = best_drop
                improved = True

        if not improved:
            break

    # 5. Unbiased GLS/MMSE reconstruction:
    #    - Mask out detected faults completely (tau_f2_recon = 1e8 -> zero fault leakage!)
    #    - Give detected focals flat variance (tau_z2_recon = 1e4 -> zero focal shrinkage!)
    tau_f_recon = 1e8
    tau_z_recon = 1e4
    S_rec = S_base.copy()
    if faults:
        S_rec[faults, faults] += tau_f_recon
    for jf in focals:
        a = Ao[:, jf]
        S_rec += tau_z_recon * np.outer(a, a)
    Lc_rec = np.linalg.cholesky(S_rec)
    alpha_rec = np.linalg.solve(Lc_rec.T, np.linalg.solve(Lc_rec, r0))
    At_alpha = Ao.T @ alpha_rec
    dz = Sigma_c @ At_alpha
    for jf in focals:
        dz[jf] += tau_z_recon * At_alpha[jf]

    return best_score, dz


def restore_joint(central, local, x):
    """Joint multi-stream restoration strictly from CONTRACT.md."""
    g, o, A, c_off, L_tech, var_eps = _fit_panel_em(central, local)
    mu_p, Sigma_p, p_focal_est = _estimate_panel_bio_and_focal_rate(central)

    N, S, D = x.shape
    pat_batches = np.repeat(np.arange(20), 128)
    u_all = (x - o[pat_batches]) / g[pat_batches]

    A_full = np.zeros((2, 48, 48), dtype=np.float64)
    L_full = np.zeros((2, 48, 2), dtype=np.float64)
    c_full = np.zeros((2, 48), dtype=np.float64)
    var_full = np.zeros((2, 48), dtype=np.float64)
    for vi in (0, 1):
        for m in range(3):
            sl = slice(m * 16, (m + 1) * 16)
            A_full[vi, sl, sl] = A[vi, m]
            L_full[vi, sl, :] = L_tech[vi, m]
            c_full[vi, sl] = c_off[vi, m]
            var_full[vi, sl] = var_eps[vi, m]

    # Data-driven penalties: fault prior vs focal prior (from panel focal rate) vs burst continuation prior
    pen_fault = math.log((1.0 - 0.032) / 0.032)         # ~3.41
    pen_burst_extra = math.log((1.0 - 0.22) / 0.22)     # ~1.27 for additional faults in same stream
    p_cell_focal = max(0.0025, min(0.025, p_focal_est / 16.0))
    pen_focal = math.log((1.0 - p_cell_focal) / p_cell_focal)

    # Pass 1: Fast robust initial decode for batch means, cohort covariances, and batch version priors
    obs_masks = ~np.isnan(u_all.reshape(N, 48))
    z_pass1 = np.zeros((N, 48), dtype=np.float64)
    p_ver1 = np.full(N, 0.5, dtype=np.float64)
    ev_p, ec_p = np.linalg.eigh(Sigma_p)
    U_top = ec_p[:, -12:] * np.sqrt(np.maximum(ev_p[-12:], 1e-6))[None, :]

    for i in range(N):
        obs_idx = np.nonzero(obs_masks[i])[0]
        u = u_all[i].reshape(48)[obs_idx]
        ll_v = np.zeros(2)
        zh_v = np.zeros((2, 48))
        for vi in (0, 1):
            Ao = A_full[vi, obs_idx, :]
            Lo = L_full[vi, obs_idx, :]
            co = c_full[vi, obs_idx]
            vo = var_full[vi, obs_idx]
            r0 = u - (Ao @ mu_p + co)
            F_mat = np.hstack([Ao @ U_top, Lo])
            w_irls = np.ones(len(obs_idx))
            I_reg = np.eye(F_mat.shape[1]) * 0.03
            for _ in range(3):
                FtW = F_mat.T * w_irls[None, :]
                th = np.linalg.solve(FtW @ F_mat + I_reg, FtW @ r0)
                res = r0 - F_mat @ th
                w_irls = 1.0 / np.maximum(1.0, (np.abs(res) / 0.35) ** 2)
            res = r0 - F_mat @ th
            extra = np.where(np.abs(res) > 0.65, 6.76, 0.0)
            S_w = Ao @ Sigma_p @ Ao.T + Lo @ Lo.T + np.diag(vo + extra)
            Lc = np.linalg.cholesky(S_w)
            yc = np.linalg.solve(Lc, r0)
            ll_v[vi] = -0.5 * (2.0 * float(np.sum(np.log(np.diag(Lc)))) + float(yc @ yc)) - 3.3 * float(np.sum(extra > 0.0))
            S_rec = Ao @ Sigma_p @ Ao.T + Lo @ Lo.T + np.diag(vo + np.where(np.abs(res) > 0.65, 1e8, 0.0))
            zh_v[vi] = mu_p + Sigma_p @ Ao.T @ np.linalg.solve(S_rec, r0)
        pv = 1.0 / (1.0 + math.exp(-float(np.clip(ll_v[1] - ll_v[0], -30.0, 30.0))))
        p_ver1[i] = pv
        z_pass1[i] = pv * zh_v[1] + (1.0 - pv) * zh_v[0]

    mu_batch = np.zeros((20, 48), dtype=np.float64)
    pi_batch = np.zeros(20, dtype=np.float64)
    for j in range(20):
        sl = slice(j * 128, (j + 1) * 128)
        mu_batch[j] = np.median(z_pass1[sl], axis=0)
        pi_batch[j] = float(np.clip(np.mean(p_ver1[sl]), 0.06, 0.94))

    def _cohort_cov(sl_rows, batch_start, batch_end):
        Zc = z_pass1[sl_rows].copy()
        for j in range(batch_start, batch_end):
            b_sl = slice((j - batch_start) * 128, (j - batch_start + 1) * 128)
            Zc[b_sl] -= mu_batch[j][None, :]
        C_est = (Zc.T @ Zc) / len(Zc)
        C_blend = 0.72 * C_est + 0.28 * Sigma_p
        ev_c, ec_c = np.linalg.eigh(C_blend)
        ev_c = np.maximum(ev_c, 0.6 * float(np.min(ev_p)))
        return (ec_c * ev_c[None, :]) @ ec_c.T

    Sigma_hist = _cohort_cov(slice(0, 1024), 0, 8)
    Sigma_eval = _cohort_cov(slice(1024, 2560), 8, 20)
    ev_h, ec_h = np.linalg.eigh(Sigma_hist)
    U_hist = ec_h[:, -12:] * np.sqrt(np.maximum(ev_h[-12:], 1e-6))[None, :]
    ev_e, ec_e = np.linalg.eigh(Sigma_eval)
    U_eval = ec_e[:, -12:] * np.sqrt(np.maximum(ev_e[-12:], 1e-6))[None, :]

    # Pass 2: Full joint focal-vs-fault selection + unbiased GLS reconstruction
    y_out = np.full((N, 48), np.nan, dtype=np.float64)
    for i in range(N):
        b_id = pat_batches[i]
        mu_b = mu_batch[b_id]
        Sig_c = Sigma_hist if i < 1024 else Sigma_eval
        U_bio = U_hist if i < 1024 else U_eval
        obs_idx = np.nonzero(obs_masks[i])[0]
        u = u_all[i].reshape(48)[obs_idx]
        ll_v = np.zeros(2)
        zh_v = np.zeros((2, 48))
        for vi in (0, 1):
            Ao = A_full[vi, obs_idx, :]
            Lo = L_full[vi, obs_idx, :]
            co = c_full[vi, obs_idx]
            vo = var_full[vi, obs_idx]
            r0 = u - (Ao @ mu_b + co)
            ll_i, dz = _decode_patient_version(
                r0, Ao, Lo, vo, obs_idx, Sig_c, U_bio, pen_fault, pen_focal, pen_burst_extra
            )
            ll_v[vi] = ll_i
            zh_v[vi] = mu_b + dz
        logit_prior = math.log(pi_batch[b_id] / (1.0 - pi_batch[b_id]))
        pv = 1.0 / (1.0 + math.exp(-float(np.clip(ll_v[1] - ll_v[0] + logit_prior, -30.0, 30.0))))
        zh = pv * zh_v[1] + (1.0 - pv) * zh_v[0]
        y_out[i, obs_idx] = np.clip(zh[obs_idx], -12.0, 12.0)

    return np.ascontiguousarray(y_out.reshape(N, S, D), dtype=np.float64)
