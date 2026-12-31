"""Wrong Control 4: Strong competent baseline.
Implements:
- Exact CoxLoss (nn.Module + exact Breslow calibrate)
- Full 2-version panel EM with gauge-consistent per-batch gain/offset (g_b, o_b),
  version-specific affine maps (A_v, c_v), AND shared cross-stream technical factors L_v!
- Joint cross-stream observed-subspace MAP with Huber/Cauchy IRLS fault downweighting!
Omits ONLY:
- Off-diagonal focal-vs-fault column disambiguation (treats all large local residuals via Huber IRLS)
- Cohort/batch referral shift EM adaptation for patient prior.
"""
import math
import numpy as np
from scipy.optimize import minimize_scalar
import torch


def _cox_nll(a, score, labels):
    ev = labels[:, 0] > 0.5
    t = labels[:, 1]
    order = np.argsort(-t, kind="mergesort")
    t_s, s_s, e_s = t[order], score[order], ev[order]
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
        res = minimize_scalar(lambda a: _cox_nll(a, score, labels), bounds=(0.25, 2.0), method="bounded", options={"xatol": 1e-11})
        b = float(res.x)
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
        return b, h


def _fit_panel_em(central, local):
    N, S, D = central.shape
    B, nb = 20, 40
    g = np.ones((B, S, D))
    o = np.zeros((B, S, D))
    for j in range(B):
        sl = slice(j * nb, (j + 1) * nb)
        med = np.median(local[sl], axis=0)
        mad = np.median(np.abs(local[sl] - med[None]), axis=0) * 1.4826
        g[j] = np.maximum(mad, 0.25)
        o[j] = med
    g /= np.exp(np.mean(np.log(g), axis=0))[None]
    o -= g * np.mean(o / g, axis=0)[None]
    u = np.empty_like(local)
    for j in range(B):
        u[j * nb:(j + 1) * nb] = (local[j * nb:(j + 1) * nb] - o[j]) / g[j]

    Z_aug = np.concatenate([central, np.ones((N, S, 1))], axis=2)
    res_all = np.zeros((N, 48))
    for m in range(S):
        W, _, _, _ = np.linalg.lstsq(Z_aug[:, m, :], u[:, m, :], rcond=None)
        res_all[:, m * 16:(m + 1) * 16] = u[:, m, :] - Z_aug[:, m, :] @ W
    R_clip = np.clip(res_all, -2.5, 2.5)
    R_clip -= np.median(R_clip, axis=0, keepdims=True)
    feat = np.hstack([R_clip, R_clip * np.clip(central.reshape(N, 48), -3.0, 3.0)])
    _, _, Vt = np.linalg.svd(feat, full_matrices=False)

    proj = feat @ Vt[0]
    gamma = np.clip((proj >= np.median(proj)).astype(float), 0.05, 0.95)
    w_cell = np.ones((N, S, D))
    A = np.zeros((2, S, D, D))
    c_off = np.zeros((2, S, D))
    L_tech = np.zeros((2, S, D, 2))
    var_eps = np.full((2, S, D), 0.05 ** 2)
    t_hat_v = np.zeros((2, N, 2))

    for it in range(18):
        for j in range(B):
            u[j * nb:(j + 1) * nb] = (local[j * nb:(j + 1) * nb] - o[j]) / g[j]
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
        pred_v = np.zeros((2, N, S, D))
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
            prec_cells = wf / ve[None, :]
            P_t = np.eye(2)[None] + np.einsum("nd,dk,dl->nkl", prec_cells, Lv, Lv)
            t_v = np.linalg.solve(P_t, ((prec_cells * rv) @ Lv)[:, :, None])[:, :, 0]
            cov_t = np.linalg.inv(P_t)
            t_hat_v[v] = t_v
            w_tot = gv[:, None] * wf
            Et2 = t_v[:, :, None] * t_v[:, None, :] + cov_t
            H_L = np.einsum("nd,nkl->dkl", w_tot, Et2) + 1e-4 * np.eye(2)[None]
            b_L = np.einsum("nd,nk->dk", w_tot * rv, t_v)
            Lv = np.linalg.solve(H_L, b_L[:, :, None])[:, :, 0]
            res2 = (rv - t_v @ Lv.T) ** 2 + np.einsum("nkl,dk,dl->nd", cov_t, Lv, Lv)
            inlier = gv[:, None] * (wf > 0.25).astype(float)
            ve = np.sum(inlier * np.minimum(res2, 0.5), axis=0) / np.maximum(np.sum(inlier, axis=0), 1.0)
            ve = np.clip(ve, 0.015 ** 2, 0.25 ** 2)
            L_tech[v] = Lv.reshape(S, D, 2)
            var_eps[v] = ve.reshape(S, D)

        u_pred = np.zeros((N, S, D))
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
            gj = np.clip((wp * dx * dy).sum(0) / ((wp * dx * dx).sum(0) + 1e-5), 0.2, 5.0)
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
            u[j * nb:(j + 1) * nb] = (local[j * nb:(j + 1) * nb] - o[j]) / g[j]
        ll = np.zeros((2, N))
        res_abs = np.zeros((2, N, 48))
        for v in (0, 1):
            Lv = L_tech[v].reshape(48, 2)
            ve = var_eps[v].reshape(48)
            rv = (u - pred_v[v]).reshape(N, 48)
            w_tmp = np.ones((N, 48))
            for _ in range(2):
                pc = w_tmp / ve[None, :]
                Pt = np.eye(2)[None] + np.einsum("nd,dk,dl->nkl", pc, Lv, Lv)
                tv = np.linalg.solve(Pt, ((pc * rv) @ Lv)[:, :, None])[:, :, 0]
                zr = (rv - tv @ Lv.T) / np.sqrt(ve)[None, :]
                w_tmp = np.where(np.abs(zr) > 4.0, 1e-4, 4.0 / (3.0 + zr ** 2))
            sig = np.sqrt(ve)[None, :]
            ll[v] = np.sum(-2.0 * np.log1p(zr ** 2 / 3.0) - np.log(sig), axis=1) - 0.5 * np.sum(tv ** 2, axis=1)
            res_abs[v] = np.abs(zr)
        gamma = 1.0 / (1.0 + np.exp(-np.clip(ll[1] - ll[0], -30, 30)))
        zw = np.where((gamma >= 0.5)[:, None], res_abs[1], res_abs[0])
        w_cell = np.where(zw.reshape(N, S, D) > 4.5, 1e-4, (4.0 / (3.0 + zw ** 2)).reshape(N, S, D))
    return g, o, A, c_off, L_tech, var_eps


def restore_joint(central, local, x):
    """Strong competent baseline: exact 2-version + L_tech panel EM + Huber/IRLS joint MAP (NO focal-vs-fault disambiguation)."""
    g, o, A, c_off, L_tech, var_eps = _fit_panel_em(central, local)
    N, S, D = x.shape
    pat_batches = np.repeat(np.arange(20), 128)
    u_all = (x - o[pat_batches]) / g[pat_batches]

    zc_p = central.reshape(800, 48).copy()
    mu_p = np.median(zc_p, axis=0)
    U_c = zc_p - mu_p[None, :]
    for _ in range(3):
        ev, ec = np.linalg.eigh((U_c.T @ U_c) / 800.0)
        P_top = ec[:, -10:]
        proj = U_c @ P_top @ P_top.T
        U_c = np.where(np.abs(U_c - proj) > 0.85, proj, U_c)
    Sigma_p = (U_c.T @ U_c) / 800.0 + 1e-4 * np.eye(48)
    ev_p, ec_p = np.linalg.eigh(Sigma_p)
    U_top = ec_p[:, -10:] * np.sqrt(np.maximum(ev_p[-10:], 1e-6))[None, :]

    A_full = np.zeros((2, 48, 48))
    L_full = np.zeros((2, 48, 2))
    c_full = np.zeros((2, 48))
    var_full = np.zeros((2, 48))
    for vi in (0, 1):
        for m in range(3):
            sl = slice(m * 16, (m + 1) * 16)
            A_full[vi, sl, sl] = A[vi, m]
            L_full[vi, sl, :] = L_tech[vi, m]
            c_full[vi, sl] = c_off[vi, m]
            var_full[vi, sl] = var_eps[vi, m]

    y_out = np.full((N, 48), np.nan)
    for i in range(N):
        u = u_all[i].reshape(48)
        obs_idx = np.nonzero(~np.isnan(u))[0]
        M = len(obs_idx)
        ll_v = np.zeros(2)
        zh_v = np.zeros((2, 48))
        for vi in (0, 1):
            Ao = A_full[vi, obs_idx, :]
            Lo = L_full[vi, obs_idx, :]
            co = c_full[vi, obs_idx]
            vo = var_full[vi, obs_idx]
            r0 = u[obs_idx] - (Ao @ mu_p + co)
            # Standard IRLS fault downweighting in local space (no focal column test!)
            F_mat = np.hstack([Ao @ U_top, Lo])
            w_irls = np.ones(M)
            I_reg = np.eye(F_mat.shape[1]) * 0.04
            for _ in range(4):
                FtW = F_mat.T * w_irls[None, :]
                theta = np.linalg.solve(FtW @ F_mat + I_reg, FtW @ r0)
                res = r0 - F_mat @ theta
                w_irls = 1.0 / np.maximum(1.0, (np.abs(res) / 0.35) ** 2)
            res = r0 - F_mat @ theta
            extra_var = np.where(np.abs(res) > 0.60, 10.0, 0.0)
            S_w = Ao @ Sigma_p @ Ao.T + Lo @ Lo.T + np.diag(vo + extra_var)
            L_c = np.linalg.cholesky(S_w)
            ld = 2.0 * float(np.sum(np.log(np.diag(L_c))))
            yc = np.linalg.solve(L_c, r0)
            ll_v[vi] = -0.5 * (ld + float(yc @ yc)) - 3.4 * float(np.sum(extra_var > 0.0))
            zh_v[vi] = mu_p + Sigma_p @ Ao.T @ np.linalg.solve(S_w, r0)
        pv = 1.0 / (1.0 + math.exp(-float(np.clip(ll_v[1] - ll_v[0], -30.0, 30.0))))
        zh = pv * zh_v[1] + (1.0 - pv) * zh_v[0]
        y_out[i, obs_idx] = np.clip(zh[obs_idx], -12.0, 12.0)
    return y_out.reshape(N, S, D)
