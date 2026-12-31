"""Control 4b: Strong competent JOINT 2-version solver ignoring cross-stream shared tech & severity-version coupling.

Uses full joint 48-dim biology, 2-version panel EM with off-diagonal A_{v,m}, joint version
pooling, cavity outlier detection, and exact Cox calibration — BUT models local residual noise
as diagonal (ignoring version-dependent additive technical variation shared across streams) and
uses static panel biology & static version prevalence.
"""
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits


class CoxLoss(torch.nn.Module):
    def __init__(self):
        super(CoxLoss, self).__init__()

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
        sum_diff_in_observed = torch.transpose(diff, 0, 1).mm(survival_event)
        return (-(sum_diff_in_observed) / n_observed).reshape((-1,))

    def forward(self, y_pred, labels, **_):
        return self.neg_par_log_likelihood(y_pred, labels)

    def calibrate(self, score, labels):
        score = np.asarray(score, dtype=np.float64)
        events = labels[:, 0] == 1.0
        times = labels[:, 1]
        ev_times = times[events]
        ev_scores = score[events]
        order = np.argsort(-times, kind="mergesort")
        t_sorted = times[order]
        idx = np.searchsorted(-t_sorted, -ev_times, side="right") - 1

        def npll(a):
            av = a * score
            shift = float(np.max(av))
            csum = np.cumsum(np.exp(av - shift)[order])
            return float(np.mean(np.log(csum[idx]) + shift - a * ev_scores))

        res = minimize_scalar(npll, bounds=(0.25, 2.0), method="bounded", options={"xatol": 1e-12})
        cands = [0.25, float(res.x), 2.0]
        cvals = [npll(c) for c in cands]
        mv = min(cvals)
        b = min(c for c, v in zip(cands, cvals) if v <= mv + 1e-14)
        av = b * score
        shift = float(np.max(av))
        csum = np.cumsum(np.exp(av - shift)[order])
        inv_d = np.exp(-shift) / csum[idx]
        h = np.array([float(np.sum(inv_d[ev_times <= u])) for u in (12.0, 36.0, 60.0)], dtype=np.float64)
        return float(b), h


def _irls_stream(Z, X, row_w, n_irls=4):
    n, d = Z.shape
    Z_aug = np.column_stack([np.ones(n), Z])
    cell_w = np.broadcast_to(row_w[:, None], (n, d)).copy()
    W = np.zeros((d + 1, d))
    reg = np.eye(d + 1) * 1e-4
    reg[0, 0] = 1e-8
    for _ in range(n_irls):
        for j in range(d):
            wj = cell_w[:, j]
            W[:, j] = np.linalg.solve(Z_aug.T @ (Z_aug * wj[:, None]) + reg, Z_aug.T @ (wj * X[:, j]))
        resid = X - Z_aug @ W
        active = row_w > 0.25
        if np.sum(active) < 25:
            active = np.argsort(-row_w)[: max(25, n // 4)]
        scale = np.maximum(1.4826 * np.median(np.abs(resid[active]), axis=0), 0.08)
        u = np.abs(resid) / scale[None, :]
        cell_w = row_w[:, None] / (1.0 + (u / 2.8) ** 4)
    return W[0], W[1:].T, X - Z_aug @ W, cell_w


def restore_joint(central, local, x):
    """Joint 2-version solver assuming diagonal residual noise (ignores shared cross-stream tech)."""
    with threadpool_limits(limits=1, user_api="blas"):
        return _restore_joint_impl(central, local, x)


def _restore_joint_impl(central, local, x):
    if np.array_equal(central, local):
        return np.where(np.isnan(x), np.nan, np.clip(x, -12.0, 12.0))

    n_p = central.shape[0]
    res0 = np.empty((n_p, 48))
    for m in range(3):
        _, _, res0[:, 16 * m : 16 * (m + 1)], _ = _irls_stream(central[:, m], local[:, m], np.ones(n_p), 3)
    med = np.maximum(1.4826 * np.median(np.abs(res0), axis=0), 0.1)
    rc = np.clip(res0, -2.5 * med[None, :], 2.5 * med[None, :])
    rc -= rc.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(rc, full_matrices=False)
    proj = rc @ (vt[0] if vt[0].sum() >= 0 else -vt[0])
    p1 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * (proj - np.median(proj)) / (np.std(proj) + 1e-6), -10.0, 10.0)))
    resp = np.column_stack([1.0 - p1, p1])

    b_48 = [np.zeros(48), np.zeros(48)]
    A_48 = [np.zeros((48, 48)), np.zeros((48, 48))]
    diag_var = [np.full(48, 0.05), np.full(48, 0.05)]
    pi = np.array([0.5, 0.5])

    for _ in range(7):
        res_v = np.empty((2, n_p, 48))
        for v in (0, 1):
            for m in range(3):
                bm, Am, rm, cwm = _irls_stream(central[:, m], local[:, m], resp[:, v], 4)
                b_48[v][16 * m : 16 * (m + 1)] = bm
                A_48[v][16 * m : 16 * (m + 1), 16 * m : 16 * (m + 1)] = Am
                res_v[v, :, 16 * m : 16 * (m + 1)] = rm
            # Diagonal-only residual variance (misses cross-stream shared tech covariance!)
            inw = np.clip(np.abs(res_v[v]) < 2.5 * np.maximum(1.4826 * np.median(np.abs(res_v[v]), axis=0), 0.1)[None, :], 0.0, 1.0)
            w_eff = resp[:, v : v + 1] * inw
            diag_var[v] = np.maximum(np.sum(w_eff * (res_v[v] ** 2), axis=0) / np.maximum(w_eff.sum(axis=0), 5.0), 1e-4)
        pi = np.clip(resp.mean(axis=0), 0.05, 0.95)
        pi /= pi.sum()
        ll = np.empty((n_p, 2))
        for v in (0, 1):
            sd = np.sqrt(diag_var[v])
            rcap = np.clip(res_v[v], -3.0 * sd[None, :], 3.0 * sd[None, :])
            ll[:, v] = np.log(pi[v]) - 0.5 * np.sum(np.log(diag_var[v])[None, :] + (rcap / sd[None, :]) ** 2, axis=1)
        lm = np.max(ll, axis=1, keepdims=True)
        resp = np.exp(ll - lm)
        resp /= resp.sum(axis=1, keepdims=True)

    # Static panel biological prior & static version prevalence
    Zp = central.reshape(n_p, 48)
    mu_z = Zp.mean(axis=0)
    Sigma_z = np.cov(Zp.T) + 1e-4 * np.eye(48)

    x_48 = x.reshape(x.shape[0], 48)
    obs = ~np.isnan(x_48)
    n = x_48.shape[0]
    p_out = 0.05
    tau_sq = 6.5
    log_odds = np.log(p_out / (1.0 - p_out))
    diag_idx = np.arange(48)

    z_vs = []
    ev_vs = []
    for v in (0, 1):
        AS = A_48[v] @ Sigma_z
        S_clean = 0.5 * (AS @ A_48[v].T + (AS @ A_48[v].T).T) + np.diag(diag_var[v])
        mu_x = b_48[v] + A_48[v] @ mu_z
        zh = np.empty((n, 48))
        ev = np.empty(n)
        for s in range(0, n, 256):
            e = min(s + 256, n)
            ob = obs[s:e]
            ob_f = ob.astype(np.float64)
            rb = np.where(ob, x_48[s:e] - mu_x[None, :], 0.0)
            S_base = S_clean[None, :, :] * (ob_f[:, :, None] * ob_f[:, None, :])
            S_base[:, diag_idx, diag_idx] += (~ob).astype(np.float64)
            extra = np.zeros((e - s, 48))
            p_o = np.zeros((e - s, 48))
            for _ in range(5):
                M = S_base.copy()
                M[:, diag_idx, diag_idx] += extra
                P = np.linalg.inv(M)
                pd = np.maximum(P[:, diag_idx, diag_idx], 1e-12)
                al = np.einsum("nij,nj->ni", P, rb)
                vc = np.maximum(1.0 / pd - extra, 1e-5)
                r_loo = al / pd
                vo = vc + tau_sq
                lbf = 0.5 * (np.log(vc / vo) + (r_loo**2) * (1.0 / vc - 1.0 / vo))
                p_o = np.where(ob, 1.0 / (1.0 + np.exp(-np.clip(log_odds + lbf, -30.0, 30.0))), 0.0)
                sh = np.clip(1.0 - p_o * (tau_sq / vo), 1e-4, 1.0)
                et = np.minimum(np.where(ob, vc * (1.0 - sh) / sh, 0.0), 1e4)
                extra = 0.25 * extra + 0.75 * et
            M = S_base.copy()
            M[:, diag_idx, diag_idx] += np.where(p_o > 0.65, np.maximum(extra, 1e4), extra)
            L = np.linalg.cholesky(M)
            yt = np.linalg.solve(L, rb[:, :, None])[:, :, 0]
            al = np.linalg.solve(np.swapaxes(L, 1, 2), yt[:, :, None])[:, :, 0]
            zh[s:e] = mu_z[None, :] + np.where(ob, al, 0.0) @ AS
            M_ev = S_base.copy()
            is_bad = (p_o > 0.5) & ob
            M_ev[:, diag_idx, diag_idx] += np.where(is_bad, tau_sq, 0.0)
            Le = np.linalg.cholesky(M_ev)
            ye = np.linalg.solve(Le, rb[:, :, None])[:, :, 0]
            ld = 2.0 * np.sum(np.log(np.maximum(Le[:, diag_idx, diag_idx], 1e-12)), axis=1)
            nb = is_bad.sum(axis=1)
            ng = ob_f.sum(axis=1) - nb
            ev[s:e] = -0.5 * (ld + np.sum(ye**2, axis=1)) + nb * np.log(p_out) + ng * np.log(1.0 - p_out)
        z_vs.append(zh)
        ev_vs.append(ev)

    lp0 = np.log(pi[0]) + ev_vs[0]
    lp1 = np.log(pi[1]) + ev_vs[1]
    lm = np.maximum(lp0, lp1)
    g1 = np.exp(lp1 - lm) / (np.exp(lp0 - lm) + np.exp(lp1 - lm))
    z_out = ((1.0 - g1)[:, None] * z_vs[0] + g1[:, None] * z_vs[1]).reshape(x.shape)
    return np.where(np.isnan(x), np.nan, np.clip(z_out, -12.0, 12.0))
