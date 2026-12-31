"""Control 4a: Strong competent PER-STREAM 2-version robust solver (no cross-stream coupling).

Implements full 2-version robust Huber/Tukey IRLS with off-diagonal A_{v,m}, patient biological
prior adaptation, cavity outlier/burst detection, and exact Cox calibration — but operates
independently per stream (omitting cross-stream version pooling, shared technical variation
cancellation across streams, and cross-stream biological factor sharing).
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


def _irls_16(Z, X, row_w, n_irls=5):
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


def _stream_posterior(xm, obs, b_v, A_v, cov_res, mu_z, Sigma_z, p_out, tau_sq=6.5, n_iter=5):
    n, d = xm.shape
    AS = A_v @ Sigma_z
    S_clean = 0.5 * (AS @ A_v.T + cov_res + (AS @ A_v.T + cov_res).T)
    mu_x = b_v + A_v @ mu_z
    log_odds = np.log(p_out / (1.0 - p_out))
    diag_idx = np.arange(d)
    z_hat = np.empty((n, d))
    log_ev = np.empty(n)
    out_p = np.zeros((n, d))

    for s in range(0, n, 256):
        e = min(s + 256, n)
        ob = obs[s:e]
        ob_f = ob.astype(np.float64)
        rb = np.where(ob, xm[s:e] - mu_x[None, :], 0.0)
        S_base = S_clean[None, :, :] * (ob_f[:, :, None] * ob_f[:, None, :])
        S_base[:, diag_idx, diag_idx] += (~ob).astype(np.float64)
        extra = np.zeros((e - s, d))
        p_o = np.zeros((e - s, d))
        for _ in range(n_iter):
            M = S_base.copy()
            M[:, diag_idx, diag_idx] += extra
            P = np.linalg.inv(M)
            pd = np.maximum(P[:, diag_idx, diag_idx], 1e-12)
            alpha = np.einsum("nij,nj->ni", P, rb)
            vc = np.maximum(1.0 / pd - extra, 1e-5)
            r_loo = alpha / pd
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
        z_hat[s:e] = mu_z[None, :] + np.where(ob, al, 0.0) @ AS
        M_ev = S_base.copy()
        is_bad = (p_o > 0.5) & ob
        M_ev[:, diag_idx, diag_idx] += np.where(is_bad, tau_sq, 0.0)
        Le = np.linalg.cholesky(M_ev)
        ye = np.linalg.solve(Le, rb[:, :, None])[:, :, 0]
        ld = 2.0 * np.sum(np.log(np.maximum(Le[:, diag_idx, diag_idx], 1e-12)), axis=1)
        nb = is_bad.sum(axis=1)
        ng = ob_f.sum(axis=1) - nb
        log_ev[s:e] = -0.5 * (ld + np.sum(ye**2, axis=1)) + nb * np.log(p_out) + ng * np.log(1.0 - p_out)
        out_p[s:e] = p_o
    return z_hat, log_ev, out_p


def restore(central, local, x):
    """Per-stream 2-version restoration (omits restore_joint -> single-stream fallback)."""
    with threadpool_limits(limits=1, user_api="blas"):
        return _restore_impl(central, local, x)


def _restore_impl(central, local, x):
    if np.array_equal(central, local):
        return np.where(np.isnan(x), np.nan, np.clip(x, -12.0, 12.0))
    n_p, d = central.shape
    _, _, r0, _ = _irls_16(central, local, np.ones(n_p), n_irls=3)
    med = np.maximum(1.4826 * np.median(np.abs(r0), axis=0), 0.1)
    rc = np.clip(r0, -2.5 * med[None, :], 2.5 * med[None, :])
    rc -= rc.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(rc, full_matrices=False)
    proj = rc @ (vt[0] if vt[0].sum() >= 0 else -vt[0])
    p1 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * (proj - np.median(proj)) / (np.std(proj) + 1e-6), -10.0, 10.0)))
    resp = np.column_stack([1.0 - p1, p1])

    b_v = [np.zeros(d), np.zeros(d)]
    A_v = [np.eye(d), np.eye(d)]
    cov_v = [np.eye(d) * 0.05, np.eye(d) * 0.05]
    pi = np.array([0.5, 0.5])
    for _ in range(7):
        res = np.empty((2, n_p, d))
        for v in (0, 1):
            b_v[v], A_v[v], res[v], cw = _irls_16(central, local, resp[:, v], n_irls=4)
            inw = np.clip(cw / np.maximum(resp[:, v : v + 1], 1e-8), 0.0, 1.0)
            cm = (inw > 0.35).astype(np.float64)
            rw = resp[:, v : v + 1] * cm
            R = res[v] * cm
            cov = ((R * rw).T @ R) / np.maximum(rw.T @ cm, 10.0)
            cov = 0.5 * (cov + cov.T) + 1e-4 * np.eye(d)
            cov_v[v] = cov
        pi = np.clip(resp.mean(axis=0), 0.05, 0.95)
        pi /= pi.sum()
        ll = np.empty((n_p, 2))
        for v in (0, 1):
            ev, evec = np.linalg.eigh(cov_v[v])
            ic = (evec / np.maximum(ev, 1e-5)[None, :]) @ evec.T
            ld = float(np.sum(np.log(np.maximum(ev, 1e-5))))
            ms = np.sqrt(np.maximum(np.diag(cov_v[v]), 1e-4))
            rcap = np.clip(res[v], -3.2 * ms[None, :], 3.2 * ms[None, :])
            ll[:, v] = np.log(pi[v]) - 0.5 * (ld + np.einsum("ni,ij,nj->n", rcap, ic, rcap)) - 4.5 * (np.abs(res[v]) > 3.2 * ms[None, :]).sum(axis=1)
        lm = np.max(ll, axis=1, keepdims=True)
        resp = np.exp(ll - lm)
        resp /= resp.sum(axis=1, keepdims=True)

    mu_p = central.mean(axis=0)
    Sig_p = np.cov(central.T) + 1e-4 * np.eye(d)
    obs = ~np.isnan(x)
    has_any = obs.any(axis=1)
    y = np.full_like(x, np.nan)
    if not np.any(has_any):
        return y
    xu = x[has_any]
    ou = obs[has_any]
    mu_z = mu_p.copy()
    Sig_z = Sig_p.copy()
    pi_pat = np.array([0.5, 0.5])
    p_out = 0.05
    for it in range(3):
        z0, e0, o0 = _stream_posterior(xu, ou, b_v[0], A_v[0], cov_v[0], mu_z, Sig_z, p_out)
        z1, e1, o1 = _stream_posterior(xu, ou, b_v[1], A_v[1], cov_v[1], mu_z, Sig_z, p_out)
        lp0 = np.log(pi_pat[0]) + e0
        lp1 = np.log(pi_pat[1]) + e1
        lm = np.maximum(lp0, lp1)
        g1 = np.exp(lp1 - lm) / (np.exp(lp0 - lm) + np.exp(lp1 - lm))
        zh = (1.0 - g1)[:, None] * z0 + g1[:, None] * z1
        if it < 2:
            mu_z = (zh.sum(axis=0) + 20.0 * mu_p) / (len(zh) + 20.0)
            dev = zh - mu_z[None, :]
            Sig_z = (dev.T @ dev + 40.0 * Sig_p) / (len(zh) + 40.0) + 1e-4 * np.eye(d)
            pi_pat = np.clip([1.0 - g1.mean(), g1.mean()], 0.05, 0.95)
            pi_pat /= pi_pat.sum()
    y[has_any] = np.where(ou, np.clip(zh, -12.0, 12.0), np.nan)
    return y
