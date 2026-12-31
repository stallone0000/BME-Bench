"""Wrong Control 3: Decoupled single-stream restore (omits restore_joint, ignores cross-stream technical factors and focal-vs-fault)."""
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


def restore(central, local, x):
    """Single-stream decoupled restoration: batch gain/offset + single static affine map + ridge inversion."""
    N_p, D = central.shape
    N_x = x.shape[0]
    B, nb = 20, 40
    # Per-batch robust standardization using local panel
    g = np.ones((B, D))
    o = np.zeros((B, D))
    for j in range(B):
        sl = slice(j * nb, (j + 1) * nb)
        med = np.median(local[sl], axis=0)
        mad = np.median(np.abs(local[sl] - med[None, :]), axis=0) * 1.4826
        g[j] = np.maximum(mad, 0.2)
        o[j] = med
    g /= np.exp(np.mean(np.log(g), axis=0))[None, :]
    o -= g * np.mean(o / g, axis=0)[None, :]

    u_p = np.empty_like(local)
    for j in range(B):
        u_p[j * nb:(j + 1) * nb] = (local[j * nb:(j + 1) * nb] - o[j]) / g[j]

    # Single-version robust IRLS affine fit (ignores 2 versions & shared technical factors!)
    Z_aug = np.hstack([central, np.ones((N_p, 1))])
    w = np.ones((N_p, D))
    A = np.eye(D)
    c_off = np.zeros(D)
    for _ in range(5):
        for d in range(D):
            Ztw = Z_aug.T * w[:, d][None, :]
            coef = np.linalg.solve(Ztw @ Z_aug + 1e-3 * np.eye(D + 1), Ztw @ u_p[:, d])
            A[d] = coef[:D]
            c_off[d] = coef[D]
        res = u_p - (central @ A.T + c_off[None, :])
        w = 1.0 / np.maximum(1.0, (np.abs(res) / 0.5) ** 2)

    mu_p = np.median(central, axis=0)
    Sigma_p = np.cov(central, rowvar=False) + 1e-3 * np.eye(D)

    y = np.full_like(x, np.nan)
    for j in range(B):
        for i in range(j * 128, (j + 1) * 128):
            row = x[i]
            obs = ~np.isnan(row)
            if not np.any(obs):
                continue
            obs_idx = np.nonzero(obs)[0]
            u_o = (row[obs_idx] - o[j, obs_idx]) / g[j, obs_idx]
            Ao = A[obs_idx, :]
            r0 = u_o - (Ao @ mu_p + c_off[obs_idx])
            S_o = Ao @ Sigma_p @ Ao.T + 0.08 * np.eye(len(obs_idx))
            z_hat = mu_p + Sigma_p @ Ao.T @ np.linalg.solve(S_o, r0)
            y[i, obs_idx] = np.clip(z_hat[obs_idx], -12.0, 12.0)
    return y
