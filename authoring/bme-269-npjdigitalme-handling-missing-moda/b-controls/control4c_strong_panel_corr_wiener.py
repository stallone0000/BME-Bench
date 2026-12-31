"""Control 4C: Strong classical additive-offset + full correlated panel Wiener + univariate MAD clip + exact Cox/Breslow."""
import math
import numpy as np
import torch
from scipy import linalg, optimize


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
        scores = np.asarray(score, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        events = labels[:, 0] > 0.5
        times = labels[:, 1]
        ev_idx = np.where(events)[0]
        ev_times = times[ev_idx]
        R = times[None, :] >= ev_times[:, None]
        s_ev = scores[ev_idx]

        def obj(b):
            bs = b * scores
            m = float(np.max(bs))
            rs = R @ np.exp(bs - m)
            return float(np.mean(np.log(rs) + m - b * s_ev))

        grid = np.linspace(0.25, 2.0, 71)
        vals = np.array([obj(g) for g in grid])
        k0 = int(np.argmin(vals))
        res = optimize.minimize_scalar(
            obj, bounds=(float(grid[max(0, k0 - 1)]), float(grid[min(70, k0 + 1)])),
            method="bounded", options={"xatol": 1e-11},
        )
        best_b, best_v = float(res.x), float(res.fun)
        for cand in (0.25, 2.0):
            v = obj(cand)
            if v < best_v - 1e-14 or (abs(v - best_v) <= 1e-14 and cand < best_b):
                best_b, best_v = cand, v
        bs = best_b * scores
        m = float(np.max(bs))
        inv_rs = 1.0 / ((R @ np.exp(bs - m)) * math.exp(m))
        h = np.array([float(np.sum(inv_rs[ev_times <= hor])) for hor in (12.0, 36.0, 60.0)], dtype=np.float64)
        return best_b, np.clip(h, 1e-9, 20.0)


def restore(central, local, x):
    n_p, d = central.shape
    diff = local - central
    offset = np.median(diff, axis=0)
    res_p = diff - offset[None, :]
    mad_p = np.median(np.abs(res_p - np.median(res_p, axis=0)), axis=0) * 1.4826 + 1e-6
    R_clip = np.clip(res_p, -3.5 * mad_p[None, :], 3.5 * mad_p[None, :])
    Sigma_e = (R_clip.T @ R_clip) / n_p + 1e-4 * np.eye(d)
    mu_p = np.mean(central, axis=0)
    Sz_inv = linalg.inv(np.cov(central, rowvar=False) + 1e-4 * np.eye(d))

    y = np.full_like(x, np.nan, dtype=np.float64)
    obs_all = ~np.isnan(x)
    present = np.where(np.any(obs_all, axis=1))[0]
    if len(present) == 0:
        return y
    x_med = np.nanmedian(x, axis=0)
    x_mad = np.nanmedian(np.abs(x - x_med), axis=0) * 1.4826 + 1e-6
    x_clip = np.clip(x, x_med - 3.5 * x_mad, x_med + 3.5 * x_mad)
    O = obs_all[present]
    Xc = np.where(O, x_clip[present] - offset[None, :], 0.0)
    N = len(present)
    idx_diag = np.arange(d)
    Se_eff = np.broadcast_to(Sigma_e, (N, d, d)).copy()
    Se_eff[:, idx_diag, idx_diag] += np.where(O, 0.0, 1e9)
    Se_inv = np.linalg.inv(Se_eff)
    m_f = O.astype(np.float64)
    Se_inv = Se_inv * m_f[:, :, None] * m_f[:, None, :]
    P = Sz_inv + Se_inv
    rhs = (Sz_inv @ mu_p) + (Se_inv @ Xc[..., None])[..., 0]
    Z = np.linalg.solve(P, rhs[..., None])[..., 0]
    y_sub = np.full_like(x[present], np.nan, dtype=np.float64)
    y_sub[O] = np.clip(Z[O], -12.0, 12.0)
    y[present] = y_sub
    return y
