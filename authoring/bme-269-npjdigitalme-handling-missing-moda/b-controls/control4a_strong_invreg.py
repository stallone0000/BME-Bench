"""Control 4A: Strong competent classical baseline (exact Cox/Breslow + Huber/Ridge inverse regression + MAD clip)."""
import math
import numpy as np
import torch
from scipy import optimize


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
    med = np.median(local, axis=0)
    mad = np.median(np.abs(local - med), axis=0) * 1.4826 + 1e-6
    L_clean = np.clip(local, med - 3.5 * mad, med + 3.5 * mad)
    L_aug = np.column_stack([L_clean, np.ones(n_p)])
    W = np.linalg.solve(L_aug.T @ L_aug + 1.0 * np.eye(d + 1), L_aug.T @ central)
    for _ in range(10):
        res = central - L_aug @ W
        rmad = np.median(np.abs(res - np.median(res, axis=0)), axis=0) * 1.4826 + 1e-6
        u = np.abs(res) / (1.345 * rmad[None, :])
        w = np.where(u <= 1.0, 1.0, 1.0 / u)
        for j in range(d):
            Lw = L_aug * w[:, j][:, None]
            W[:, j] = np.linalg.solve(Lw.T @ L_aug + 1.0 * np.eye(d + 1), Lw.T @ central[:, j])
    y = np.full_like(x, np.nan, dtype=np.float64)
    obs = ~np.isnan(x)
    x_med = np.nanmedian(x, axis=0)
    x_mad = np.nanmedian(np.abs(x - x_med), axis=0) * 1.4826 + 1e-6
    x_clip = np.clip(x, x_med - 3.5 * x_mad, x_med + 3.5 * x_mad)
    x_fill = np.where(obs, x_clip, x_med[None, :])
    pred = np.column_stack([x_fill, np.ones(len(x))]) @ W
    y[obs] = np.clip(pred[obs], -12.0, 12.0)
    return y
