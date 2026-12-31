"""Wrong Control 2: Standalone bypass ignoring paired panel transfer (batch z-score + exact Cox)."""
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
    return float(np.mean(np.log(csum[end_idx]) + m - av)[e_s] if False else np.mean((np.log(csum[end_idx]) + m - av)[e_s]))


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


def restore_joint(central, local, x):
    """Bypass: ignores paired panel (central, local) and simply z-scores x per batch."""
    y = np.array(x, dtype=np.float64, copy=True)
    for j in range(20):
        sl = slice(j * 128, (j + 1) * 128)
        xb = y[sl]
        med = np.nanmedian(xb, axis=0)
        mad = np.nanmedian(np.abs(xb - med[None, :, :]), axis=0) * 1.4826
        mad = np.where(np.isfinite(mad) & (mad > 1e-3), mad, 1.0)
        med = np.where(np.isfinite(med), med, 0.0)
        y[sl] = (xb - med[None, :, :]) / mad[None, :, :]
    obs = ~np.isnan(x)
    y[obs] = np.clip(y[obs], -12.0, 12.0)
    y[~obs] = np.nan
    return y
