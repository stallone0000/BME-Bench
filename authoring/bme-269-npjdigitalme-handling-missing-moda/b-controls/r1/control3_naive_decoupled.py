"""Control 3: Naive decoupled single-version OLS inversion + hard clipping + exact Cox calibration."""
import numpy as np
import torch
from scipy.optimize import minimize_scalar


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
        vals = [npll(c) for c in cands]
        mv = min(vals)
        b = min(c for c, v in zip(cands, vals) if v <= mv + 1e-14)
        av = b * score
        shift = float(np.max(av))
        csum = np.cumsum(np.exp(av - shift)[order])
        inv_d = np.exp(-shift) / csum[idx]
        h = np.array([float(np.sum(inv_d[ev_times <= u])) for u in (12.0, 36.0, 60.0)], dtype=np.float64)
        return float(b), h


def restore_joint(central, local, x):
    """Single-version OLS per stream, ignoring version mixture, shared tech, and bursts."""
    y = np.full_like(x, np.nan, dtype=np.float64)
    for m in range(3):
        c = central[:, m, :]
        l = local[:, m, :]
        xm = x[:, m, :]
        # Fit single affine map l -> c via ridge OLS
        X_des = np.column_stack([np.ones(len(l)), l])
        W = np.linalg.lstsq(X_des, c, rcond=None)[0]
        b0 = W[0]
        B = W[1:]
        col_med = np.nanmedian(xm, axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        obs = ~np.isnan(xm)
        filled = np.where(obs, np.clip(xm, -4.0, 4.0), col_med[None, :])
        pred = b0[None, :] + filled @ B
        y[:, m, :] = np.where(obs, np.clip(pred, -12.0, 12.0), np.nan)
    return y
