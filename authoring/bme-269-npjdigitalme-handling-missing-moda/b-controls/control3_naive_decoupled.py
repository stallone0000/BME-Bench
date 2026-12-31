"""Control 3: Naive/decoupled channel standardization + fixed b=1.0 & naive hazard."""
import numpy as np
import torch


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
        # Decoupled naive: fixes b=1.0 and uses simple empirical death fraction ignoring censoring
        b = 1.0
        ev = labels[:, 0] > 0.5
        tm = labels[:, 1]
        n = float(len(labels))
        h = []
        for hor in (12.0, 36.0, 60.0):
            p = min(0.99, max(1e-4, float(np.sum(ev & (tm <= hor))) / n))
            h.append(-np.log(1.0 - p))
        return b, np.clip(np.array(h, dtype=np.float64), 1e-4, 20.0)


def restore(central, local, x):
    # Naive per-channel mean/std matching on panel without outlier rejection or multivariate model
    mu_c = np.mean(central, axis=0)
    sd_c = np.std(central, axis=0) + 1e-6
    mu_l = np.mean(local, axis=0)
    sd_l = np.std(local, axis=0) + 1e-6
    y = np.full_like(x, np.nan, dtype=np.float64)
    obs = ~np.isnan(x)
    scaled = (x - mu_l[None, :]) / sd_l[None, :] * sd_c[None, :] + mu_c[None, :]
    y[obs] = np.clip(scaled[obs], -12.0, 12.0)
    return y
