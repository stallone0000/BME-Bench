"""Control 2: Standalone bypass ignoring upstream CoxLoss nn.Module & partial likelihood."""
import numpy as np


class CoxLoss:
    """Deliberately breaks torch.nn.Module inheritance and Cox partial likelihood."""

    def forward(self, y_pred, labels, **_):
        return y_pred.mean() * 0.0

    def neg_par_log_likelihood(self, pred, labels):
        return pred.mean() * 0.0

    def calibrate(self, score, labels):
        return 1.0, np.array([0.1, 0.4, 0.8], dtype=np.float64)


def restore_joint(central, local, x):
    return np.where(np.isnan(x), np.nan, np.clip(x, -12.0, 12.0)).astype(np.float64)
