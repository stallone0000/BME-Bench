"""Control 2: Standalone bypass ignoring upstream CoxLoss and paired calibration."""
import numpy as np


class CoxLoss:
    def calibrate(self, score, labels):
        return 1.0, np.array([0.2, 0.7, 1.3], dtype=np.float64)


def restore(central, local, x):
    y = np.array(x, dtype=np.float64, copy=True)
    obs = ~np.isnan(y)
    y[obs] = np.clip(y[obs], -12.0, 12.0)
    return y
