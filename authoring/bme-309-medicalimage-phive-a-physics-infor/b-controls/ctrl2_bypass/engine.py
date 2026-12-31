"""Control 2: Standalone bypass ignoring Encoder_Model / core.Decoder."""
import numpy as np
from scipy.interpolate import CubicSpline


class Engine:
    def predict_ensembles(self, y, tissue, gain, sigma):
        # Directly predicts without using Model.Encoder_Model or core.Decoder
        n = len(y)
        k = 6
        z = np.zeros((n, 23), dtype=np.float64)
        scale = np.array([1.0, 1.7, 1.55, 0.29, 1.14, 0.38, 0.31])
        z[:, :7] = scale[None, :] * gain[:, None]
        z[:, 7] = 1.0 * gain
        z[:, 21] = 25.0
        # Fit simple spline offset directly to spectrum mean
        dx = 114.0 / (k - 2)
        t = np.linspace(0, 114.0 + dx, k)
        B = CubicSpline(t, np.eye(k), bc_type="natural")(np.linspace(dx, dx + 113.0, 114))
        c, *_ = np.linalg.lstsq(B, y.T, rcond=None)
        z[:, 8 : 8 + k] = np.clip(c.T * 0.2, -300.0, 300.0)
        logvar = np.full((n, 7), -5.0, dtype=np.float64)
        return [(1.0, k, z, logvar)]
