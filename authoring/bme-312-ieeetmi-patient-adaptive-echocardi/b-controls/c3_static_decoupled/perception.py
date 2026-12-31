"""Control 3 (static/decoupled): valid contract implementation using 1D linear column
interpolation blended with static calibration and zero-spread particles.
"""
import numpy as np


class Perception:
    def __init__(self, calibration):
        self.cal = calibration.copy()

    def posterior_sample(self, measurements, mask, previous, seed):
        meas = measurements[..., 2]
        m = mask[..., 2]
        obs_cols = np.where(m[0])[0]
        x_grid = np.arange(96, dtype=np.float64)

        interp = np.empty((96, 96), dtype=np.float64)
        for r in range(96):
            interp[r] = np.interp(x_grid, obs_cols, meas[r, obs_cols])

        est = np.clip(0.5 * interp + 0.5 * self.cal, 0.0, 1.0)
        est[m] = meas[m]

        out = np.zeros((4, 96, 96, 3), dtype=np.float64)
        if previous is None:
            out[:, :, :, 1] = self.cal[None]
        else:
            out[:, :, :, :2] = previous[:, :, :, 1:]
        for p in range(4):
            out[p, :, :, 2] = est
        return out
