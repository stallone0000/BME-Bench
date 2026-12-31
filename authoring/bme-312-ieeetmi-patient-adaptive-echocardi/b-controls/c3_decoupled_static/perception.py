import numpy as np


class Perception:
    """Decoupled/naive baseline: trusts raw fast readings without calibration/clutter
    rejection, linear angular interpolation across 12 lines, static spread."""

    def __init__(self, calibration):
        self.calibration = calibration.astype(np.float64).copy()
        self.reference_lines = None

    def posterior_sample(self, measurements, mask, previous, seed):
        h, w = self.calibration.shape
        out = np.zeros((4, h, w, 3), dtype=np.float64)
        if previous is None:
            out[:, :, :, 1] = self.calibration
            prev_mean = self.calibration.copy()
        else:
            out[:, :, :, 0] = previous[:, :, :, 1]
            out[:, :, :, 1] = previous[:, :, :, 2]
            prev_mean = np.mean(previous[:, :, :, 2], axis=0)

        curr_mask = mask[0, :, 2]
        obs_cols = np.where(curr_mask)[0]
        obs_vals = measurements[:, obs_cols, 2]
        cols = np.arange(w, dtype=np.float64)
        interp = np.empty((h, w), dtype=np.float64)
        for r in range(h):
            interp[r] = np.interp(cols, obs_cols.astype(np.float64), obs_vals[r])

        mean_img = 0.5 * prev_mean + 0.5 * interp
        offsets = (-0.025, -0.008, 0.008, 0.025)
        for p, off in enumerate(offsets):
            cand = np.clip(mean_img + off, 0.0, 1.0)
            cand[:, self.reference_lines] = measurements[:, self.reference_lines, 2]
            out[p, :, :, 2] = cand
        return out
