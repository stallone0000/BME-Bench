"""Control 4 (strong-competent-baseline):
Genuinely competent, bug-free classical implementation:
- Coarse-to-fine global 2D translation + affine gain/bias registration of calibration
- Smoothly blended 1D linear residual interpolation across sparse columns
- Distance- and gradient-scaled 4-particle posterior intervals
- Exact history alignment, exact measurement consistency, read-only input handling.
Omits regional non-rigid 2D deformation tracking.
"""
import numpy as np
from scipy.ndimage import gaussian_filter


def _bilinear_edge(img, rr, cc):
    h, w = img.shape
    r = np.clip(rr, 0.0, h - 1.0)
    c = np.clip(cc, 0.0, w - 1.0)
    r0 = np.floor(r).astype(np.int64)
    c0 = np.floor(c).astype(np.int64)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    dr = r - r0
    dc = c - c0
    return (
        (1.0 - dr) * (1.0 - dc) * img[r0, c0]
        + (1.0 - dr) * dc * img[r0, c1]
        + dr * (1.0 - dc) * img[r1, c0]
        + dr * dc * img[r1, c1]
    )


class Perception:
    def __init__(self, calibration):
        self.cal = calibration.copy()
        self.dr = 0.0
        self.dc = 0.0
        self.rr_full, self.cc_full = np.meshgrid(
            np.arange(96, dtype=np.float64), np.arange(96, dtype=np.float64), indexing="ij"
        )

    def posterior_sample(self, measurements, mask, previous, seed):
        meas = measurements[..., 2]
        m = mask[..., 2]
        obs_cols = np.where(m[0])[0]
        y_obs = meas[:, obs_cols]
        rr_obs = self.rr_full[:, obs_cols]
        cc_obs = self.cc_full[:, obs_cols]

        # Two-stage coarse-to-fine global 2D translation search
        best_dr, best_dc = self.dr, self.dc
        for span, n_pts in ((2.5, 11), (0.6, 9)):
            best_err = 1e30
            c_dr, c_dc = best_dr, best_dc
            for dr in np.linspace(c_dr - span, c_dr + span, n_pts):
                for dc in np.linspace(c_dc - span, c_dc + span, n_pts):
                    pred = _bilinear_edge(self.cal, rr_obs - dr, cc_obs - dc)
                    err = float(np.mean((pred - y_obs) ** 2))
                    if err < best_err:
                        best_err = err
                        best_dr, best_dc = float(dr), float(dc)
        self.dr, self.dc = best_dr, best_dc

        # Global photometric gain/bias fit on observed lines
        pred_obs = _bilinear_edge(self.cal, rr_obs - best_dr, cc_obs - best_dc)
        if np.std(pred_obs) > 1e-6:
            A = np.column_stack([pred_obs.ravel(), np.ones(pred_obs.size)])
            gb, _, _, _ = np.linalg.lstsq(A, y_obs.ravel(), rcond=None)
            gain = float(np.clip(gb[0], 0.80, 1.20))
            bias = float(np.clip(gb[1], -0.10, 0.10))
        else:
            gain, bias = 1.0, float(np.mean(y_obs - pred_obs))

        warped = gain * _bilinear_edge(self.cal, self.rr_full - best_dr, self.cc_full - best_dc) + bias
        res_obs = y_obs - warped[:, obs_cols]
        x_grid = np.arange(96, dtype=np.float64)
        res_full = np.empty((96, 96), dtype=np.float64)
        for r in range(96):
            res_full[r] = np.interp(x_grid, obs_cols, res_obs[r])
        res_low = gaussian_filter(res_full, sigma=(2.0, 3.0), mode="nearest")
        res_hi = res_full - res_low
        dist_col = np.min(np.abs(x_grid[:, None] - obs_cols[None, :]), axis=1)
        decay = np.exp(-0.5 * (dist_col / 3.5) ** 2)[None, :]
        mean_est = np.clip(warped + res_low + decay * res_hi, 0.0, 1.0)
        mean_est[m] = meas[m]

        _, gx = np.gradient(mean_est)
        local_res = gaussian_filter(np.abs(res_full), sigma=(2.0, 3.0), mode="nearest")
        d_fac = np.sqrt(np.clip(dist_col / 4.5, 0.0, 2.0))[None, :]
        sigma = (0.004 + 0.30 * np.abs(gx) + 0.55 * local_res) * d_fac + 0.002 * (dist_col > 0)[None, :]
        offsets = np.array([-1.32, -0.44, 0.44, 1.32])[:, None, None]
        cur = np.clip(mean_est[None] + offsets * sigma[None], 0.0, 1.0)
        for p in range(4):
            cur[p][m] = meas[m]

        out = np.zeros((4, 96, 96, 3), dtype=np.float64)
        if previous is None:
            out[:, :, :, 1] = self.cal[None]
        else:
            out[:, :, :, :2] = previous[:, :, :, 1:]
        out[:, :, :, 2] = cur
        return out
