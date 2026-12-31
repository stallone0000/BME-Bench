"""Control 4b (stronger-competent-baseline: global 2D affine registration + photometric + smooth residual + calibrated particles).
Tests whether a 6-DOF global affine model (translation + radial/angular scaling + shear) can pass without regional non-rigid tracking.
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
        self.pyr = []
        for sig in (2.0, 0.0):
            im = gaussian_filter(self.cal, sigma=sig, mode="nearest") if sig > 0 else self.cal
            gr, gc = np.gradient(im)
            self.pyr.append((sig, im, gr, gc))
        self.rr_full, self.cc_full = np.meshgrid(
            np.arange(96, dtype=np.float64), np.arange(96, dtype=np.float64), indexing="ij"
        )
        self.rn = (self.rr_full - 47.5) / 48.0
        self.cn = (self.cc_full - 47.5) / 48.0
        # 6 affine params: ur = p0 + p1*rn + p2*cn, uc = p3 + p4*rn + p5*cn
        self.p = np.zeros(6, dtype=np.float64)
        self.vel = np.zeros(6, dtype=np.float64)

    def posterior_sample(self, measurements, mask, previous, seed):
        meas = measurements[..., 2]
        m = mask[..., 2]
        obs_cols = np.where(m[0])[0]
        y_obs = meas[:, obs_cols]
        rr_obs = self.rr_full[:, obs_cols]
        cc_obs = self.cc_full[:, obs_cols]
        rn_obs = self.rn[:, obs_cols].ravel()
        cn_obs = self.cn[:, obs_cols].ravel()
        ones = np.ones_like(rn_obs)
        B = np.column_stack([ones, rn_obs, cn_obs])

        prev_p = self.p.copy()
        p = self.p + 0.65 * self.vel
        gain, bias = 1.0, 0.0
        for sig, im_c, cr_c, cc_c in self.pyr:
            y_lvl = gaussian_filter(y_obs, sigma=(sig, 0.0), mode="nearest") if sig > 0 else y_obs
            for _ in range(5):
                ur_obs = (B @ p[:3]).reshape(96, 12)
                uc_obs = (B @ p[3:]).reshape(96, 12)
                sr = rr_obs - ur_obs
                sc = cc_obs - uc_obs
                pred_raw = _bilinear_edge(im_c, sr, sc)
                if np.std(pred_raw) > 1e-6:
                    A_gb = np.column_stack([pred_raw.ravel(), ones])
                    gb, _, _, _ = np.linalg.lstsq(A_gb, y_lvl.ravel(), rcond=None)
                    gain = float(np.clip(gb[0], 0.78, 1.22))
                    bias = float(np.clip(gb[1], -0.12, 0.12))
                pred = gain * pred_raw + bias
                resid = (y_lvl - pred).ravel()
                w = np.where(np.abs(resid) <= 0.05, 1.0, 0.05 / (np.abs(resid) + 1e-9))
                gr = -gain * _bilinear_edge(cr_c, sr, sc).ravel()
                gc = -gain * _bilinear_edge(cc_c, sr, sc).ravel()
                J = np.hstack([B * gr[:, None], B * gc[:, None]])
                Jw = J * w[:, None]
                H_mat = Jw.T @ J + 0.02 * np.eye(6)
                rhs = Jw.T @ resid - 0.02 * (p - prev_p)
                dp = np.clip(np.linalg.solve(H_mat, rhs), -1.5, 1.5)
                p = p + dp

        self.vel = p - prev_p
        self.p = p

        ur_full = p[0] + p[1] * self.rn + p[2] * self.cn
        uc_full = p[3] + p[4] * self.rn + p[5] * self.cn
        warped = gain * _bilinear_edge(self.cal, self.rr_full - ur_full, self.cc_full - uc_full) + bias

        res_obs = y_obs - warped[:, obs_cols]
        x_grid = np.arange(96, dtype=np.float64)
        res_full = np.empty((96, 96), dtype=np.float64)
        for r in range(96):
            res_full[r] = np.interp(x_grid, obs_cols, res_obs[r])
        res_low = gaussian_filter(res_full, sigma=(2.2, 3.2), mode="nearest")
        res_hi = res_full - res_low
        dist_col = np.min(np.abs(x_grid[:, None] - obs_cols[None, :]), axis=1)
        decay = np.exp(-0.5 * (dist_col / 3.5) ** 2)[None, :]
        mean_est = np.clip(warped + res_low + decay * res_hi, 0.0, 1.0)
        mean_est[m] = meas[m]

        _, gx = np.gradient(mean_est)
        local_res = gaussian_filter(np.abs(res_full), sigma=(2.0, 3.0), mode="nearest")
        d_fac = np.sqrt(np.clip(dist_col / 4.5, 0.0, 2.0))[None, :]
        sigma = (0.003 + 0.28 * np.abs(gx) + 0.55 * local_res) * d_fac + 0.0015 * (dist_col > 0)[None, :]
        offsets = np.array([-1.32, -0.44, 0.44, 1.32])[:, None, None]
        cur = np.clip(mean_est[None] + offsets * sigma[None], 0.0, 1.0)
        for k_p in range(4):
            cur[k_p][m] = meas[m]

        out = np.zeros((4, 96, 96, 3), dtype=np.float64)
        if previous is None:
            out[:, :, :, 1] = self.cal[None]
        else:
            out[:, :, :, :2] = previous[:, :, :, 1:]
        out[:, :, :, 2] = cur
        return out
