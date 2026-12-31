"""Control 5 (decoupled-selector-ablation):
Full non-rigid multi-scale perception paired with a static uniform selector
to prove adaptive steering is strictly necessary.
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
        self.pyr_sigmas = [2.5, 1.0, 0.0]
        self.cal_pyr = []
        for sig in self.pyr_sigmas:
            im = gaussian_filter(self.cal, sigma=sig, mode="nearest") if sig > 0 else self.cal
            gr, gc = np.gradient(im)
            self.cal_pyr.append((im, gr, gc))

        grid_r = np.linspace(0, 95, 7)
        grid_c = np.linspace(0, 95, 7)
        rr, cc = np.meshgrid(np.arange(96, dtype=np.float64), np.arange(96, dtype=np.float64), indexing="ij")
        B_r = np.exp(-0.5 * ((rr[:, 0, None] - grid_r[None, :]) / 15.0) ** 2)
        B_r /= np.sum(B_r, axis=1, keepdims=True)
        B_c = np.exp(-0.5 * ((cc[0, :, None] - grid_c[None, :]) / 15.0) ** 2)
        B_c /= np.sum(B_c, axis=1, keepdims=True)
        self.B_r = B_r
        self.B_c = B_c
        self.rr_full = rr
        self.cc_full = cc

        L1 = np.zeros((7, 7))
        for i in range(7):
            if i > 0:
                L1[i, i] += 1; L1[i, i - 1] -= 1
            if i < 6:
                L1[i, i] += 1; L1[i, i + 1] -= 1
        Lap = np.kron(L1, np.eye(7)) + np.kron(np.eye(7), L1)
        self.blk_L = np.block([[Lap, np.zeros((49, 49))], [np.zeros((49, 49)), Lap]])
        self.ctrl_ur = np.zeros((7, 7), dtype=np.float64)
        self.ctrl_uc = np.zeros((7, 7), dtype=np.float64)
        self.vel_ur = np.zeros((7, 7), dtype=np.float64)
        self.vel_uc = np.zeros((7, 7), dtype=np.float64)

    def posterior_sample(self, measurements, mask, previous, seed):
        meas = measurements[..., 2]
        m = mask[..., 2]
        obs_cols = np.where(m[0])[0]
        y_obs = meas[:, obs_cols]

        prev_ur = self.ctrl_ur.copy()
        prev_uc = self.ctrl_uc.copy()
        ctrl_ur = self.ctrl_ur + 0.70 * self.vel_ur
        ctrl_uc = self.ctrl_uc + 0.70 * self.vel_uc

        Bc_obs = self.B_c[obs_cols]
        Phi = (self.B_r[:, None, :, None] * Bc_obs[None, :, None, :]).reshape(-1, 49)
        rr_obs = self.rr_full[:, obs_cols]
        cc_obs = self.cc_full[:, obs_cols]

        gain = 1.0
        bias = 0.0
        for lvl, n_it, reg_s, reg_t in ((0, 3, 0.20, 0.015), (1, 3, 0.08, 0.010), (2, 4, 0.035, 0.008)):
            im_c, cr_c, cc_c = self.cal_pyr[lvl]
            sig = self.pyr_sigmas[lvl]
            y_lvl = gaussian_filter(y_obs, sigma=(sig, 0.0), mode="nearest") if sig > 0 else y_obs
            for _ in range(n_it):
                ur_obs = self.B_r @ ctrl_ur @ Bc_obs.T
                uc_obs = self.B_r @ ctrl_uc @ Bc_obs.T
                sr = rr_obs - ur_obs
                sc = cc_obs - uc_obs
                pred_raw = _bilinear_edge(im_c, sr, sc)
                if np.std(pred_raw) > 1e-6:
                    A_gb = np.column_stack([pred_raw.ravel(), np.ones(pred_raw.size)])
                    gb, _, _, _ = np.linalg.lstsq(A_gb, y_lvl.ravel(), rcond=None)
                    gain = float(np.clip(gb[0], 0.75, 1.25))
                    bias = float(np.clip(gb[1], -0.12, 0.12))
                pred = gain * pred_raw + bias
                resid = (y_lvl - pred).ravel()
                w_rob = np.where(np.abs(resid) <= 0.045, 1.0, 0.045 / (np.abs(resid) + 1e-9))
                gr = -gain * _bilinear_edge(cr_c, sr, sc).ravel()
                gc = -gain * _bilinear_edge(cc_c, sr, sc).ravel()
                J = np.hstack([Phi * gr[:, None], Phi * gc[:, None]])
                Jw = J * w_rob[:, None]
                H_mat = Jw.T @ J + reg_s * self.blk_L + reg_t * np.eye(98)
                u_vec = np.concatenate([ctrl_ur.ravel(), ctrl_uc.ravel()])
                u_ref = np.concatenate([prev_ur.ravel(), prev_uc.ravel()])
                rhs = Jw.T @ resid - reg_s * (self.blk_L @ u_vec) - reg_t * (u_vec - u_ref)
                step = np.clip(np.linalg.solve(H_mat, rhs), -1.8, 1.8)
                ctrl_ur += step[:49].reshape(7, 7)
                ctrl_uc += step[49:].reshape(7, 7)

        self.vel_ur = ctrl_ur - prev_ur
        self.vel_uc = ctrl_uc - prev_uc
        self.ctrl_ur = ctrl_ur
        self.ctrl_uc = ctrl_uc

        ur_full = self.B_r @ ctrl_ur @ self.B_c.T
        uc_full = self.B_r @ ctrl_uc @ self.B_c.T
        warped = gain * _bilinear_edge(self.cal, self.rr_full - ur_full, self.cc_full - uc_full) + bias

        res_obs = y_obs - warped[:, obs_cols]
        x_grid = np.arange(96, dtype=np.float64)
        res_full = np.empty((96, 96), dtype=np.float64)
        for r in range(96):
            res_full[r] = np.interp(x_grid, obs_cols, res_obs[r])
        res_low = gaussian_filter(res_full, sigma=(2.5, 3.5), mode="nearest")
        res_hi = res_full - res_low
        dist_col = np.min(np.abs(x_grid[:, None] - obs_cols[None, :]), axis=1)
        decay = np.exp(-0.5 * (dist_col / 3.5) ** 2)[None, :]
        mean_est = np.clip(warped + res_low + decay * res_hi, 0.0, 1.0)
        mean_est[m] = meas[m]

        _, gx = np.gradient(mean_est)
        local_res_sm = gaussian_filter(np.abs(res_full), sigma=(2.0, 3.0), mode="nearest")
        d_fac = np.sqrt(np.clip(dist_col / 4.5, 0.0, 2.0))[None, :]
        sigma = (0.003 + 0.28 * np.abs(gx) + 0.55 * local_res_sm) * d_fac + 0.0015 * (dist_col > 0)[None, :]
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
