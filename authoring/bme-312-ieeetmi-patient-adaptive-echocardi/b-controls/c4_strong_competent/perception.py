import numpy as np


def _shift_image(img, dr, dj):
    h, w = img.shape
    rr = np.clip(np.arange(h, dtype=np.float64) - dr, 0.0, h - 1.0)
    cc = np.clip(np.arange(w, dtype=np.float64) - dj, 0.0, w - 1.0)
    r0 = np.floor(rr).astype(np.int64)
    c0 = np.floor(cc).astype(np.int64)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    fr = (rr - r0)[:, None]
    fc = (cc - c0)[None, :]
    v00 = img[np.ix_(r0, c0)]
    v01 = img[np.ix_(r0, c1)]
    v10 = img[np.ix_(r1, c0)]
    v11 = img[np.ix_(r1, c1)]
    return (
        v00 * (1.0 - fr) * (1.0 - fc)
        + v01 * (1.0 - fr) * fc
        + v10 * fr * (1.0 - fc)
        + v11 * fr * fc
    )


class Perception:
    """Strong competent classical baseline:
    - Rigid global translation tracking on calibrated H lines
    - Huber-IRLS global (a, b0, c0) calibration of fast lines F against warped prior
    - Per-line (b_j, c_j) offset correction + Tukey/Huber clutter rejection
    - Distance-weighted residual propagation across columns
    - Uncertainty-scaled 4-particle spread around posterior mean
    """

    def __init__(self, calibration):
        self.calibration = calibration.astype(np.float64).copy()
        self.reference_lines = None
        self.z = (np.arange(96, dtype=np.float64) - 47.5) / 47.5
        self.age = np.zeros(96, dtype=np.float64)
        self.prev_mean = self.calibration.copy()
        self.err_ewma = np.full((96, 96), 0.018, dtype=np.float64)

    def _estimate_global_shift(self, prev_img, meas_h, h_lines):
        best_loss = np.inf
        best_dr, best_dj = 0.0, 0.0
        for dr in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
            for dj in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
                warped = _shift_image(prev_img, dr, dj)
                diff = warped[:, h_lines] - meas_h
                loss = float(np.mean(diff * diff))
                if loss < best_loss:
                    best_loss = loss
                    best_dr, best_dj = dr, dj
        c_dr, c_dj = best_dr, best_dj
        for dr in (c_dr - 0.25, c_dr, c_dr + 0.25):
            for dj in (c_dj - 0.25, c_dj, c_dj + 0.25):
                warped = _shift_image(prev_img, dr, dj)
                diff = warped[:, h_lines] - meas_h
                loss = float(np.mean(diff * diff))
                if loss < best_loss:
                    best_loss = loss
                    best_dr, best_dj = dr, dj
        return best_dr, best_dj

    def _calibrate_fast_lines(self, pred, y_f):
        x_c = pred - 0.30
        z_mat = np.broadcast_to(self.z[:, None], y_f.shape)
        valid = (y_f > 0.015) & (y_f < 0.985)
        if np.sum(valid) < 24:
            return pred.copy(), np.full(y_f.shape, 0.04, dtype=np.float64)

        xv = x_c[valid]
        zv = z_mat[valid]
        yv = y_f[valid] - 0.30
        A_mat = np.column_stack([xv, np.ones_like(xv), zv])
        w = np.ones_like(yv)
        params = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        for _ in range(6):
            Aw = A_mat * w[:, None]
            reg = np.diag([1e-3, 1e-4, 1e-4])
            lhs = Aw.T @ A_mat + reg
            rhs = Aw.T @ yv + np.array([1e-3, 0.0, 0.0])
            params = np.linalg.solve(lhs, rhs)
            params[0] = float(np.clip(params[0], 0.65, 1.35))
            params[1] = float(np.clip(params[1], -0.15, 0.15))
            params[2] = float(np.clip(params[2], -0.12, 0.12))
            resid = yv - A_mat @ params
            w = 1.0 / np.maximum(0.025, np.abs(resid))

        a_hat, b0_hat, c0_hat = params
        x_inv = np.empty_like(y_f)
        rel_w = np.empty_like(y_f)
        for k in range(y_f.shape[1]):
            yk = y_f[:, k]
            pk = pred[:, k]
            vk = (yk > 0.015) & (yk < 0.985)
            if np.sum(vk) >= 12:
                rk = (yk[vk] - 0.30) - (a_hat * (pk[vk] - 0.30) + b0_hat + c0_hat * self.z[vk])
                zk = self.z[vk]
                Ak = np.column_stack([np.ones_like(zk), zk])
                wk = np.ones_like(rk)
                d_par = np.zeros(2, dtype=np.float64)
                for _ in range(4):
                    Akw = Ak * wk[:, None]
                    d_par = np.linalg.solve(
                        Akw.T @ Ak + np.diag([0.5, 0.5]),
                        Akw.T @ rk,
                    )
                    d_par[0] = float(np.clip(d_par[0], -0.05, 0.05))
                    d_par[1] = float(np.clip(d_par[1], -0.04, 0.04))
                    wk = 1.0 / np.maximum(0.02, np.abs(rk - Ak @ d_par))
                db, dc = d_par
            else:
                db, dc = 0.0, 0.0

            x_raw = 0.30 + (yk - 0.30 - (b0_hat + db) - (c0_hat + dc) * self.z) / a_hat
            x_raw = np.clip(x_raw, 0.0, 1.0)
            diff = x_raw - pk
            ad = np.abs(diff)
            inlier_w = np.where(
                (yk <= 0.01) | (yk >= 0.99),
                0.08,
                np.where(ad < 0.045, 0.78, 0.78 * (0.045 / np.maximum(ad, 1e-6)) ** 2),
            )
            x_inv[:, k] = pk + inlier_w * diff
            rel_w[:, k] = inlier_w
        return x_inv, rel_w

    def posterior_sample(self, measurements, mask, previous, seed):
        h, w = self.calibration.shape
        out = np.zeros((4, h, w, 3), dtype=np.float64)
        if previous is None:
            out[:, :, :, 1] = self.calibration
            prev_img = self.calibration.copy()
        else:
            out[:, :, :, 0] = previous[:, :, :, 1]
            out[:, :, :, 1] = previous[:, :, :, 2]
            prev_img = self.prev_mean

        h_lines = np.asarray(self.reference_lines, dtype=np.int64)
        all_obs = np.where(mask[0, :, 2])[0]
        h_set = set(h_lines.tolist())
        f_lines = np.array([c for c in all_obs if int(c) not in h_set], dtype=np.int64)

        meas_h = measurements[:, h_lines, 2]
        dr, dj = self._estimate_global_shift(prev_img, meas_h, h_lines)
        pred = _shift_image(prev_img, dr, dj)

        # Global depth-dependent brightness adjustment estimated from H
        res_h = meas_h - pred[:, h_lines]
        mean_r = np.mean(res_h, axis=1)
        g_fit = np.polyfit(self.z, mean_r, 1)
        pred = np.clip(pred + (g_fit[1] + g_fit[0] * self.z)[:, None], 0.0, 1.0)

        # Calibrate fast lines
        x_f_hat, w_f = self._calibrate_fast_lines(pred[:, f_lines], measurements[:, f_lines, 2])

        # Propagate residuals across columns using Gaussian kernel
        cols = np.arange(w, dtype=np.float64)
        num = np.zeros((h, w), dtype=np.float64)
        den = np.full((h, w), 0.15, dtype=np.float64)

        for idx, c in enumerate(h_lines):
            k_col = np.exp(-0.5 * ((cols - c) / 3.4) ** 2)[None, :]
            num += k_col * (meas_h[:, idx : idx + 1] - pred[:, c : c + 1])
            den += k_col

        for idx, c in enumerate(f_lines):
            k_col = np.exp(-0.5 * ((cols - c) / 3.0) ** 2)[None, :] * (0.75 * w_f[:, idx : idx + 1])
            num += k_col * (x_f_hat[:, idx : idx + 1] - pred[:, c : c + 1])
            den += k_col

        mean_img = np.clip(pred + num / den, 0.0, 1.0)
        mean_img[:, h_lines] = meas_h

        self.age += 1.0
        self.age[h_lines] = 0.0
        self.age[f_lines] = 0.35

        h_err = np.abs(meas_h - pred[:, h_lines])
        base_sig = float(np.clip(np.mean(h_err) * 1.15, 0.012, 0.045))
        dist_h = np.abs(cols[:, None] - h_lines[None, :]).min(axis=1)
        dist_all = np.abs(cols[:, None] - all_obs[None, :]).min(axis=1)
        col_sig = base_sig * (0.65 + 0.14 * np.minimum(dist_all, 7.0) + 0.025 * np.minimum(dist_h, 20.0))
        grad_r = np.abs(np.gradient(mean_img, axis=0))
        grad_c = np.abs(np.gradient(mean_img, axis=1))
        pix_sig = np.clip(col_sig[None, :] * (0.75 + 2.2 * np.sqrt(grad_r**2 + grad_c**2)), 0.008, 0.095)
        self.err_ewma = 0.6 * self.err_ewma + 0.4 * pix_sig
        spread = 1.32 * self.err_ewma

        multipliers = (-1.0, -0.33, 0.33, 1.0)
        for p, mult in enumerate(multipliers):
            cand = np.clip(mean_img + mult * spread, 0.0, 1.0)
            cand[:, h_lines] = meas_h
            out[p, :, :, 2] = cand

        self.prev_mean = mean_img
        return out
