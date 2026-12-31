"""Control 4: Strong competent baseline — multi-frame kinematic tip tracking & 2D robust local polynomial inpainting."""
import math
import numpy as np
from geometry import SegmentedCloud

SQRT2 = math.sqrt(2.0)
Y_SLICE = np.array([-50.0, -25.0, 0.0, 25.0, 50.0], dtype=np.float64)


class OctPointCloud(SegmentedCloud):
    def find_needle_tip(self, frame, state):
        shift = frame.travel / SQRT2
        pts = self.needle_points

        # Extract candidate points from slices 1, 2, 3 with exact 12 um z-offset on y=+-25
        if len(pts) > 0:
            s = pts[:, 0]
            mask = (s == 1) | (s == 2) | (s == 3)
            pts = pts[mask]

        c_offsets = state.setdefault("shaft_c_list", [])
        x0_cands = state.setdefault("x0_cands", [])

        if len(pts) > 0:
            s = pts[:, 0]
            x = 8.0 * pts[:, 2].astype(np.float64)
            z = 6.0 * pts[:, 1].astype(np.float64) - np.where(s == 2, 0.0, 12.0)
            # Invariant c = z - x = Z0 - X0
            c_vals = z - x

            # Robust mode/RANSAC for c = z - x
            if len(c_offsets) > 0:
                c_prior = float(np.median(c_offsets))
                inliers = np.abs(c_vals - c_prior) <= 14.0
                if np.sum(inliers) >= 5:
                    c_frame = float(np.median(c_vals[inliers]))
                else:
                    c_frame = self._find_best_c(c_vals)
            else:
                c_frame = self._find_best_c(c_vals)

            inliers = np.abs(c_vals - c_frame) <= 12.0
            if np.sum(inliers) >= 4:
                c_offsets.append(float(np.median(c_vals[inliers])))
                # Filter distal points along the shaft line (reject disconnected false blobs)
                for sl, x_adj in ((2, 0.0), (1, 10.0), (3, 10.0)):
                    m_sl = inliers & (s == sl)
                    if np.sum(m_sl) >= 3:
                        cols = np.sort(pts[m_sl, 2])
                        # Reject isolated blobs separated by > 4 empty columns from main shaft
                        end_idx = len(cols) - 1
                        while end_idx > 0 and (cols[end_idx] - cols[end_idx - 1]) > 4:
                            end_idx -= 1
                        x_end = 8.0 * float(cols[end_idx]) + x_adj
                        x0_est = x_end - shift
                        if 335.0 <= x0_est <= 455.0:
                            x0_cands.append(x0_est)

        c_hat = float(np.median(c_offsets)) if c_offsets else 0.0
        if x0_cands:
            # Upper-quantile robust estimate resists distal truncation bursts while rejecting positive outliers
            arr = np.sort(np.array(x0_cands, dtype=np.float64))
            q_idx = min(len(arr) - 1, int(math.floor(0.80 * (len(arr) - 1))))
            x0_hat = float(np.clip(arr[q_idx], 350.0, 440.0))
        else:
            x0_hat = 395.0

        z0_hat = float(np.clip(x0_hat + c_hat, 350.0, 440.0))
        x_hat = float(np.clip(x0_hat + shift, 0.0, 1272.0))
        z_hat = float(np.clip(z0_hat + shift, 0.0, 1338.0))
        state["last_tip"] = (x_hat, z_hat)
        return x_hat, z_hat

    @staticmethod
    def _find_best_c(c_vals):
        # Histogram / sliding window consensus in [-120, 120]
        best_c = float(np.median(c_vals))
        best_cnt = -1
        for cand in c_vals:
            if -110.0 <= cand <= 110.0:
                cnt = int(np.sum(np.abs(c_vals - cand) <= 10.0))
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_c = float(np.median(c_vals[np.abs(c_vals - cand) <= 10.0]))
        return best_c

    def inpaint_layers(self, tip, frame, state):
        tx, _ = tip
        ilm_map = self.depth_map(2) * 6.0
        rpe_map = self.depth_map(3) * 6.0

        ilm_hat = self._fit_surface_at_tip(ilm_map, tx, state.get("prev_ilm"))
        rpe_hat = self._fit_surface_at_tip(rpe_map, tx, state.get("prev_rpe"))

        ilm_hat = float(np.clip(ilm_hat, 6.0, 1310.0))
        rpe_hat = float(np.clip(rpe_hat, ilm_hat + 20.0, 1338.0))
        state["prev_ilm"] = ilm_hat
        state["prev_rpe"] = rpe_hat
        return ilm_hat, rpe_hat

    @staticmethod
    def _fit_surface_at_tip(z_map, tx, prev_val):
        # Collect points in a local window around tx across all 5 slices
        # Basis: [1, dx, dx^2, y, y^2] with Huber/IRLS weighting
        xs = []
        ys = []
        zs = []
        for s in range(5):
            y = Y_SLICE[s]
            row = z_map[s]
            nz = np.nonzero(row > 0.0)[0]
            if len(nz) == 0:
                continue
            x_all = 8.0 * nz.astype(np.float64)
            dx = x_all - tx
            keep = np.abs(dx) <= 220.0
            if np.any(keep):
                xs.append(dx[keep])
                ys.append(np.full(int(np.sum(keep)), y, dtype=np.float64))
                zs.append(row[nz[keep]])

        if not xs:
            return prev_val if prev_val is not None else 600.0

        dx = np.concatenate(xs)
        y = np.concatenate(ys)
        z = np.concatenate(zs)

        if len(z) < 8:
            return float(np.median(z))

        # Spatial Gaussian weights
        w_sp = np.exp(-0.5 * ((dx / 110.0) ** 2 + (y / 70.0) ** 2)) + 1e-3
        # Design matrix [1, dx/100, (dx/100)^2, y/50, (y/50)^2]
        dxn = dx / 100.0
        yn = y / 50.0
        A = np.column_stack([np.ones_like(dxn), dxn, dxn * dxn, yn, yn * yn])

        # Initial robust filter via local median
        med = float(np.median(z))
        mad = float(np.median(np.abs(z - med))) + 4.0
        w = w_sp * np.where(np.abs(z - med) <= max(22.0, 3.5 * mad), 1.0, 0.02)

        reg = np.diag([0.0, 1e-3, 2e-2, 1e-3, 5e-2])
        coef = np.zeros(5, dtype=np.float64)
        for _ in range(4):
            Aw = A * w[:, None]
            H = A.T @ Aw + reg
            b = Aw.T @ z
            try:
                coef = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                return float(np.median(z))
            resid = z - A @ coef
            scale = float(np.median(np.abs(resid))) * 1.4826 + 2.5
            r_abs = np.abs(resid)
            # Tukey-like downweighting for interface patches
            w_rob = np.where(r_abs <= 2.5 * scale, 1.0 / (1.0 + (r_abs / (2.0 * scale)) ** 2), 1e-4)
            w = w_sp * w_rob

        return float(coef[0])
