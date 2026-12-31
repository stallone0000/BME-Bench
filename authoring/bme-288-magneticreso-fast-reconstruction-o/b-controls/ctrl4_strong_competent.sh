#!/usr/bin/env bash
# Control 4: strong-competent-baseline (fast sparse-solver implementation)
# Full bug-free implementation with:
#  - Outlier-robust 4-of-5 multi-echo B0 estimation + IRLS exact-grid sparse biharmonic interpolation
#  - Duplicate-tap-collapsed diagonal |scout|^2 weighted Tikhonov kernel calibration (standard textbook Wiener without coherent spatial correlation)
set -euo pipefail
cat > /workspace/datasets.py <<'EOF'
"""Strong competent baseline: robust exact-grid sparse biharmonic B0 estimation."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

_TPS_CACHE = {}


def _get_tps(n):
    if n in _TPS_CACHE:
        return _TPS_CACHE[n]
    idx_grid = np.arange(n * n).reshape(n, n)
    r_idx, c_idx, vals = [], [], []
    row = 0
    for p in range(n):
        for q in range(1, n - 1):
            r_idx.extend([row, row, row])
            c_idx.extend([idx_grid[p, q - 1], idx_grid[p, q], idx_grid[p, q + 1]])
            vals.extend([1.0, -2.0, 1.0])
            row += 1
    for p in range(1, n - 1):
        for q in range(n):
            r_idx.extend([row, row, row])
            c_idx.extend([idx_grid[p - 1, q], idx_grid[p, q], idx_grid[p + 1, q]])
            vals.extend([1.0, -2.0, 1.0])
            row += 1
    s = np.sqrt(2.0)
    for p in range(n - 1):
        for q in range(n - 1):
            r_idx.extend([row, row, row, row])
            c_idx.extend([idx_grid[p, q], idx_grid[p, q + 1], idx_grid[p + 1, q], idx_grid[p + 1, q + 1]])
            vals.extend([s, -s, -s, s])
            row += 1
    d2 = sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(row, n * n))
    p_tps = (d2.T @ d2).tocsc()
    res = (p_tps, idx_grid[::2, ::2].ravel())
    _TPS_CACHE[n] = res
    return res


class Calibration:
    def __init__(self, scan):
        self.scan = scan
        self.img_cal = scan["reference"].reshape(len(scan["reference"]), -1)
        self.grd = scan["xy"].reshape(-1, 2)
        self.src_vecs = scan["offsets"]

    def pairs(self, shot, readout, voxel_inds, field):
        grd_batch = self.grd[voxel_inds]
        src_vecs_batch = self.src_vecs[readout, shot]
        target_batch = self.img_cal[:, voxel_inds].T
        db0_vals = field[shot].ravel()[voxel_inds]
        source_phase = np.exp(1j * 2 * np.pi * db0_vals * self.scan["te"])
        source_batch_temp = (
            self.scan["moving"][shot].reshape(len(self.img_cal), -1)[:, voxel_inds].T
            * source_phase[:, None]
        )
        exps = np.exp(-2j * np.pi * np.einsum("bd,jd->bj", grd_batch, src_vecs_batch))
        source_batch = np.einsum("bc,bj->bjc", source_batch_temp, exps)
        return source_batch, target_batch

    def estimate(self):
        nav = self.scan["nav"]
        times = self.scan["times"]
        l_cnt, e_cnt, nh, _ = nav.shape
        n = nh * 2
        p_tps, obs_idx = _get_tps(n)
        fgrid = np.linspace(-65.0, 65.0, 521)
        steer = np.exp(-2j * np.pi * fgrid[:, None] * times[None, :])
        subs = [np.array([k for k in range(e_cnt) if k != d]) for d in range(e_cnt)]
        field = np.zeros((l_cnt, n, n), dtype=np.float64)

        for l_idx in range(l_cnt):
            nl = nav[l_idx].reshape(e_cnt, -1)
            amp2 = np.mean(np.abs(nl) ** 2, axis=0)
            active = np.any(nl != 0, axis=0)
            best_score = np.zeros(nl.shape[1])
            best_f = np.zeros(nl.shape[1])
            best_sub = np.zeros(nl.shape[1], dtype=int)
            for s_i, sub in enumerate(subs):
                sc = np.abs(steer[:, sub] @ nl[sub])
                idx_m = np.argmax(sc, axis=0)
                val_m = sc[idx_m, np.arange(nl.shape[1])]
                better = val_m > best_score
                best_score[better] = val_m[better]
                best_f[better] = fgrid[idx_m[better]]
                best_sub[better] = s_i

            f_est = best_f.copy()
            w_est = np.zeros(nl.shape[1])
            for p_i in range(nl.shape[1]):
                if not active[p_i] or amp2[p_i] < 1e-3:
                    continue
                sub = subs[best_sub[p_i]]
                y_p = nl[:, p_i]
                f0 = f_est[p_i]
                c_sub = np.mean(y_p[sub] * np.exp(-2j * np.pi * f0 * times[sub]))
                res_all = np.abs(y_p - c_sub * np.exp(2j * np.pi * f0 * times))
                med_res = np.median(res_all[sub]) + 1e-4
                inliers = res_all < max(3.5 * med_res, 0.25 * np.abs(c_sub))
                if inliers.sum() < 3:
                    inliers = np.zeros(e_cnt, dtype=bool)
                    inliers[sub] = True
                floc = np.linspace(f0 - 0.4, f0 + 0.4, 33)
                sc_loc = np.abs(
                    np.exp(-2j * np.pi * floc[:, None] * times[None, inliers]) @ y_p[inliers]
                )
                f_ref = floc[np.argmax(sc_loc)]
                f_est[p_i] = f_ref
                c_in = np.mean(y_p[inliers] * np.exp(-2j * np.pi * f_ref * times[inliers]))
                fit_res = np.mean(
                    np.abs(y_p[inliers] - c_in * np.exp(2j * np.pi * f_ref * times[inliers])) ** 2
                )
                coh = (np.abs(c_in) ** 2) / (np.abs(c_in) ** 2 + fit_res + 1e-6)
                w_est[p_i] = (np.abs(c_in) ** 2) * (coh ** 2) * (inliers.sum() / e_cnt)

            w_cur = w_est.copy()
            med_w = float(np.median(w_est[w_est > 0.05])) if np.any(w_est > 0.05) else 0.1
            lam_s = 0.08 * med_w
            for _ in range(3):
                diag_w = np.zeros(n * n)
                diag_w[obs_idx] = w_cur
                h_mat = (lam_s * p_tps + sparse.diags(diag_w, format="csc")).tocsc()
                rhs = np.zeros(n * n)
                rhs[obs_idx] = w_cur * f_est
                f_full = spsolve(h_mat, rhs)
                resid = np.abs(f_full[obs_idx] - f_est)
                w_cur = w_est / np.maximum(1.0, resid / 1.5)
            field[l_idx] = np.clip(f_full.reshape(n, n), -65.0, 65.0)
        return field
EOF

cat > /workspace/grogify.py <<'EOF'
"""Strong competent baseline: duplicate-tap-aware diagonal |scout|^2 weighted Tikhonov kernel."""
import numpy as np
from datasets import Calibration


def calibrate(scan):
    data = Calibration(scan)
    field = data.estimate()
    nro, nshots, num_inputs, _ = data.src_vecs.shape
    n_coil = data.img_cal.shape[0]
    scout_abs = np.abs(scan["scout"]).ravel()
    w_diag = (scout_abs ** 2 + 0.015 * (np.max(scout_abs) ** 2)) / (nro * nro)
    sigma2 = float(scan["sigma"]) ** 2
    vox = np.where(scout_abs > 0.05 * np.max(scout_abs))[0]
    if len(vox) < 64:
        vox = np.arange(nro * nro)
    w_sub = w_diag[vox]
    bank = np.zeros((nro, nshots, n_coil, num_inputs, n_coil), dtype=np.complex128)
    for l_idx in range(nshots):
        for i_idx in range(nro):
            h = np.clip(i_idx + np.arange(num_inputs) - 2, 0, nro - 1)
            uh, inv = np.unique(h, return_inverse=True)
            u_cnt = len(uh)
            s_mat, t_mat = data.pairs(l_idx, i_idx, vox, field)
            first_idx = [int(np.where(inv == u)[0][0]) for u in range(u_cnt)]
            s_u = s_mat[:, first_idx, :].reshape(len(vox), u_cnt * n_coil)
            sw = s_u * w_sub[:, None]
            g_mat = s_u.conj().T @ sw + (sigma2 * 3.0) * np.eye(u_cnt * n_coil)
            b_u = np.linalg.solve(g_mat, sw.conj().T @ t_mat).T.reshape(n_coil, u_cnt, n_coil)
            counts = np.bincount(inv)
            for j_idx in range(num_inputs):
                u_i = inv[j_idx]
                bank[i_idx, l_idx, :, j_idx, :] = b_u[:, u_i, :] / counts[u_i]
    return field, bank
EOF
