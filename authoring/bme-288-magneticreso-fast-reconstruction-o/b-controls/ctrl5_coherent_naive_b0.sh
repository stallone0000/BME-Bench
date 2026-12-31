#!/usr/bin/env bash
# Control 5 (bonus): strong coherent kernel + standard (non-outlier-robust) matched-filter B0
set -euo pipefail
cat > /workspace/datasets.py <<'EOF'
"""Standard matched-filter B0 without outlier rejection."""
import numpy as np
from scipy.ndimage import gaussian_filter, zoom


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
        fgrid = np.linspace(-65.0, 65.0, 521)
        steer = np.exp(-2j * np.pi * fgrid[:, None] * times[None, :])
        field = np.zeros((l_cnt, n, n), dtype=np.float64)
        for l_idx in range(l_cnt):
            nl = nav[l_idx].reshape(e_cnt, -1)
            amp2 = np.mean(np.abs(nl) ** 2, axis=0)
            active = np.any(nl != 0, axis=0)
            best = fgrid[np.argmax(np.abs(steer @ nl), axis=0)].reshape(nh, nh)
            w = np.where(active, amp2, 0.0).reshape(nh, nh)
            sm = gaussian_filter(best * w, sigma=1.0) / (gaussian_filter(w, sigma=1.0) + 1e-6)
            field[l_idx] = np.clip(zoom(sm, 2, order=1), -65.0, 65.0)
        return field
EOF

cat > /workspace/grogify.py <<'EOF'
"""Coherent scout Wiener kernel."""
import numpy as np
from datasets import Calibration


def calibrate(scan):
    data = Calibration(scan)
    field = data.estimate()
    nro, nshots, num_inputs, _ = data.src_vecs.shape
    n_coil = data.img_cal.shape[0]
    xy = scan["xy"].reshape(-1, 2)
    scout = scan["scout"].ravel()
    s_max = float(np.max(np.abs(scout))) + 1e-12
    w_diag = (np.abs(scout) ** 2 + 0.015 * (s_max ** 2) * (np.abs(scout) > 0.1 * s_max)) / (nro * nro)
    sigma2 = float(scan["sigma"]) ** 2
    targets = scan["targets"].astype(np.float64)
    vox = np.where(np.abs(scout) > 0.05 * s_max)[0]
    if len(vox) < 64:
        vox = np.arange(nro * nro)
    w_sub = w_diag[vox]
    xy_sub = xy[vox]
    scout_sub = scout[vox]
    bank = np.zeros((nro, nshots, n_coil, num_inputs, n_coil), dtype=np.complex128)
    for l_idx in range(nshots):
        for i_idx in range(nro):
            h = np.clip(i_idx + np.arange(num_inputs) - 2, 0, nro - 1)
            uh, inv = np.unique(h, return_inverse=True)
            u_cnt = len(uh)
            s_mat, t_mat = data.pairs(l_idx, i_idx, vox, field)
            first_idx = [int(np.where(inv == u)[0][0]) for u in range(u_cnt)]
            s_u = s_mat[:, first_idx, :].reshape(len(vox), u_cnt * n_coil)
            u_vec = scout_sub * np.exp(-2j * np.pi * (xy_sub @ targets[i_idx, l_idx])) / float(nro)
            s_c = u_vec @ s_u
            t_c = u_vec @ t_mat
            g_mat = (
                0.25 * (s_u.conj().T @ (s_u * w_sub[:, None]))
                + np.outer(s_c.conj(), s_c)
                + 1.6 * sigma2 * np.eye(u_cnt * n_coil)
            )
            rhs = 0.25 * ((s_u * w_sub[:, None]).conj().T @ t_mat) + np.outer(s_c.conj(), t_c)
            b_u = np.linalg.solve(g_mat, rhs).T.reshape(n_coil, u_cnt, n_coil)
            counts = np.bincount(inv)
            for j_idx in range(num_inputs):
                u_i = inv[j_idx]
                bank[i_idx, l_idx, :, j_idx, :] = b_u[:, u_i, :] / counts[u_i]
    return field, bank
EOF
