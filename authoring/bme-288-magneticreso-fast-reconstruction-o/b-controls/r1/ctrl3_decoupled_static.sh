#!/usr/bin/env bash
# Control 3: decoupled/naive (ignores bipolar odd-echo phase P, ignores pilot electronic gain G, ignores cov)
set -eu
cat > /workspace/datasets.py <<'PY'
"""Decoupled naive field estimator (ignores bipolar odd-echo phase P and paired-echo wrapping)."""
import numpy as np


class Calibration:
    def __init__(self, scan):
        self.scan = scan
        self.img_cal = scan['reference'].reshape(len(scan['reference']), -1)
        self.grd = scan['xy'].reshape(-1, 2)
        self.src_vecs = scan['offsets']

    def pairs(self, shot, readout, voxel_inds, field):
        grd_batch = self.grd[voxel_inds]
        src_vecs_batch = self.src_vecs[readout, shot]
        target_batch = self.img_cal[:, voxel_inds].T
        db0_vals = field[shot].ravel()[voxel_inds]
        source_phase = np.exp(1j * 2 * np.pi * db0_vals * self.scan['te'])
        source_batch_temp = self.scan['moving'][shot].reshape(len(self.img_cal), -1)[:, voxel_inds].T * source_phase[:, None]
        exps = np.exp(-2j * np.pi * np.einsum('bd,jd->bj', grd_batch, src_vecs_batch))
        source_batch = np.einsum('bc,bj->bjc', source_batch_temp, exps)
        return source_batch, target_batch

    def estimate(self):
        nav = self.scan['nav']
        times = self.scan['times']
        xy = self.scan['xy']
        L, E, nh, nw = nav.shape
        N = xy.shape[0]
        grid = np.linspace(-65.0, 65.0, 261)
        ex = np.exp(-2j * np.pi * times[:, None] * grid[None, :])
        x_e, y_e = xy[::2, ::2, 0].ravel(), xy[::2, ::2, 1].ravel()
        A_e = np.stack([np.ones_like(x_e), x_e, y_e], axis=1)
        x_f, y_f = xy[..., 0].ravel(), xy[..., 1].ravel()
        A_f = np.stack([np.ones_like(x_f), x_f, y_f], axis=1)
        out = np.zeros((L, N, N), dtype=np.float64)
        for l in range(L):
            z = nav[l].reshape(E, -1).T  # (256, E)
            obs = (z != 0).all(axis=1)
            if obs.sum() >= 3:
                prof = np.abs(z[obs] @ ex)
                f0 = grid[prof.argmax(axis=1)]
                w = np.sqrt(np.mean(np.abs(z[obs]) ** 2, axis=1))
                coef = np.linalg.lstsq(A_e[obs] * w[:, None], f0 * w, rcond=None)[0]
                out[l] = np.clip((A_f @ coef).reshape(N, N), -65.0, 65.0)
        return out
PY

cat > /workspace/grogify.py <<'PY'
"""Decoupled naive kernel bank (ignores electronic gain G from pilot and ignores cov)."""
import numpy as np
from datasets import Calibration


def calibrate(scan):
    data = Calibration(scan)
    field = data.estimate()
    nro, nshots, num_inputs, _ = data.src_vecs.shape
    n_coil = data.img_cal.shape[0]
    scout = scan['scout'].reshape(-1)
    valid = np.flatnonzero(np.abs(scout) > 0.045)
    xy = scan['xy'].reshape(-1, 2)[valid]
    ref = scan['reference'].reshape(n_coil, -1)[:, valid]
    mov = scan['moving'].reshape(nshots, n_coil, -1)[:, :, valid]
    offsets = scan['offsets'].astype(np.float64)
    te = float(scan['te'])
    sigma = float(scan['sigma'])
    w = (np.abs(scout[valid]) ** 2 + 0.01 * np.mean(np.abs(scout[valid]) ** 2)) / (nro * nro)
    rw = ref * w[None, :]
    reg = (sigma ** 2) * np.eye(num_inputs * n_coil, dtype=np.complex128)
    bank = np.zeros((nro, nshots, n_coil, num_inputs, n_coil), dtype=np.complex128)
    for l in range(nshots):
        src_base = mov[l] * np.exp(2j * np.pi * te * field[l].reshape(-1)[valid])[None, :]
        exps = np.exp(-2j * np.pi * np.einsum('ijd,rd->ijr', offsets[:, l], xy))
        S = (exps[:, :, None, :] * src_base[None, None, :, :]).reshape(nro, num_inputs * n_coil, -1)
        H = np.matmul(S * w[None, None, :], np.conj(np.swapaxes(S, -1, -2))) + reg[None]
        RHS = np.matmul(rw[None], np.conj(np.swapaxes(S, -1, -2)))
        B = np.swapaxes(np.linalg.solve(np.swapaxes(H, -1, -2), np.swapaxes(RHS, -1, -2)), -1, -2)
        bank[:, l] = B.reshape(nro, n_coil, num_inputs, n_coil)
    return field, bank
PY
