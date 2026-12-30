# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for scan-conditioned scores.
import numpy as np
from physics import fft2c, ifft2c


def k2wgt(X,W):
    Y = np.multiply(X,W)
    return Y

def wgt2k(X,W,DC):
    Y = np.divide(X,W,out=np.zeros_like(X),where=W!=0)
    Y[W==0] = DC[W==0]
    return Y


def pc_mean(k, band, clean, sigma, adjacent, correct):
    x = k2wgt(k, band)
    grad = (k2wgt(clean, band)-x) * np.minimum(1., band) / sigma**2
    if correct:
        step_size = (0.5*sigma)**2 * 2
        x_mean = x + step_size * grad
    else:
        G = np.sqrt(sigma**2 - adjacent**2)
        f = -G**2 * grad
        x_mean = x - f
    return wgt2k(x_mean, band, k)


# Editable implementation below
def _edge_reg_grad(x, delta=0.015):
    """Complex Huber-TV gradient preserving sharp edges while smoothing flat regions."""
    out = np.zeros_like(x)
    dx = x[:, 1:] - x[:, :-1]
    wx = 1.0 / np.sqrt(np.abs(dx) ** 2 + delta * delta)
    out[:, :-1] -= wx * dx
    out[:, 1:] += wx * dx
    dy = x[1:, :] - x[:-1, :]
    wy = 1.0 / np.sqrt(np.abs(dy) ** 2 + delta * delta)
    out[:-1, :] -= wy * dy
    out[1:, :] += wy * dy
    return out


def _cg_sense_edge_air(y_demod, weight, sens, x0, air_mask, n_iter=24, lam_tv=8e-5, lam_air=0.25):
    s = sens.astype(np.complex128)
    def A(x):
        return fft2c((x[:, :, None] * s).astype(np.complex64)).astype(np.complex128)
    def AH(k):
        return np.sum(ifft2c(k.astype(np.complex64)).astype(np.complex128) * s.conj(), axis=-1)

    b = AH(weight * y_demod)
    x = x0.astype(np.complex128).copy()
    # Precompute IRLS edge weights from current x
    delta = 0.015
    wx = 1.0 / np.sqrt(np.abs(x[:, 1:] - x[:, :-1]) ** 2 + delta * delta)
    wy = 1.0 / np.sqrt(np.abs(x[1:, :] - x[:-1, :]) ** 2 + delta * delta)
    air_w = lam_air * air_mask.astype(np.float64)

    def apply_reg(v):
        out = air_w * v + 1e-5 * v
        dx = v[:, 1:] - v[:, :-1]
        out[:, :-1] -= lam_tv * wx * dx
        out[:, 1:] += lam_tv * wx * dx
        dy = v[1:, :] - v[:-1, :]
        out[:-1, :] -= lam_tv * wy * dy
        out[1:, :] += lam_tv * wy * dy
        return out

    r = b - (AH(weight * A(x)) + apply_reg(x))
    p = r.copy()
    rsold = float(np.vdot(r, r).real)
    for _ in range(n_iter):
        if rsold < 1e-16:
            break
        Ap = AH(weight * A(p)) + apply_reg(p)
        pAp = float(np.vdot(p, Ap).real)
        if pAp <= 1e-18:
            break
        alpha = rsold / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = float(np.vdot(r, r).real)
        p = r + (rsnew / max(rsold, 1e-30)) * p
        rsold = rsnew
    x[air_mask] = 0.0
    return x.astype(np.complex64)


class Prior:
    def __init__(self, scan):
        self.scan = scan

    def estimate(self, image, k, band, sigma, step, stage, correct):
        e = self.scan['echo']
        sh = self.scan['shared']
        if 'P' in sh and stage == 0 and (not correct) and step in (2, 6, 11, 16, 20, 23, 24):
            frames = self.scan['frames']
            rms_mag = np.sqrt(np.mean(np.abs(frames) ** 2, axis=0))
            air_mask = (rms_mag < 0.022) if step >= 11 else np.zeros(image.shape, dtype=bool)
            y = self.scan['y'].astype(np.complex128)
            shot = self.scan['shot']
            noise = self.scan['noise']
            sens = self.scan['sens']
            basis = sh['basis']
            p = sh['P'][e]
            active = shot >= 0
            ang = np.einsum('ij,ij->i', basis[active], p[shot[active]])
            y_dem = np.zeros_like(y)
            y_dem[active] = y[active] * np.exp(-1j * ang)[:, None]
            inlier = sh['inlier'][e]
            inv_v = 1.0 / (noise ** 2)
            wgt = inlier.astype(np.float64) * (inv_v / np.mean(inv_v))[None, None, :]
            n_it = 26 if step in (2, 6, 24) else 16
            sol = _cg_sense_edge_air(y_dem, wgt, sens, image, air_mask, n_iter=n_it)
            sh['sense_sol'][e] = sol
            return sol
        if 'sense_sol' in sh and e in sh['sense_sol'] and step >= 22:
            return sh['sense_sol'][e].copy()
        return np.asarray(image, dtype=np.complex64)
