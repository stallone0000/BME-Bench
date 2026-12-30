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
def _cg_sense_single(y_demod, weight, sens, x0, n_iter=18, lam=1e-4):
    s = sens.astype(np.complex128)
    def A(x):
        return fft2c((x[:, :, None] * s).astype(np.complex64)).astype(np.complex128)
    def AH(k):
        return np.sum(ifft2c(k.astype(np.complex64)).astype(np.complex128) * s.conj(), axis=-1)

    b = AH(weight * y_demod)
    x = x0.astype(np.complex128).copy()
    r = b - (AH(weight * A(x)) + lam * x)
    p = r.copy()
    rsold = float(np.vdot(r, r).real)
    for _ in range(n_iter):
        if rsold < 1e-16:
            break
        Ap = AH(weight * A(p)) + lam * p
        pAp = float(np.vdot(p, Ap).real)
        if pAp <= 1e-18:
            break
        alpha = rsold / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = float(np.vdot(r, r).real)
        p = r + (rsnew / max(rsold, 1e-30)) * p
        rsold = rsnew
    return x.astype(np.complex64)


class Prior:
    def __init__(self, scan):
        self.scan = scan

    def estimate(self, image, k, band, sigma, step, stage, correct):
        e = self.scan['echo']
        sh = self.scan['shared']
        # Run inverse-variance weighted per-echo CG-SENSE at periodic steps using current shot P and outlier mask
        if 'P' in sh and stage == 0 and (not correct) and step in (2, 6, 11, 16, 20, 23, 24):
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
            n_it = 24 if step in (2, 6, 24) else 14
            sol = _cg_sense_single(y_dem, wgt, sens, image, n_iter=n_it, lam=5e-5)
            sh['sense_sol'][e] = sol
            return sol
        if 'sense_sol' in sh and e in sh['sense_sol'] and step >= 22:
            return sh['sense_sol'][e].copy()
        return np.asarray(image, dtype=np.complex64)
