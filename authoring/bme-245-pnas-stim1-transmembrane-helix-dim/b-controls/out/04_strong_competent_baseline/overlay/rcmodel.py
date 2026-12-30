"""
Modified array-only edition, 2026-12-30.

this library is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

this library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this library. If not, see <https://www.gnu.org/licenses/>.
"""
import logging
import numpy as np
from abc import ABC, abstractmethod
logger = logging.getLogger(__name__)


class RCModel(ABC):
    # have it here, such that we can get it without instantiating
    # scale z_sel to [0., z_sel_scale] for multinomial predictions
    z_sel_scale = 25
    # minimum number of SPs in training set for EE factor calculation
    min_points_ee_factor = 10

    def __init__(self, states, descriptor_transform=None, n_out=None):
        """I am an `abc.ABC` and can not be initialized."""
        self.states = states
        self._n_out = n_out
        self.descriptor_transform = descriptor_transform
        # list of expected committment probabilities,
        # should be in the same order as the trainset
        # will be added when selecting a shooting point
        self.expected_p = []

    @property
    def n_out(self):
        """Return the number of model outputs, i.e. states."""
        # need to know if we use binomial or multinomial
        if self._n_out is not None:
            return self._n_out

        n_states = len(self.states)
        self._n_out = n_states if n_states > 2 else 1
        return self._n_out

    @abstractmethod
    def _log_prob(self, descriptors, batch_size):
        # returns the unnormalized log probabilities for given descriptors
        # descriptors is a numpy array with shape (n_points, n_descriptors)
        # the output is expected to be an array of shape (n_points, n_out)
        raise NotImplementedError

    def _apply_descriptor_transform(self, descriptors):
        # apply descriptor_transform if wanted and defined
        # returns either unaltered descriptors or transformed descriptors
        if self.descriptor_transform is not None:
            descriptors = self.descriptor_transform(descriptors)
        return descriptors

    def log_prob(self, descriptors, use_transform=True, batch_size=None):
        """
        Return the unnormalized log probabilities for given descriptors.

        For n_out=1 only the log probability to reach state B is returned.
        If batch_size is None we will try to get a default value from the
        models training parameters.
        """
        # if self.descriptor_transform is defined we use it before prediction
        # otherwise we just apply the model to descriptors
        if use_transform:
            descriptors = self._apply_descriptor_transform(descriptors)
        return self._log_prob(descriptors, batch_size=batch_size)

    def q(self, descriptors, use_transform=True, batch_size=None):
        """
        Return the reaction coordinate value(s) for given descriptors.

        For n_out=1 the RC towards state B is returned,
        otherwise the RC towards the state is returned for each state.
        If batch_size is None we will try to get a default value from the
        models training parameters.
        """
        if self.n_out == 1:
            return self.log_prob(descriptors,
                                 use_transform=use_transform,
                                 batch_size=batch_size,
                                 )

    def __call__(self, descriptors, use_transform=True, batch_size=None):
        """
        Return the commitment probability/probabilities.

        Returns p_B if n_out=1,
        otherwise the committment probabilities towards the states.
        If batch_size is None we will try to get a default value from the
        models training parameters.
        """
        log_prob = self.log_prob(descriptors,
                                 use_transform=use_transform,
                                 batch_size=batch_size)
        if self.n_out == 1:
            return self._p_binom(log_prob)
        raise ValueError("binary only")

    def _p_binom(self, log_prob):
        return 1/(1 + np.exp(-log_prob))

    def z_sel(self, descriptors, use_transform=True, batch_size=None):
        """
        Return the value of the selection coordinate z_sel.

        It is zero at the most optimal point conceivable.
        For n_out = 1 this is simply the unnormalized log probability.
        If batch_size is None we will try to get a default value from the
        models training parameters.
        """
        if self.n_out == 1:
            return self.q(descriptors,
                          use_transform=use_transform,
                          batch_size=batch_size,
                          )[:, 0]  # make z_sel 1d!
        raise ValueError("binary only")


# === EXTENSION ===

from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize

_PAT = {}

def _get_pat(n, m):
    key = (n, m)
    if key not in _PAT:
        r_idx, c_idx = [], []
        for i in range(1, n - 1):
            for j in range(m):
                idx = (i - 1) * m + j
                jm = (j - 1) % m
                jp = (j + 1) % m
                r_idx.append(idx); c_idx.append(idx)
                if i > 1: r_idx.append(idx); c_idx.append((i - 2) * m + j)
                if i < n - 2: r_idx.append(idx); c_idx.append(i * m + j)
                r_idx.append(idx); c_idx.append((i - 1) * m + jm)
                r_idx.append(idx); c_idx.append((i - 1) * m + jp)
        _PAT[key] = (np.asarray(r_idx, dtype=np.int32), np.asarray(c_idx, dtype=np.int32))
    return _PAT[key]

def _build_lap(F, Dr, Dp):
    n, m = F.shape
    n_int = (n - 2) * m
    r_idx, c_idx = _get_pat(n, m)
    c_r = Dr * np.exp(-0.5 * (F[:-1, :] + F[1:, :]))
    c_p = Dp * np.exp(-0.5 * (F + np.roll(F, -1, axis=1)))
    vals = []
    b = np.zeros(n_int, dtype=np.float64)
    for i in range(1, n - 1):
        for j in range(m):
            idx = (i - 1) * m + j
            jm = (j - 1) % m
            cu, cd = c_r[i - 1, j], c_r[i, j]
            cl, cr = c_p[i, jm], c_p[i, j]
            vals.append(cu + cd + cl + cr)
            if i > 1: vals.append(-cu)
            if i < n - 2: vals.append(-cd)
            else: b[idx] = cd
            vals.append(-cl); vals.append(-cr)
    A = csr_matrix((np.asarray(vals, dtype=np.float64), (r_idx, c_idx)), shape=(n_int, n_int))
    return A, b, c_r, c_p

def _solve_ctmc(F, Dr, Dp):
    n, m = F.shape
    A, b, _, _ = _build_lap(F, Dr, Dp)
    p = np.clip(spsolve(A, b), 1e-12, 1.0 - 1e-12).reshape(n - 2, m)
    F_int = F[1:-1]
    pi = np.exp(-(F_int - F_int.min()))
    pi /= pi.sum()
    return p, pi

class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        n_int = (n - 2) * m
        ids = trainset.descriptors[:, 0].astype(int)
        nA = np.zeros(n_int, dtype=np.float64)
        nB = np.zeros(n_int, dtype=np.float64)
        np.add.at(nA, ids - m, trainset.shot_results[:, 0])
        np.add.at(nB, ids - m, trainset.shot_results[:, 1])

        # Stage 1: Competent anisotropic regularized reversible CTMC on local counts + exposure
        def unpack(x):
            F = x[:n*m].reshape(n, m); F = F - F.mean()
            lDr = x[n*m:n*m+(n-1)*m].reshape(n-1, m)
            lDp = x[n*m+(n-1)*m:].reshape(n, m)
            return F, lDr, lDp

        def loss_grad(x):
            F, lDr, lDp = unpack(x)
            dF_r = F[1:, :] - F[:-1, :]
            lk_up = lDr + 0.5 * dF_r; lk_dn = lDr - 0.5 * dF_r
            mu_up = exposure[1:, :] * np.exp(np.clip(lk_up, -20, 20))
            mu_dn = exposure[:-1, :] * np.exp(np.clip(lk_dn, -20, 20))
            Fp = np.roll(F, -1, axis=1); dF_p = F - Fp
            lk_rt = lDp + 0.5 * dF_p; lk_lt = lDp - 0.5 * dF_p
            mu_rt = exposure * np.exp(np.clip(lk_rt, -20, 20))
            mu_lt = np.roll(exposure, -1, axis=1) * np.exp(np.clip(lk_lt, -20, 20))
            c_up, c_dn = counts[1:, :, 0], counts[:-1, :, 1]
            c_rt, c_lt = counts[:, :, 3], np.roll(counts[:, :, 2], -1, axis=1)
            nll = (np.sum(mu_up - c_up * lk_up) + np.sum(mu_dn - c_dn * lk_dn)
                   + np.sum(mu_rt - c_rt * lk_rt) + np.sum(mu_lt - c_lt * lk_lt))
            g_up, g_dn = mu_up - c_up, mu_dn - c_dn
            g_rt, g_lt = mu_rt - c_rt, mu_lt - c_lt
            gF = np.zeros_like(F)
            gF[1:, :] += 0.5 * (g_up - g_dn); gF[:-1, :] -= 0.5 * (g_up - g_dn)
            gF += 0.5 * (g_rt - g_lt); gF -= 0.5 * np.roll(g_rt - g_lt, 1, axis=1)
            glDr = g_up + g_dn; glDp = g_rt + g_lt
            lamF, lamD = 1.5, 4.0
            d2r = np.diff(F, 2, axis=0)
            d2p = np.roll(F, -1, 1) - 2*F + np.roll(F, 1, 1)
            d11 = (np.roll(F[1:, :], -1, 1) - F[1:, :]) - (np.roll(F[:-1, :], -1, 1) - F[:-1, :])
            regF = 0.5 * lamF * (np.sum(d2r**2) + np.sum(d2p**2) + 2.0 * np.sum(d11**2))
            gF[:-2, :] += lamF * d2r; gF[1:-1, :] -= 2*lamF * d2r; gF[2:, :] += lamF * d2r
            gF += lamF * (np.roll(d2p, 1, 1) - 2*d2p + np.roll(d2p, -1, 1))
            gd11 = 2.0 * lamF * d11
            gF[1:, :] += np.roll(gd11, 1, 1) - gd11; gF[:-1, :] -= np.roll(gd11, 1, 1) - gd11
            dr_r = np.diff(lDr, 1, axis=0); dr_p = np.roll(lDr, -1, 1) - lDr
            dp_r = np.diff(lDp, 1, axis=0); dp_p = np.roll(lDp, -1, 1) - lDp
            regD = 0.5 * lamD * (np.sum(dr_r**2) + np.sum(dr_p**2) + np.sum(dp_r**2) + np.sum(dp_p**2))
            glDr[:-1, :] -= lamD * dr_r; glDr[1:, :] += lamD * dr_r
            glDr += lamD * (2*lDr - np.roll(lDr, 1, 1) - np.roll(lDr, -1, 1))
            glDp[:-1, :] -= lamD * dp_r; glDp[1:, :] += lamD * dp_r
            glDp += lamD * (2*lDp - np.roll(lDp, 1, 1) - np.roll(lDp, -1, 1))
            gF -= gF.mean()
            return nll + regF + regD, np.concatenate([gF.ravel(), glDr.ravel(), glDp.ravel()])

        x0 = np.zeros(n*m + (n-1)*m + n*m)
        res = minimize(loss_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 250})
        F, lDr, lDp = unpack(res.x)
        p_ctmc, pi = _solve_ctmc(F, np.exp(lDr), np.exp(lDp))
        z0 = np.log(p_ctmc / (1.0 - p_ctmc))

        # Stage 2: Smooth post-hoc logit residual fitted to shooting pairs (decoupled from CTMC F, D!)
        def res_loss(dz_flat):
            dz = dz_flat.reshape(n - 2, m)
            z = np.clip(z0 + dz, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            p_flat = p.ravel()
            # Stable logistic NLL
            nll = np.sum((nA + nB) * np.logaddexp(0.0, z.ravel()) - nB * z.ravel())
            g = ((nA + nB) * p_flat - nB).reshape(n - 2, m)
            # Smoothness + L2 anchor to z0
            lam_s = 12.0
            lam_0 = 2.0
            dr = np.diff(dz, 1, axis=0)
            dp = np.roll(dz, -1, 1) - dz
            reg = 0.5 * lam_s * (np.sum(dr**2) + np.sum(dp**2)) + 0.5 * lam_0 * np.sum(dz**2)
            g[:-1, :] -= lam_s * dr; g[1:, :] += lam_s * dr
            g += lam_s * (2*dz - np.roll(dz, 1, 1) - np.roll(dz, -1, 1)) + lam_0 * dz
            return nll + reg, g.ravel()

        r2 = minimize(res_loss, np.zeros(n_int), jac=True, method="L-BFGS-B", options={"maxiter": 120})
        z_final = z0 + r2.x.reshape(n - 2, m)
        self.logits = np.zeros(n*m, dtype=np.float64)
        self.logits[m:-m] = z_final.ravel()
        return pi

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
