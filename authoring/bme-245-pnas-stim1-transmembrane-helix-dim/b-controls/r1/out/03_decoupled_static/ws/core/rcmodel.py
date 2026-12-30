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
"""Control 03: Decoupled estimator (robust short-run for mu without U release; smooth logit for p with L)."""
from scipy.sparse import csr_matrix, bmat, diags
from scipy.sparse.linalg import spsolve
from scipy.special import logit, gammaln, gammainc
from scipy.optimize import minimize


def _grid_lap(H, W):
    n = H * W
    g_i, g_j = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    idx = (g_i * W + g_j).ravel()
    r, c, v = [], [], []
    diag = np.zeros(n)
    if H > 1:
        a = (g_i[:-1] * W + g_j[:-1]).ravel()
        b = (g_i[1:] * W + g_j[1:]).ravel()
        r.extend([a, b]); c.extend([b, a]); v.extend([-np.ones_like(a), -np.ones_like(a)])
        np.add.at(diag, a, 1.0); np.add.at(diag, b, 1.0)
    b = (g_i * W + (g_j + 1) % W).ravel()
    r.extend([idx, b]); c.extend([b, idx]); v.extend([-np.ones_like(idx), -np.ones_like(idx)])
    np.add.at(diag, idx, 1.0); np.add.at(diag, b, 1.0)
    r.append(idx); c.append(idx); v.append(diag)
    return csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n, n))


class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        n_sites = n * m
        n_int = (n - 2) * m
        # 1. Estimate Ft = F + U from short runs WITHOUT releasing U
        n_rad = (n - 1) * m
        n_edges = n_rad + n_sites
        ii, jj = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
        src_l, dst_l, eid_l, t_l, c_l = [], [], [], [], []
        m0 = exposure[1:, :] > 0
        src_l.append(ii[1:, :][m0] * m + jj[1:, :][m0])
        dst_l.append((ii[1:, :][m0] - 1) * m + jj[1:, :][m0])
        eid_l.append((ii[1:, :][m0] - 1) * m + jj[1:, :][m0])
        t_l.append(exposure[1:, :][m0]); c_l.append(counts[1:, :, 0][m0])
        m1 = exposure[:-1, :] > 0
        src_l.append(ii[:-1, :][m1] * m + jj[:-1, :][m1])
        dst_l.append((ii[:-1, :][m1] + 1) * m + jj[:-1, :][m1])
        eid_l.append(ii[:-1, :][m1] * m + jj[:-1, :][m1])
        t_l.append(exposure[:-1, :][m1]); c_l.append(counts[:-1, :, 1][m1])
        m2 = exposure > 0
        j2 = (jj[m2] - 1) % m
        src_l.append(ii[m2] * m + jj[m2]); dst_l.append(ii[m2] * m + j2)
        eid_l.append(n_rad + ii[m2] * m + j2); t_l.append(exposure[m2]); c_l.append(counts[:, :, 2][m2])
        m3 = exposure > 0
        j3 = (jj[m3] + 1) % m
        src_l.append(ii[m3] * m + jj[m3]); dst_l.append(ii[m3] * m + j3)
        eid_l.append(n_rad + ii[m3] * m + jj[m3]); t_l.append(exposure[m3]); c_l.append(counts[:, :, 3][m3])
        src = np.concatenate(src_l); dst = np.concatenate(dst_l); eid = np.concatenate(eid_l)
        t_obs = np.concatenate(t_l); c_obs = np.concatenate(c_l).astype(float); log_t = np.log(t_obs)
        L_F = _grid_lap(n, m)
        L_reg = bmat([[0.5 * (L_F @ L_F) + 0.05 * L_F + diags([1e-4]*n_sites), None, None],
                      [None, 3.0 * _grid_lap(n-1, m), None],
                      [None, None, 3.0 * _grid_lap(n, m)]], format="csr")
        obs_idx = np.arange(len(src))
        X_obs = csr_matrix((np.concatenate([np.full(len(src), 0.5), np.full(len(src), -0.5), np.ones(len(src))]),
                            (np.concatenate([obs_idx, obs_idx, obs_idx]),
                             np.concatenate([src, dst, n_sites + eid]))), shape=(len(src), n_sites + n_edges))
        X_T = X_obs.T.tocsr()
        theta = np.zeros(n_sites + n_edges)
        theta[n_sites:] = np.log(max(np.median((c_obs + 0.5) / t_obs), 0.05))
        for _ in range(4):
            eta = log_t + X_obs @ theta
            lam = np.exp(np.clip(eta, -12, 12))
            step = spsolve(X_T @ diags(lam) @ X_obs + L_reg, -(X_T @ (lam - c_obs) + L_reg @ theta))
            theta += np.clip(step, -2.0, 2.0)
            theta[:n_sites] -= theta[:n_sites].mean()
        Ft = theta[:n_sites].reshape(n, m)
        mu = np.exp(-(Ft[1:-1] - Ft[1:-1].min()))
        mu /= mu.sum()

        # 2. Decoupled smooth logit fit to shooting pairs (ignoring PDE coupling)
        ids = trainset.descriptors[:, 0].astype(int) - m
        self.visits = np.bincount(ids, minlength=n_int)
        y = trainset.shot_results[:, 1].astype(int)
        n0 = np.bincount(ids[y == 0], minlength=n_int).astype(float)
        n1 = np.bincount(ids[y == 1], minlength=n_int).astype(float)
        n2 = np.bincount(ids[y == 2], minlength=n_int).astype(float)
        ntot = n0 + n1 + n2
        L_int = _grid_lap(n - 2, m)
        x = np.linspace(-1, 1, n)[1:-1, None]
        phi = (2 * np.pi * np.arange(m) / m)[None, :]
        X_i = np.broadcast_to(x, (n - 2, m)).ravel()
        P_i = np.broadcast_to(phi, (n - 2, m)).ravel()
        B_L = np.column_stack([np.ones(n_int), X_i, np.cos(P_i), np.sin(P_i)])

        z = 2.0 * X_i.copy()
        l_coef = np.zeros(4)
        for _ in range(8):
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -12, 12)))
            L_val = B_L @ l_coef
            eL = np.exp(np.clip(L_val, -10, 10))
            q0 = (1 - p) ** 2; q1 = 2 * eL * p * (1 - p); q2 = p ** 2
            Z = q0 + q1 + q2
            a = (q1 + 2 * q2) / Z
            h = q1 / Z
            # Gradient w.r.t. z: n_B - ntot * a
            nB = n1 + 2 * n2
            gz = -(nB - ntot * a) + 3.0 * (L_int @ z)
            hz = np.maximum(ntot * (2 * a - h - a * a), 1e-6)
            z -= np.clip(spsolve(diags(hz) + 3.0 * L_int, gz), -2.0, 2.0)
            gl = -(B_L.T @ (n1 - ntot * h)) + 0.5 * l_coef
            hl = B_L.T @ ((ntot * h * (1 - h))[:, None] * B_L) + 0.5 * np.eye(4)
            l_coef -= np.clip(np.linalg.solve(hl, gl), -1.0, 1.0)
        self.logits = np.zeros(n_sites)
        self.logits[m:-m] = np.clip(z, -10.0, 10.0)
        return mu

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
