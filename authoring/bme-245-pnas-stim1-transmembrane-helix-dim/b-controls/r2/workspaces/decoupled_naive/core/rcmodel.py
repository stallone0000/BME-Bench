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

from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import logit

class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        n_sites = n * m
        n_int = (n - 2) * m
        # Plain short-run log-ratio Laplacian (ignores U and degraded capture)
        c_dn = counts[:-1, :, 1].astype(float) + 0.5
        c_up = counts[1:, :, 0].astype(float) + 0.5
        t0 = exposure[:-1, :] + 1.0
        t1 = exposure[1:, :] + 1.0
        dr = np.log((c_dn / t0) / (c_up / t1))

        c_rt = counts[:, :, 3].astype(float) + 0.5
        c_lt = np.roll(counts[:, :, 2], -1, axis=1).astype(float) + 0.5
        tc0 = exposure + 1.0
        tc1 = np.roll(exposure, -1, axis=1) + 1.0
        dc = np.log((c_rt / tc0) / (c_lt / tc1))

        idx = np.arange(n_sites).reshape(n, m)
        ur, vr = idx[:-1].ravel(), idx[1:].ravel()
        uc, vc = idx.ravel(), np.roll(idx, -1, axis=1).ravel()
        ones_r = np.ones(len(ur)); ones_c = np.ones(len(uc))
        rows = np.concatenate([ur, vr, ur, vr, uc, vc, uc, vc, [0]])
        cols = np.concatenate([ur, vr, vr, ur, uc, vc, vc, uc, [0]])
        vals = np.concatenate([ones_r, ones_r, -ones_r, -ones_r, ones_c, ones_c, -ones_c, -ones_c, [1.0]])
        L = csc_matrix((vals, (rows, cols)), shape=(n_sites, n_sites))
        rhs = np.zeros(n_sites)
        np.add.at(rhs, ur, dr.ravel()); np.add.at(rhs, vr, -dr.ravel())
        np.add.at(rhs, uc, dc.ravel()); np.add.at(rhs, vc, -dc.ravel())
        F = spsolve(L, rhs).reshape(n, m)
        F -= F.mean()
        mu = np.exp(-F[1:-1]); mu /= mu.sum()

        # Decoupled smoothed empirical shooting committor (ignores L and PDE)
        ids = trainset.descriptors[:, 0].astype(int) - m
        self.visits = np.bincount(ids, minlength=n_int)
        hits = np.bincount(ids, weights=trainset.shot_results[:, 1], minlength=n_int)
        # Laplacian-smoothed empirical rate with Dirichlet boundary 0/1
        ii, jj = np.meshgrid(np.arange(n - 2), np.arange(m), indexing='ij')
        ix = (ii * m + jj).ravel()
        mu_m = (ii > 0).ravel(); md_m = (ii < n - 3).ravel(); mb_m = (ii == n - 3).ravel()
        ilt = (ii * m + ((jj - 1) % m)).ravel(); irt = (ii * m + ((jj + 1) % m)).ravel()
        w_s = 12.0
        diag = 2.0 * self.visits + 4.0 * w_s
        r2 = np.concatenate([ix, ix[mu_m], ix[md_m], ix, ix])
        c2 = np.concatenate([ix, ix[mu_m] - m, ix[md_m] + m, ilt, irt])
        v2 = np.concatenate([diag, np.full(mu_m.sum(), -w_s), np.full(md_m.sum(), -w_s), np.full(n_int, -w_s), np.full(n_int, -w_s)])
        A2 = csc_matrix((v2, (r2, c2)), shape=(n_int, n_int))
        b2 = hits.copy()
        b2[ix[mb_m]] += w_s
        p = np.clip(spsolve(A2, b2), 1e-6, 1.0 - 1e-6)
        self.logits = np.pad(logit(p), m)
        return mu

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
