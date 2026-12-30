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
"""Control 04: Strong competent baseline — full grid-based nonlinear release inference
(NO spectral truncation!) + exact Pareto stock-capped planner, using standard quasi-Poisson
(ignoring per-edge degraded capture mixture) for short runs."""
from scipy.sparse import csr_matrix, bmat, diags
from scipy.sparse.linalg import spsolve
from scipy.special import logit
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


def _solve_committor(F, D_rad, D_lat):
    N, M = F.shape
    Fs = F - F.mean()
    w_rad = D_rad * np.exp(-0.5 * (Fs[:-1, :] + Fs[1:, :]))
    w_lat = D_lat * np.exp(-0.5 * (Fs + np.roll(Fs, -1, axis=1)))
    n_int = (N - 2) * M
    ii, jj = np.meshgrid(np.arange(N - 2), np.arange(M), indexing="ij")
    idx = (ii * M + jj).ravel()
    w_up = w_rad[:-1].ravel(); w_dn = w_rad[1:].ravel()
    w_rt = w_lat[1:-1].ravel(); w_lt = np.roll(w_lat[1:-1], 1, axis=1).ravel()
    mask_up = (ii > 0).ravel(); mask_dn = (ii < N - 3).ravel(); mask_b = (ii == N - 3).ravel()
    idx_rt = ii.ravel() * M + ((jj + 1) % M).ravel()
    idx_lt = ii.ravel() * M + ((jj - 1) % M).ravel()
    rows = np.concatenate([idx, idx[mask_up], idx[mask_dn], idx, idx])
    cols = np.concatenate([idx, idx[mask_up] - M, idx[mask_dn] + M, idx_rt, idx_lt])
    vals = np.concatenate([w_up + w_dn + w_rt + w_lt, -w_up[mask_up], -w_dn[mask_dn], -w_rt, -w_lt])
    A = csr_matrix((vals, (rows, cols)), shape=(n_int, n_int))
    rhs = np.zeros(n_int); rhs[idx[mask_b]] = w_dn[mask_b]
    p_int = np.clip(spsolve(A, rhs), 1e-12, 1.0 - 1e-12)
    return p_int.reshape(N - 2, M)


class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        N, M = exposure.shape
        n_sites = N * M
        n_rad = (N - 1) * M
        n_edges = n_rad + n_sites
        n_int = (N - 2) * M

        ii, jj = np.meshgrid(np.arange(N), np.arange(M), indexing="ij")
        src_l, dst_l, eid_l, t_l, c_l = [], [], [], [], []
        m0 = exposure[1:, :] > 0
        src_l.append(ii[1:, :][m0] * M + jj[1:, :][m0])
        dst_l.append((ii[1:, :][m0] - 1) * M + jj[1:, :][m0])
        eid_l.append((ii[1:, :][m0] - 1) * M + jj[1:, :][m0])
        t_l.append(exposure[1:, :][m0]); c_l.append(counts[1:, :, 0][m0])
        m1 = exposure[:-1, :] > 0
        src_l.append(ii[:-1, :][m1] * M + jj[:-1, :][m1])
        dst_l.append((ii[:-1, :][m1] + 1) * M + jj[:-1, :][m1])
        eid_l.append(ii[:-1, :][m1] * M + jj[:-1, :][m1])
        t_l.append(exposure[:-1, :][m1]); c_l.append(counts[:-1, :, 1][m1])
        m2 = exposure > 0
        j2 = (jj[m2] - 1) % M
        src_l.append(ii[m2] * M + jj[m2]); dst_l.append(ii[m2] * M + j2)
        eid_l.append(n_rad + ii[m2] * M + j2); t_l.append(exposure[m2]); c_l.append(counts[:, :, 2][m2])
        m3 = exposure > 0
        j3 = (jj[m3] + 1) % M
        src_l.append(ii[m3] * M + jj[m3]); dst_l.append(ii[m3] * M + j3)
        eid_l.append(n_rad + ii[m3] * M + jj[m3]); t_l.append(exposure[m3]); c_l.append(counts[:, :, 3][m3])
        src = np.concatenate(src_l); dst = np.concatenate(dst_l); eid = np.concatenate(eid_l)
        t_obs = np.concatenate(t_l); c_obs = np.concatenate(c_l).astype(float); log_t = np.log(t_obs)

        # Standard quasi-Poisson short-run fit (NO mixture outlier modeling!)
        L_F = _grid_lap(N, M)
        L_reg = bmat([[0.6 * (L_F @ L_F) + 0.02 * L_F + diags([1e-4]*n_sites), None, None],
                      [None, 3.5 * _grid_lap(N - 1, M), None],
                      [None, None, 3.5 * _grid_lap(N, M)]], format="csr")
        obs_idx = np.arange(len(src))
        X_obs = csr_matrix((np.concatenate([np.full(len(src), 0.5), np.full(len(src), -0.5), np.ones(len(src))]),
                            (np.concatenate([obs_idx, obs_idx, obs_idx]),
                             np.concatenate([src, dst, n_sites + eid]))), shape=(len(src), n_sites + n_edges))
        X_T = X_obs.T.tocsr()
        theta = np.zeros(n_sites + n_edges)
        theta[n_sites:] = np.log(max(np.median((c_obs + 0.5) / t_obs), 0.05))
        for _ in range(7):
            eta = log_t + X_obs @ theta
            lam = np.exp(np.clip(eta, -15, 15))
            grad = X_T @ ((lam - c_obs) / 3.0) + L_reg @ theta
            H = X_T @ diags(lam / 3.0) @ X_obs + L_reg
            step = spsolve(H, -grad)
            theta += np.clip(step, -2.0, 2.0)
            theta[:n_sites] -= theta[:n_sites].mean()

        Ft = theta[:n_sites].reshape(N, M); Ft -= Ft.mean()
        D_rad = np.exp(theta[n_sites:n_sites + n_rad]).reshape(N - 1, M)
        D_lat = np.exp(theta[n_sites + n_rad:]).reshape(N, M)

        # Exact coupled release inference for U and L via adjoint
        x = np.linspace(-1.0, 1.0, N)[:, None]
        phi = (2.0 * np.pi * np.arange(M) / M)[None, :]
        X = np.broadcast_to(x, (N, M)); PHI = np.broadcast_to(phi, (N, M))
        B_U = np.stack([X, X * X, X * np.cos(PHI), X * np.sin(PHI)], axis=-1)
        B_U_rad = 0.5 * (B_U[:-1] + B_U[1:])
        B_U_lat = 0.5 * (B_U + np.roll(B_U, -1, axis=1))
        Xi = X[1:-1]; PHIi = PHI[1:-1]
        B_L = np.stack([np.ones_like(Xi), Xi, np.cos(PHIi), np.sin(PHIi)], axis=-1).reshape(n_int, 4)

        ids = trainset.descriptors[:, 0].astype(int) - M
        self.visits = np.bincount(ids, minlength=n_int)
        y = trainset.shot_results[:, 1].astype(int)
        n0 = np.bincount(ids[y == 0], minlength=n_int).astype(float)
        n1 = np.bincount(ids[y == 1], minlength=n_int).astype(float)
        n2 = np.bincount(ids[y == 2], minlength=n_int).astype(float)
        ntot = n0 + n1 + n2

        ii_g, jj_g = np.meshgrid(np.arange(N - 2), np.arange(M), indexing="ij")
        idx = (ii_g * M + jj_g).ravel()
        mask_up = (ii_g > 0).ravel(); mask_dn = (ii_g < N - 3).ravel(); mask_b = (ii_g == N - 3).ravel()
        idx_rt = ii_g.ravel() * M + ((jj_g + 1) % M).ravel()
        idx_lt = ii_g.ravel() * M + ((jj_g - 1) % M).ravel()
        rows = np.concatenate([idx, idx[mask_up], idx[mask_dn], idx, idx])
        cols = np.concatenate([idx, idx[mask_up] - M, idx[mask_dn] + M, idx_rt, idx_lt])

        def nll_and_grad(params):
            u_c = params[:4]; l_c = params[4:]
            F = Ft - np.tensordot(B_U, u_c, axes=([-1], [0]))
            Fs = F - F.mean()
            w_rad = D_rad * np.exp(-0.5 * (Fs[:-1] + Fs[1:]))
            w_lat = D_lat * np.exp(-0.5 * (Fs + np.roll(Fs, -1, axis=1)))
            w_up = w_rad[:-1].ravel(); w_dn = w_rad[1:].ravel()
            w_rt = w_lat[1:-1].ravel(); w_lt = np.roll(w_lat[1:-1], 1, axis=1).ravel()
            vals = np.concatenate([w_up + w_dn + w_rt + w_lt, -w_up[mask_up], -w_dn[mask_dn], -w_rt, -w_lt])
            A = csr_matrix((vals, (rows, cols)), shape=(n_int, n_int))
            rhs = np.zeros(n_int); rhs[idx[mask_b]] = w_dn[mask_b]
            p_int = np.clip(spsolve(A, rhs), 1e-12, 1.0 - 1e-12)
            L_v = B_L @ l_c
            eL = np.exp(np.clip(L_v, -20, 20))
            q0 = (1 - p_int) ** 2; q1 = 2 * eL * p_int * (1 - p_int); q2 = p_int ** 2
            Z = q0 + q1 + q2
            nll = -np.sum(n0 * np.log(q0) + n1 * np.log(q1) + n2 * np.log(q2) - ntot * np.log(Z))
            g_l = B_L.T @ (-(n1 - ntot * (q1 / Z)))
            dZ_dp = -2 * (1 - p_int) + 2 * eL * (1 - 2 * p_int) + 2 * p_int
            d_p = -(n0 * (-2 / (1 - p_int)) + n1 * (1 / p_int - 1 / (1 - p_int)) + n2 * (2 / p_int) - ntot * (dZ_dp / Z))
            lam_adj = spsolve(A, d_p)
            p_full = np.zeros((N, M)); p_full[1:-1] = p_int.reshape(N - 2, M); p_full[-1] = 1.0
            lam_full = np.zeros((N, M)); lam_full[1:-1] = lam_adj.reshape(N - 2, M)
            d_wr = -(lam_full[:-1] - lam_full[1:]) * (p_full[:-1] - p_full[1:])
            d_wl = -(lam_full - np.roll(lam_full, -1, axis=1)) * (p_full - np.roll(p_full, -1, axis=1))
            g_u = np.einsum("ij,ijk->k", d_wr * w_rad, B_U_rad) + np.einsum("ij,ijk->k", d_wl * w_lat, B_U_lat)
            return float(nll), np.concatenate([g_u, g_l])

        bounds = [(-1.5, 1.5)] * 4 + [(-1.8, 1.8)] * 4
        res = minimize(nll_and_grad, np.zeros(8), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
        F_hat = Ft - np.tensordot(B_U, res.x[:4], axes=([-1], [0]))
        p_hat = _solve_committor(F_hat, D_rad, D_lat)
        self.logits = np.zeros(n_sites)
        self.logits[M:-M] = logit(np.clip(p_hat.ravel(), 1e-10, 1.0 - 1e-10))
        mu = np.exp(-(F_hat[1:-1] - F_hat[1:-1].min()))
        mu /= mu.sum()
        return mu

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
