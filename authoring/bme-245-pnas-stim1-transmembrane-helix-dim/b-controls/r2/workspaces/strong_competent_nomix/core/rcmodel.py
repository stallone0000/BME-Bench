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

from threadpoolctl import threadpool_limits
from functools import lru_cache
from scipy.special import logit
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import solve
threadpool_limits(limits=1, user_api="blas")

USE_MIX = False
FIT_L = True

def _normal(a, b):
    return solve(a, b, assume_a='pos', check_finite=False)

def _modes(n, m, mobility=False):
    x = np.linspace(-1.0, 1.0, n)
    radial = np.linalg.qr(np.polynomial.legendre.legvander(x, n - 1))[0] * np.sqrt(n)
    phi = np.arange(m) * (2.0 * np.pi / m)
    cols = []
    for freq in range((m - 1) // 2 + 1):
        ang = [np.ones(m)] if freq == 0 else [np.sqrt(2.0) * np.cos(freq * phi), np.sqrt(2.0) * np.sin(freq * phi)]
        for deg in range(n):
            if mobility:
                rad = np.hypot(deg / 4.0, freq / 3.0)
                if rad > 1.0:
                    continue
                sc = 1.0 / (1.0 + (1.7 * rad) ** 6)
            elif freq == 0:
                if deg == 0:
                    continue
                sc = 0.5 / np.hypot(1.0, (deg / 5.0) ** 4)
                if deg == 1:
                    sc *= 0.6
            else:
                rad = np.hypot(deg / 8.0, freq / 5.0)
                if rad > 1.0:
                    continue
                amp = 0.5 if deg == 0 else 0.10
                sc = amp / (1.0 + (1.9 * rad) ** 6)
            for wv in ang:
                cols.append(sc * np.outer(radial[:, deg], wv).ravel())
    return np.column_stack(cols)

@lru_cache(None)
def _geom(n, m):
    k = np.arange(n * m).reshape(n, m)
    i = np.r_[k[:-1].ravel(), k.ravel()]
    j = np.r_[k[1:].ravel(), np.roll(k, -1, 1).ravel()]
    d = np.where(np.arange(len(i)) < (n - 1) * m, 1, 3)
    B = csr_matrix((np.tile([1.0, -1.0], len(i)), np.column_stack((i, j)).ravel(), 2 * np.arange(len(i) + 1)), shape=(len(i), n * m))
    r = (k.ravel() // m) / (n - 1.0)
    phi = (k.ravel() % m) * (2.0 * np.pi / m)
    H = _modes(n, m, False)
    V = _modes(n, m, True)
    x = 2.0 * r - 1.0
    arch = np.column_stack((np.ones(len(r)), x, np.cos(phi), np.sin(phi)))
    return i, j, d, B, H, V, x[:, None] * arch, arch[m:-m]

def _fit_short(F, V, t, i, j, a, b, d):
    k = F.shape[1]; h = V.shape[1]
    A = np.zeros((len(i), k + 2 * h))
    A[:, :k] = 0.5 * F
    ridge = np.ones(A.shape[1]); ridge[k:] = 7.0
    for axis, start in ((1, k), (3, k + h)):
        take = d == axis
        A[take, start:start + h] = V[i[take]]
        ridge[start] = 0.25
    en = A[:, :k]; df = A[:, k:]
    def both(v):
        dr = en @ v[:k]; cm = df @ v[k:]
        return np.concatenate((cm + dr, cm - dr))
    y = np.r_[a, b]; times = np.r_[t[i], t[j]]
    coef = np.zeros(len(ridge)); prior = np.diag(ridge)
    fracs = np.array([1.0, 0.075, 0.145, 0.215, 0.285])[:, None]
    logmix = np.log(np.array([0.90, 0.025, 0.025, 0.025, 0.025]))[:, None]
    off = logmix + y * np.log(fracs)
    for step in range(11):
        mean = times * np.exp(np.clip(both(coef), -10.0, 10.0))
        if USE_MIX and step >= 3:
            lw = off - fracs * mean
            w = np.exp(lw - lw.max(axis=0))
            mean *= (fracs * w).sum(axis=0) / w.sum(axis=0)
        fwd, rev = mean.reshape(2, -1)
        wt = A * np.sqrt(fwd + rev)[:, None]
        prec = wt.T @ wt + prior
        cr = en.T @ ((fwd - rev)[:, None] * df)
        prec[:k, k:] = cr; prec[k:, :k] = cr.T
        pos, neg = (y - mean).reshape(2, -1)
        sc = np.r_[en.T @ (pos - neg), df.T @ (pos + neg)]
        delta = _normal(prec, sc - coef * ridge)
        coef += delta / max(1.0, np.max(np.abs(both(delta))) / 1.5)
        if step >= 5 and np.max(np.abs(delta)) < 1e-4:
            break
    return coef, prec, A

def _harm(B, g, m, tangent=None):
    intr = B[:, m:-m]
    wt = intr.T.multiply(g)
    lu = splu((wt @ intr).tocsc())
    rhs = -np.asarray((wt @ B[:, -m:]).sum(axis=1)).ravel()
    q = lu.solve(rhs)
    if tangent is None:
        return q
    jump = B @ np.r_[np.zeros(m), q, np.ones(m)]
    J = lu.solve(-wt @ (jump[:, None] * tangent))
    return q, J

class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        i, j, d, B, H, V, U, W = _geom(n, m)
        bb, sc = np.split(cv.reshape(len(H), 77)[:, :74], 2, axis=1)
        X = np.column_stack((H, 0.15 * (sc - sc.mean(1, keepdims=True)), bb.mean(1), sc.mean(1)))
        k = X.shape[1]
        F = B @ np.column_stack((X, U))
        c = counts.reshape(-1, 4)
        center, prec, tangent = _fit_short(F, V, exposure.ravel(), i, j, c[i, d], c[j, d - 1], d)
        tangent[:, :k] = -0.5 * (X[i] + X[j])
        tangent[:, k:k + U.shape[1]] = 0.0
        ids = trainset.descriptors[:, 0].astype(int) - m
        self.visits = np.bincount(ids, minlength=len(W))
        b = trainset.shot_results[:, 1]
        hits = np.bincount(ids, weights=b, minlength=len(W))
        splits = np.bincount(ids, weights=(b == 1), minlength=len(W))
        beta = center.copy()
        eta = np.zeros(W.shape[1])
        pen = np.diag([0.5, 1.5, 2.0, 2.0])
        for _ in range(8):
            q, J = _harm(B, np.exp(tangent @ beta), m, tangent)
            v = np.maximum(q * (1.0 - q), 1e-12)
            J /= v[:, None]
            if FIT_L:
                sp = 2.0 * v * np.exp(W @ eta)
                z = 1.0 - 2.0 * v + sp
                h = sp / z
                a = h + 2.0 * q * q / z
                t = self.visits
                cr = J.T @ ((t * h * (1.0 - a))[:, None] * W)
                lhs = np.block([[prec + J.T @ ((t * (2.0 * a - h - a * a))[:, None] * J), cr],
                                [cr.T, pen + W.T @ ((t * h * (1.0 - h))[:, None] * W)]])
                rhs = np.r_[J.T @ (hits - t * a) - prec @ (beta - center), W.T @ (splits - t * h) - pen @ eta]
                step = _normal(lhs, rhs)
                nm = np.max(np.abs(step))
                step /= max(1.0, nm / 1.25)
                beta += step[:len(beta)]
                eta += step[len(beta):]
            else:
                # Standard binomial Fisher scoring (ignores archive split bias L)
                t = self.visits
                lhs = prec + J.T @ ((2.0 * t * v)[:, None] * J)
                rhs = J.T @ (hits - 2.0 * t * q) - prec @ (beta - center)
                step = _normal(lhs, rhs)
                nm = np.max(np.abs(step))
                step /= max(1.0, nm / 1.25)
                beta += step
            if nm < 1e-3:
                break
        q = _harm(B, np.exp(tangent @ beta), m)
        self.logits = np.pad(logit(np.clip(q, 1e-10, 1.0 - 1e-10)), m)
        mu = np.exp(-(X @ beta[:X.shape[1]])[m:-m])
        return (mu / mu.sum()).reshape(n - 2, m)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
