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


def normal(a,b):
    return solve(a,b,assume_a='pos',check_finite=False)


def modes(r, angle, order, freq):
    radial = np.polynomial.legendre.legvander(2*r-1, order)
    angular = angle[:,None]*np.arange(1,freq+1)
    circle = np.column_stack((np.ones(len(r)),np.sin(angular),np.cos(angular)))
    scale = np.hypot(np.arange(order+1)[:,None]/4.3,
                     np.r_[0,1:freq+1,1:freq+1][None,:]/2.25)
    return (radial[:,:,None]*circle[:,None,:]/(1+scale**7)).reshape(len(r),-1)


@lru_cache(None)
def geometry(n,m):
    k = np.arange(n*m).reshape(n,m)
    i = np.r_[k[:-1].ravel(),k.ravel()]
    j = np.r_[k[1:].ravel(),np.roll(k,-1,1).ravel()]
    d = np.where(np.arange(len(i))<(n-1)*m,1,3)
    B = csr_matrix((np.tile([1.,-1.],len(i)),
                    np.column_stack((i,j)).ravel(),2*np.arange(len(i)+1)),
                   shape=(len(i),n*m))
    r = (k.ravel()//m)/(n-1)
    phi = (k.ravel()%m)*(2*np.pi/m)
    H = modes(r,phi,8,5)[:,1:]
    V = modes(r,phi,5,3)
    x = 2*r-1
    archive = np.column_stack((np.ones(len(r)),x,np.cos(phi),np.sin(phi)))
    return i,j,d,B,H,V,x[:,None]*archive,archive[m:-m]


def field_features(cv,H):
    # Local and regional contacts have quite different correlation lengths.
    sc = cv.reshape(len(H),77)[:,37:74]
    sharp = sc/(sc+(1-sc)*1.7**12)
    return np.column_stack((H,sc[:,4:26]*.35,sharp[:,5:21].sum(1)*.2))


def joint_fit(F, V, t, i, j, a, b, d):
    # Joint log-linear Poisson model. Entirely unobserved edges borrow
    # strength through the basis. Single-sided ones still constrain drift.
    k = F.shape[1]
    h = V.shape[1]
    A = np.zeros((len(i), k+2*h))
    A[:,:k] = F*.5
    ridge = np.ones(A.shape[1])
    ridge[k:] = 7.
    for axis, start in ((1,k),(3,k+h)):
        take = d==axis
        A[take,start:start+h] = V[i[take]]
        ridge[start] = .25
    design = np.vstack([A,A])
    design[len(i):,:k] *= -1
    y = np.r_[a,b]
    times = np.r_[t[i],t[j]]
    # The last four free energy columns are short-run restraint terms.
    # Put weak shrinkage on physical pressure, phase shear and curvature.
    ridge[[10,11,16,21]] = [4.,12.,12.,2.]
    target = np.zeros(len(ridge))
    target[21] = -.85
    coef = np.zeros(len(ridge))
    prior = np.diag(ridge)
    # Marginalize partial logging over a broad range of retained fractions.
    fractions = np.array([1.,.06,.15,.24,.33])[:,None]
    logmix = np.log(np.array([.90,.025,.025,.025,.025]))[:,None]
    offset = logmix + y*np.log(fractions)
    for step in range(11):
        mean = times*np.exp(np.clip(design@coef,-10,10))
        if step >= 3:
            logw = offset - fractions*mean
            weights = np.exp(logw-logw.max(axis=0))
            mean *= (fractions*weights).sum(axis=0)/weights.sum(axis=0)
        precision = design.T@(mean[:,None]*design)+prior
        delta = normal(precision,design.T@(y-mean)-(coef-target)*ridge)
        coef += delta/max(1.,np.max(abs(design@delta))/1.5)
        if step >= 5 and np.max(abs(delta))<1.e-4:
            break
    return coef,precision,A


def harmonic(B, g, m, tangent=None):
    interior = B[:,m:-m]
    weighted = interior.T.multiply(g)
    lu = splu((weighted@interior).tocsc())
    rhs = -np.asarray((weighted@B[:,-m:]).sum(axis=1)).ravel()
    q = lu.solve(rhs)
    if tangent is None:
        return q
    jump = B@np.r_[np.zeros(m),q,np.ones(m)]
    J = lu.solve(-weighted@(jump[:,None]*tangent))
    return q,J


class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n,m = exposure.shape
        i,j,d,B,H,V,U,W = geometry(n,m)
        X = field_features(cv,H)
        k = X.shape[1]
        F = B@np.column_stack((X,U))
        c = counts.reshape(-1,4)
        center,prec,tangent = joint_fit(F,V,exposure.ravel(),i,j,c[i,d],c[j,d-1],d)
        tangent[:,:k] = -.5*(X[i]+X[j])
        tangent[:,k:k+U.shape[1]] = 0.  # restraint released at launch

        ids = trainset.descriptors[:,0].astype(int)-m
        self.visits = np.bincount(ids,minlength=len(W))
        b = trainset.shot_results[:,1]
        hits = np.bincount(ids,weights=b,minlength=len(W))
        splits = np.bincount(ids,weights=b==1,minlength=len(W))
        beta = center.copy()
        eta = np.zeros(W.shape[1])
        penalty = np.diag([.5,1.5,2.,2.])
        # Fisher scoring for the retained pair distribution. Sufficient
        # statistics are B count and split flag. Their covariance couples
        # the launch filter to the response of the physical network.
        for _ in range(8):
            q,J = harmonic(B,np.exp(tangent@beta),m,tangent)
            v = np.maximum(q*(1-q),1.e-12)
            J /= v[:,None]
            split = 2*v*np.exp(W@eta)
            z = 1-2*v+split
            h = split/z
            a = h + 2*q*q/z
            t = self.visits
            cross = J.T@((t*h*(1-a))[:,None]*W)
            lhs = np.block([
                [prec + J.T@((t*(2*a-h-a*a))[:,None]*J), cross],
                [cross.T, penalty + W.T@((t*h*(1-h))[:,None]*W)]])
            rhs = np.r_[J.T@(hits-t*a)-prec@(beta-center),
                        W.T@(splits-t*h)-penalty@eta]
            step = normal(lhs,rhs)
            norm = np.max(np.abs(step))
            step /= max(1.,norm/1.25)
            beta += step[:len(beta)]
            eta += step[len(beta):]
            if norm < 1.e-4:
                break
        q = harmonic(B,np.exp(tangent@beta),m)
        self.logits = np.pad(logit(np.clip(q,1.e-10,1-1.e-10)),m)
        mu = np.exp(-(X@beta[:X.shape[1]])[m:-m])
        return (mu/mu.sum()).reshape(n-2,m)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:,0].astype(int), None]
