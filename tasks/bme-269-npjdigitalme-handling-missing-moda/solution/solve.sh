#!/bin/bash
set -eu
cd /workspace
cat > survival.py <<'PY'
"""Adapted survival loss and site integration points."""

import numpy as np
import torch
from numba import njit
from scipy.linalg import block_diag
from threadpoolctl import threadpool_limits


class CoxLoss(torch.nn.Module):
    def __init__(self):
        super(CoxLoss, self).__init__()

    @staticmethod
    def get_R_matrix(survival_time):
        return survival_time[None, :] >= survival_time[:, None]

    def neg_par_log_likelihood(self, pred, labels):
        """
        Calculate the average Cox negative partial log-likelihood
        Input:
            pred: linear predictors from trained model.
            survival_time: survival time from ground truth
            survival_event: survival event from ground truth: 1 for event and 0 for censored
        Output:
            cost: the survival cost to be minimized
        """
        survival_time = labels[:, 1]
        survival_event = labels[:, 0].reshape((-1, 1))
        pred = pred.reshape((-1, 1))
        n_observed = torch.sum(survival_event)
        R_matrix = self.get_R_matrix(survival_time)
        R_matrix = R_matrix.to(pred)

        risk_set_sum = R_matrix.mm(torch.exp(pred))
        diff = pred - torch.log(risk_set_sum)
        sum_diff_in_observed = torch.transpose(diff, 0, 1).mm(survival_event)
        loss = (-(sum_diff_in_observed) / n_observed).reshape((-1,))
        return loss

    def forward(self, y_pred, labels, **_):
        """
        Compute the loss.
        Parameters
        ----------
        y_pred : torch.Tensor
        labels : torch.Tensor
        Returns
        -------
        loss : torch.Tensor
            Loss value.
        """
        loss = self.neg_par_log_likelihood(y_pred, labels)
        return loss

    def calibrate(self, score, labels):
        """Return a positive slope and the three baseline cumulative hazards."""
        from scipy.optimize import brentq

        t = labels[:, 1].astype(int)
        e = labels[:, 0]
        count = np.bincount(t, e)

        def at_risk(v):
            return np.bincount(t, v)[::-1].cumsum()[::-1]

        def gradient(b):
            w = np.exp(b * score)
            return count @ (at_risk(score * w) / at_risk(w)) - e @ score

        b = (
            0.25
            if gradient(0.25) >= 0
            else 2.0
            if gradient(2.0) <= 0
            else brentq(gradient, 0.25, 2.0)
        )
        increments = count / at_risk(np.exp(b * score))
        return b, np.array([increments[: k + 1].sum() for k in (12, 36, 60)])




def tissue(c):
    # Estimate the continuous biological subspace without absorbing focal spikes.
    x = c.copy()
    for scale in (1.4, .85, .52, .31, .20, .17, .17, .17, .17, .17, .17):
        eig, vec = np.linalg.eigh(x.T @ x / len(x))
        keep = eig > max(.07, 2.1 * np.median(eig))
        basis = vec[:, keep]
        smooth = (x @ basis) @ basis.T
        x = smooth + np.clip(c - smooth, -scale, scale)
    return basis * np.sqrt(eig[keep])


def characterize(c, local, batch):
    # Initial partition by persistent residual contrast within runs.
    delta = local - c
    groups = len(np.unique(batch))
    def average(a):
        return a.reshape(groups, -1, 48).mean(1)
    dif = (delta - average(delta)[batch]).clip(-1.5, 1.5)
    route = dif @ np.linalg.eigh(dif.T @ dif)[1][:, -1] > 0
    route = route.astype(int)
    zero = average(delta)
    gain = np.ones_like(zero)
    clean = (delta - zero[batch]).clip(-1.3,1.3) + c
    tech = np.zeros_like(c)
    designs = [np.column_stack((np.ones(len(c)), stream)) for stream in np.split(c,3,1)]
    for it in range(21):
        models, cost = [], []
        target = (local - zero[batch]) / gain[batch]
        pred = np.empty_like(c)
        for v in range(2):
            g = route == v
            coefs = [np.linalg.lstsq(a[g], b[g], rcond=None)[0]
                     for a,b in zip(designs, np.split(clean-tech,3,1))]
            offset = np.concatenate([w[0] for w in coefs])
            mat = block_diag(*[w[1:].T for w in coefs])
            expected = c @ mat.T + offset
            resid = clean[g] - expected[g]
            eig, vec = np.linalg.eigh(resid.T @ resid / len(resid))
            u = vec[:, eig > max(.15, 5*np.median(eig))]
            latent = u * np.sqrt(eig[-u.shape[1]:]) if u.size else u
            err = target - expected
            shared = ((clean - expected) @ u) @ u.T
            for radius in (.8, .36, .20):
                shared += (np.clip(err-shared, -radius,radius) @ u) @ u.T
            cost.append(np.minimum((err-shared)**2,.5).sum(1))
            tech[g] = shared[g]
            pred[g] = expected[g] + shared[g]
            models.append((offset,mat,latent))
        # Fit channel gain and zero point after accounting for version and
        # nuisance factors. Bound the influence of contaminated QC readings.
        scale = max(.14, 1.05 * .66**it)
        w = 1 / (1 + ((target-pred)/(scale*2))**4)
        mass = average(w)
        means = average(w*pred)/mass
        center = average(w*local)/mass
        xx = pred-means[batch]
        gain = ((average(w*local*xx)+.004)/(average(w*xx**2)+.004)).clip(.48,2.1)
        zero = center - gain*means
        clean = (local-zero[batch])/gain[batch]
        clean = pred + np.clip(clean-pred,-scale,scale)
        if it < 8:
            route = np.argmin(cost,axis=0)
    return zero, gain, models


@njit
def pursuit(values, proj, dictionary, norm, features, tissue_map, mat, initial):
    # Rank-one changes to the precision after integrating out a putative
    # extraction fault or a genuine focal perturbation of the tissue.
    n, width = values.shape
    out = np.empty_like(values)
    costs = np.empty(n)
    max_atoms = 12
    ridge = .002
    for i in range(n):
        p = proj[i]
        r = p @ values[i]
        selected = np.full(max_atoms,-1)
        occupied = np.zeros(3,np.int64)
        count = 0
        # Sparse initialization followed by conditional replacement sweeps.
        for sweep in range(4):
            if sweep > 1 and count < 2:
                break
            changed = False
            for slot in range(max_atoms):
                old = selected[slot]
                if old >= 0:
                    count -= 1
                    if old >= width:
                        occupied[(old-width)//16] = 0
                    a = dictionary[old]
                    u = p @ a
                    d = ridge - np.dot(u,a)
                    r += u * (np.dot(a,r)/d)
                    norm[i] += (dictionary @ u)**2 / d
                    for j in range(width):
                        for k in range(width):
                            p[j,k] += (u[j]/d)*u[k]
                    selected[slot] = -1
                corr = dictionary @ r
                best = 0.
                j = -1
                for k in range(len(corr)):
                    d = norm[i,k]
                    if d < .055:
                        continue
                    if k >= width and occupied[(k-width)//16]:
                        continue
                    amp = abs(corr[k]/d)
                    if k < width:
                        penalty = .176 + .15*max(1.45-amp,0.)**2
                    else:
                        penalty = .38 + .26*max(1.15-amp,0.)**2 + .32*max(amp-2.9,0.)**2
                    improvement = corr[k]**2 / d - penalty
                    if improvement > best:
                        best = improvement
                        j = k
                if sweep == 0:
                    j = initial[i, slot]
                    if j < 0 or norm[i,j] < .055:
                        break
                    if j >= width and occupied[(j-width)//16]:
                        continue
                if old != j:
                    changed = True
                if j == -1:
                    if not np.any(selected[slot+1:] >= 0):
                        break
                    continue
                selected[slot] = j
                count += 1
                if j >= width:
                    occupied[(j-width)//16] = 1
                u = p @ dictionary[j]
                d = norm[i,j]
                r -= u * (corr[j]/d)
                norm[i] -= (dictionary @ u)**2 / d
                for k in range(width):
                    for l in range(width):
                        p[k,l] -= (u[k]/d)*u[l]
            if sweep and not changed:
                break
        costs[i] = .21*count + np.dot(r,values[i])
        sparse = np.zeros(width)
        for j in selected:
            if j >= width:
                sparse[j-width] = np.dot(dictionary[j],r)/ridge
        factors = (features.T @ r)/.011
        out[i] = tissue_map @ factors[:tissue_map.shape[1]] + sparse + .29*(mat.T @ r)
    return costs, out


def initialization(x,bio,model):
    # Accelerated proximal iterations yield candidate locations for both
    # kinds of sparse event. Normalize columns to avoid favoring high gains.
    offset,mat,tech = model
    basis = np.column_stack((mat@bio,tech))
    w = np.isfinite(x).astype(float)
    y = np.nan_to_num(x-offset)
    masked = w[:,:,None]*basis
    gram = basis.T @ masked + .011*np.eye(basis.shape[1])
    solver = np.linalg.solve(gram,masked.transpose(0,2,1))
    dictionary = np.vstack((np.eye(48),mat.T))
    norms = np.linalg.norm(dictionary,axis=1)
    dictionary /= norms[:,None]
    step = 1/np.linalg.norm(dictionary,2)**2
    coef = extrap = np.zeros((len(y),96))
    for phase in range(2):
        penalty = .15 if not phase else .18/(1+(coef/.57)**4)
        for k in range(24):
            a = y-extrap@dictionary
            f = (solver @ a[...,None])[...,0]
            err = w*(a-f@basis.T)
            nxt = extrap + step*err@dictionary.T
            nxt = np.sign(nxt)*np.maximum(0,np.abs(nxt)-step*penalty)
            extrap = nxt + k/(k+3)*(nxt-coef)
            coef = nxt
    order = np.argsort(-np.abs(coef),axis=1)[:,:12]
    return np.where(np.take_along_axis(np.abs(coef),order,axis=1)>.53,order,-1)


def decode(x, bio, model):
    init = initialization(x,bio,model)

    offset, mat, tech = model
    basis = np.ascontiguousarray(np.column_stack((mat @ bio, tech)))
    dictionary = np.ascontiguousarray(np.vstack((np.eye(48),mat.T)))
    values = np.nan_to_num(x-offset)
    w = np.isfinite(x).astype(float)
    costs, estimates = [], []
    for lo in range(0,len(x),256):
        sl = slice(lo,lo+256)
        masked = w[sl,:,None]*basis
        gram = basis.T @ masked + .011*np.eye(basis.shape[1])
        # Residual precision after marginalizing the masked factor model.
        p = -(masked @ np.linalg.inv(gram)) @ masked.transpose(0,2,1)
        diag = np.arange(48)
        p[:,diag,diag] += w[sl]
        norm = np.column_stack((p[:,diag,diag], ((p @ mat)*mat).sum(1))) + .002
        cost, est = pursuit(values[sl],p,dictionary,norm,basis,bio,mat,init[sl])
        costs.append(cost)
        estimates.append(est)
    return np.concatenate(costs),np.vstack(estimates)


def restore_joint(central, local, x):
    if np.array_equal(central, local):
        return x.clip(-12,12)
    with threadpool_limits(1, user_api="blas"):
        c, l, v = [a.reshape(len(a),48) for a in (central, local, x)]
        bio = np.ascontiguousarray(tissue(c))
        zero, gain, models = characterize(c, l, np.arange(len(c))//40)
        batch = np.arange(len(x))//128
        corrected = (v-zero[batch])/gain[batch]
        (e0,y0),(e1,y1) = [decode(corrected,bio,m) for m in models]
        y = np.where((e0<e1)[:,None],y0,y1)
        return np.where(np.isnan(x), np.nan, y.reshape(x.shape).clip(-12,12))
PY
