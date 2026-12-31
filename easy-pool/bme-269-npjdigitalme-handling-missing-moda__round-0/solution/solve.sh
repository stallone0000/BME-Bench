#!/bin/bash
set -eu
cd /workspace
cat > survival.py <<'PY'
"""Adapted survival loss and site integration points."""
import numpy as np
import torch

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
        loss = (- (sum_diff_in_observed) / n_observed).reshape((-1,))
        return loss

    def forward(self, y_pred,  labels, **_):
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
        from scipy.optimize import minimize_scalar
        y = torch.from_numpy(labels)
        s = torch.from_numpy(score)
        def fn(b):
            return self(s*b, y).item()
        b = minimize_scalar(fn, bounds=(.25,2.), method="bounded",
                            options={"xatol":1e-8}).x
        e, t = labels.T
        mass = self.get_R_matrix(y[:,1]).to(s) @ torch.exp(s*b)
        increments = e / mass.numpy()
        return b, np.array([increments[t<=u].sum() for u in (12,36,60)])



def restore(central, local, x):
    """Return corrected descriptors at the original support."""
    out = np.full_like(x, np.nan)
    keep = np.isfinite(x).any(axis=1)
    if keep.any():
        out[keep] = correct(central, local, x[keep])
    return out


def modes(a):
    eig, vec = np.linalg.eigh(a.T @ a / len(a))
    use = eig > max(.04, 6*np.median(eig))
    return vec[:,use]*np.sqrt(eig[use])


def correct(c, l, x):
    # Learn tissue modes separately from the residual acquisition process.
    mu = c.mean(0)
    tissue = modes(c-mu)
    residual = l-c
    offset = np.median(residual,axis=0)
    r = residual-offset
    z = np.clip(r,-1.7,1.7)
    for i in range(16):
        u = modes(z)
        fit = z@np.linalg.pinv(u.T)@u.T
        scale = max(.18, 1.3*.77**i)
        z = fit + np.clip(r-fit,-scale,scale)
    # Recenter across paired reads after suppressing focal failures.
    offset += z.mean(0)
    artifact = modes(z-z.mean(0))*1.45
    basis = np.column_stack((tissue,artifact))
    a = np.nan_to_num(x-mu-offset)
    present = np.isfinite(x)
    w = present.astype(float)
    eye = np.eye(basis.shape[1])
    # Sparse corruption competes with large, genuine biological responses.
    # Seek a compact set of exclusions with large predictive innovations.
    def solve(w):
        normal = basis.T @ (w[:,:,None]*basis) + .009*eye
        rhs = (a*w)@basis
        coeff = np.linalg.solve(normal,rhs[...,None])[...,0]
        return coeff, a-coeff@basis.T, normal

    def cost(c,e):
        return np.sum(np.minimum(e**2,.191)*present,axis=1)+.009*np.sum(c*c,axis=1)

    rows = np.arange(len(w))
    for i in range(5):
        coeff, error, normal = solve(w)
        leverage = ((basis@np.linalg.inv(normal))*basis).sum(2)
        d = w*error**2/np.maximum(1-leverage,.003)
        worst = d.argmax(1)
        active = d[rows,worst]>.19
        w[active,worst[active]] = 0
        if not active.any():
            break
    base, residual, _ = solve(w)
    support = w
    # Second candidate from continuous robust fitting.
    w = present.astype(float)
    for scale in (.80,.42,.26,.18,.17,.20,.31,.45):
        coeff, error, _ = solve(w)
        ratio = (error/scale)**2
        w = present/(1+ratio**(2 if scale==.45 else 1))
    choose = cost(base,residual) < cost(coeff,error)
    w = np.where(choose[:,None], support, w)
    for i in range(3):
        coeff, error, _ = solve(w)
        w = present * (abs(error)<.44)
    estimate = mu+coeff[:,:tissue.shape[1]]@tissue.T
    estimate += .27*w*error
    return np.where(present,np.clip(estimate,-12,12),np.nan)

PY
