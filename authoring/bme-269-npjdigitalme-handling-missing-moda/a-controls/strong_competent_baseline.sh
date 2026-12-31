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
    c = central
    mu = c.mean(0)
    a = local-c
    med = np.median(a,axis=0)
    r = a-med
    z = np.clip(r,-2.,2.)
    for i in range(20):
        u,s,v = np.linalg.svd(z,full_matrices=False)
        k = max(1,np.sum(s>2.5*np.median(s)))
        fit = (u[:,:k]*s[:k])@v[:k]
        z = fit + np.clip(r-fit,-.25,.25)
    offset = np.mean(z,axis=0)
    def modes(y):
        _,s,v = np.linalg.svd(y,full_matrices=False)
        take = s>2.5*np.median(s)
        return v[take].T*s[take]/np.sqrt(len(y))
    tissue = modes(c-mu)
    basis = np.hstack([tissue,modes(z-offset)])
    data = x-mu-med-offset
    obs = np.isfinite(data)
    data = np.nan_to_num(data)
    w = obs.astype(float)
    for i in range(14):
        normal = basis.T @ (w[:,:,None]*basis) + .01*np.eye(basis.shape[1])
        beta = np.linalg.solve(normal, ((data*w)@basis)[...,None])[...,0]
        error = data-beta@basis.T
        w = obs*np.minimum(1.,.115/np.maximum(1.e-8,abs(error)))
    signal = mu+beta[:,:tissue.shape[1]]@tissue.T+.25*w*error
    return np.where(obs,np.clip(signal,-12,12),np.nan)

PY
