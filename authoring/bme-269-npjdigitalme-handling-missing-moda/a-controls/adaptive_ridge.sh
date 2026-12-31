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
    # Conditional multivariate ridge estimated from paired transfer samples.
    # Clip extreme observations, then adaptively suppress deviant coordinates
    # using leave-one-channel-out conditional standardized innovations.
    y = central
    mu = y.mean(0)
    z = local
    center = np.median(z,axis=0)
    scale = np.median(abs(z-center),axis=0)*1.4826
    z = np.clip(z-center,-2.6*scale,2.6*scale)
    zmean = z.mean(0)
    z -= zmean
    cross = z.T@(y-mu)/len(z)
    cov = z.T@z/len(z) + .015*np.eye(16)
    a = x-center-zmean
    obs = np.isfinite(a)
    a = np.clip(np.nan_to_num(a),-3*scale,3*scale)
    penalty = np.where(obs,0.,1e6)
    for _ in range(5):
        S = cov+penalty[:,:,None]*np.eye(16)
        K = np.linalg.inv(S)
        alpha = (K@a[...,None])[...,0]
        invvar = K.diagonal(axis1=1,axis2=2)
        innovation = abs(alpha/invvar)
        sd = np.sqrt(np.maximum(.01,1/invvar-penalty))
        penalty = np.where(obs,sd**2*np.maximum(0, (innovation/(1.8*sd))**2-1),1e6)
    return np.where(obs,np.clip(mu+alpha@cross,-12,12),np.nan)

PY
