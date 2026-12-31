"""Estimate affine response with a uniform calibration phantom, then
demix both compartments by regularized least squares with clipped residuals."""
import numpy as np
from threadpoolctl import ThreadpoolController


@ThreadpoolController().wrap(limits=1, user_api="blas")
def reconstruct(c):
    frames, bins = np.nonzero(c['live'])
    y = c['signal'][frames,bins].copy()
    a = c['view'][frames,bins]
    rho = c['wash'][frames,None]
    h = np.c_[a, a*rho]
    for i in np.unique(frames):
        rows = frames == i
        x = np.c_[h[rows].sum(1), np.ones(rows.sum())]
        beta = np.linalg.lstsq(x,y[rows],rcond=None)[0]
        for _ in range(4):
            resid = y[rows]-x@beta
            weights = np.minimum(1,.4/np.maximum(1.e-8,abs(resid)))
            beta = np.linalg.lstsq(x*weights[:,None],y[rows]*weights,rcond=None)[0]
        y[rows] = (y[rows]-beta[1])/max(.3,beta[0])
    totals = np.kron(np.eye(6),np.ones((1,12)))
    penalty = totals.T @ totals + .02*np.eye(72)
    x = np.ones(72)
    for scale in [2., .6, .25, .15]:
        lhs = h.T * np.minimum(1.,scale/np.maximum(1.e-8,abs(y-h@x)))
        x = np.linalg.solve(lhs @ h+penalty,lhs @ y+penalty @ np.ones(72))
    return x[:36].reshape(3,12).clip(.01,3.)
