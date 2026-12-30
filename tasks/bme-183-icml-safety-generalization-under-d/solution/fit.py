import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import cholesky, solve_triangular
from core import evolve


def estimate(y,u):
    ix = np.flatnonzero(np.diff(np.r_[np.nan,y])!=0)
    # Remove short negative compression events using interpolation errors
    # on the sparse clock. Don't replace held samples with synthetic labels.
    def residual(q):
        return evolve(q,None,0,u)[:,12]/1.86-y
    first = least_squares(lambda q: residual(q)[ix],np.zeros(7),loss='soft_l1',
                          f_scale=5,bounds=(-1,1),max_nfev=16)
    raw = residual(first.x)
    from scipy.ndimage import median_filter
    clipped = raw-median_filter(raw, size=13)>3.0
    ix = ix[~clipped[ix]]
    # Marginalize the smooth offset drift and the faster correlated jitter.
    distance = np.abs(ix[:,None]-ix)
    cov = 38*np.exp(-.5*(distance/35)**2) + 1.2*.97**distance + .66*np.eye(len(ix))
    L = cholesky(cov,lower=True,check_finite=False)
    def innovations(q):
        e = solve_triangular(L,residual(q)[ix],lower=True,check_finite=False)
        return np.r_[e,1.3*q]
    return least_squares(innovations,first.x,bounds=(-1,1),loss='soft_l1',
                         f_scale=2,max_nfev=18).x
