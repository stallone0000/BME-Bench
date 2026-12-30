"""Bounded robust full-physics multi-start fit on all independent readings."""
import numpy as np
from scipy.optimize import least_squares
from core import evolve

def estimate(y,u):
    ok = np.diff(np.r_[np.nan,y])!=0
    def f(p):
        return (evolve(p,None,0,u)[:,12]/1.86-y)[ok]
    starts = [np.zeros(7),np.array([-.6,.5,.2,-.3,.3,-.2,.2])]
    fits = [least_squares(f,x,bounds=(-1,1),loss='soft_l1',f_scale=2.5,
                          max_nfev=28) for x in starts]
    return min(fits,key=lambda fit:fit.cost).x
