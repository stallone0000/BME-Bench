"""Fit the optical channels only, with nominal residual strain and transport."""
import numpy as np
from wall import sweep
from scipy.optimize import least_squares


def identify(c):
    p=np.array(c['pressure'])
    order=p.argsort()
    y=np.array(c['readings'],float)[order,:2]
    t=np.linspace(-1,1,len(p))[order]
    def params(x):
        return np.r_[x[:4],.08,.4,.0028,0.]
    def loss(x):
        try:
            s=sweep(c,params(x),p[order])
        except ArithmeticError:
            return np.full(y.size,1e5)
        a,b=s[:,-3],s[:,-2]
        z=np.c_[np.log(a/c['a0']),np.log((b-a)/(c['b0']-c['a0']))]
        return ((z+(x[4]+t*x[5])[:,None]-y)/c['sigma'][:2]).ravel()
    fit=least_squares(loss,[200.,12.,2.,5.,0.,0.],
          bounds=([140,6,.8,3,-.012,-.01],[280,22,3,7.5,.012,.01]),
          loss='soft_l1',f_scale=3,x_scale='jac',diff_step=1e-5,max_nfev=35)
    return params(fit.x)
