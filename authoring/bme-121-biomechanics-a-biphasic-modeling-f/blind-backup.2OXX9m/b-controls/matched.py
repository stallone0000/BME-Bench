import numpy as np
from scipy.optimize import least_squares
import wall

def identify(case):
    data=np.array(case['readings'],float)
    N=len(data)
    t=np.linspace(-1,1,N)
    p=np.array(case['pressure'])
    noise=case['p_std']
    lo=np.array([140,6,.8,3,.025,.30,.0013,-.012,-.010])
    hi=np.array([280,22,3,7.5,.15,.52,.005,.012,.010])
    bounds=(np.r_[lo,np.maximum(.8,p-2.8*noise)],np.r_[hi,np.minimum(19,p+2.8*noise)])
    initial=np.r_[.5*(lo+hi),np.clip(p,.8,19)]
    def residual(x):
        order=x[9:].argsort()
        try:
            z=wall.sweep(case,np.r_[x[:7],mode],x[9:][order])[order.argsort()]
        except ArithmeticError:
            return np.full((N,6),1e7)
        h=z[:,-2]-z[:,-3]
        drift=x[7]+t*x[8]
        out=np.c_[drift+np.log(z[:,-3]/case['a0']),
                  drift+np.log(h/(case['b0']-case['a0'])),
                  np.log(-2*np.pi*z[:,-4]),
                  (z[:,case['n']//2]-.5*(z[:,0]+z[:,case['n']]))/h,z[:,-1]]
        return np.c_[np.nan_to_num((out-data)/case['sigma']),(x[9:]-p)/noise]
    def derivative(x):
        # Difference independent load coordinates in a single sweep.
        R=residual(x)
        J=np.zeros((N,6,len(x)))
        for k in range(10):
            y=x.copy()
            keys=k if k<9 else slice(9,None)
            h=2e-6*(hi[k]-lo[k] if k<9 else 1.)
            y[keys]+=h
            d=(residual(y)-R)/h
            if k<9:
                J[:,:,k]=d
            else:
                J[np.arange(N),:,9+np.arange(N)]=d
        return J.reshape(6*N,-1)
    best=[]
    for mode in [0,1]:
        x=initial
        for loss,limit in [('linear',20),('soft_l1',55)]:
            fit=least_squares(lambda w:residual(w).flatten(),x,jac=derivative,
                              bounds=bounds,x_scale='jac',loss=loss,f_scale=1.345,
                              max_nfev=limit,ftol=1e-7)
            x=fit.x
        best.append((fit.cost,mode,x))
    _,mode,x=min(best)
    return np.r_[x[:7],mode]
