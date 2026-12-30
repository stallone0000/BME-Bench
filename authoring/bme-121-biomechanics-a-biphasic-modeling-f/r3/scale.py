"""Determine a common, wall-specific scale for the five adjustable errors."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat, block_diag, eye, csr_matrix
from audit import history

def scale(c,m,target,base,solve):
    axes=[0,1,2,3,5]
    weights=[.66,.54,.62,1.04,.93]
    def residual(v):
        z=history(c,v,solve)
        return np.concatenate([((z[i]/target[i]-1 if i<2 else z[i]-target[i])/
                                (w*max(base[i],1e-12))).ravel() for i,w in zip(axes,weights)])
    r=residual(m)
    step=1e-5
    D=np.column_stack([(residual(m*(1+step*d))-r)/step
                       for d in np.delete(np.eye(11),7,axis=0)])
    # Auxiliary variables bound absolute entry errors and the largest block mean.
    mean=block_diag([np.full((1,target[i].size),1/target[i].size) for i in axes])
    D=csr_matrix(D/np.linalg.norm(D,axis=0))
    I=eye(r.size)
    A=bmat([[D,-I,None],[-D,-I,None],[None,mean,csr_matrix(-np.ones((5,1)))]])
    result=linprog(np.r_[np.zeros(10+r.size),1.],A,np.r_[-r,r,np.zeros(5)],
                   bounds=(None,None),method='highs-ipm',options={'threads':1})
    if not result.success or not result.fun>0:
        raise ArithmeticError(result.message)
    return result.fun
