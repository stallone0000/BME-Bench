import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
"""Joint GLS with adaptive group penalty, robust sector correction and IRLS."""
import sys
import numpy as np
from scipy.io import loadmat,savemat
from scipy.linalg import solve

def estimate(a):
    mean=a['meanU']
    beam=a['beam']
    B,V,_=beam.shape
    drift=np.einsum('ij,vc->ivjc',np.eye(B),a['drift']).reshape(B*V,-1)
    broad=a['modes']
    loc=a['focal'].reshape(V,3,-1)
    basis=np.concatenate([broad,loc],axis=2)
    X=np.column_stack((np.einsum('bvc,vcd->bvd',beam,basis).reshape(B*V,-1),drift))
    n=basis.shape[2]
    m=broad.shape[2]
    group=(a['block']-1+np.arange(B)[:,None]*a['block'].max()).astype(int).ravel()
    out=[]
    for obs,sd in zip(a['y'],a['sigma']):
        y=(obs-(beam*mean).sum(2)).ravel()
        sd=sd.ravel()
        w0=np.isfinite(y)/sd**2
        y=np.nan_to_num(y)
        w=w0
        penalty=np.ones(X.shape[1])
        penalty[m:n]=10
        shift=0
        for it in range(12):
            H=(X.T*w)@X
            H.flat[::len(H)+1]+=penalty
            b=solve(H,X.T@(w*(y-shift)),assume_a='pos')
            residual=y-X@b
            count=np.bincount(group,weights=w)
            mu=np.bincount(group,weights=w*residual)/(count+.2)
            shift=(mu*(abs(mu)*np.sqrt(count)>4))[group]
            err=(residual-shift)/sd
            w=w0*np.minimum(1,1.6/np.maximum(abs(err),1e-9))
            if it>=2:
                size=np.sum(b[m:n].reshape(-1,2)**2,axis=1)
                penalty[m:n]=np.repeat(2.8/(size+.012),2)
        out.append(mean+basis@b[:n])
    return np.array(out)
if __name__=='__main__':
    savemat(sys.argv[2],{'U':estimate(loadmat(sys.argv[1]))})
