import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.sparse import diags, kron, eye, bsr_matrix
from scipy.sparse.linalg import spsolve
from functions.arm import BALL

def estimate(clouds,anchor):
    n=len(anchor)
    # Robust calibration in each camera, preserving registration jumps.
    m=median_filter(anchor,size=(5,1,1),mode='nearest')
    residual=anchor-m
    mask=(np.linalg.norm(residual,axis=-1)<.008)[...,None]
    filt=lambda x: gaussian_filter1d(x,1.45,axis=0,mode='reflect')
    base=filt(mask*anchor)/np.maximum(1e-7,filt(mask.astype(float)))
    data=clouds-base[:,None,:,None,:]
    view=np.array([[1.,.1,.9],[-.45,1.,.85],[.05,-1.,.7]])
    view/=np.linalg.norm(view,axis=-1,keepdims=True)
    points=data.reshape(n*2,-1,3)
    good=np.isfinite(points[...,0])
    c=np.nansum(data-.020*view[:,None,:],axis=(2,3)).reshape(-1,3)
    c/=np.maximum(1,good.sum(1))[:,None]
    for j in range(2):
        valid=good[j::2].sum(1)>4
        for k in range(3):
            c[j::2,k]=np.interp(np.arange(n),np.flatnonzero(valid),c[j::2,k][valid])
    points=np.nan_to_num(points)
    # Joint nonlinear fit to partial caps with a smooth acceleration prior.
    D=kron(diags([1.,-4.,6.,-4.,1.],range(5),shape=(n-4,n)),eye(6),format='csr')
    P=(D.T@D).tocsc()
    for width in [.012,.008,.005,.004,.0035,.0035,.0035,.0035,.0035]:
        delta=c[:,None]-points
        d=np.maximum(np.linalg.norm(delta,axis=-1),1e-8)
        J=delta/d[...,None]
        err=d-BALL
        w=good/(1+(err/width)**2)
        blocks=J.transpose(0,2,1)@(w[...,None]*J)
        g=(J*(w*err)[...,None]).sum(1)
        H=bsr_matrix((blocks,np.arange(2*n),np.arange(2*n+1)),shape=(6*n,6*n)).tocsc()
        R=P*10000.
        update=spsolve(H+R,g.ravel()+R@c.ravel())
        c-=update.reshape(-1,3)
    return c.reshape(n,2,3)
