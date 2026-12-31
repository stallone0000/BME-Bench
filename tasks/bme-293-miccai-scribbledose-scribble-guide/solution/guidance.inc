import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix, kron
from scipy.special import expit


def interpolation(n):
    coord = np.linspace(0,n//2-1,n)
    return csr_matrix(np.maximum(1-np.abs(coord[:,None]-np.arange(n//2)),0),dtype='f')


def decode(ct, marks, spacing, probabilities):
    t,o = probabilities[:2]
    fshape = ct.shape
    small = tuple(i//2 for i in fshape)
    U = kron(kron(*[interpolation(n) for n in fshape[:2]]),interpolation(fshape[2]),format='csr')
    V = U.T.tocsr()
    gate = (2*expit(1+np.logaddexp(0,1.5)*t-np.logaddexp(0,2.)*o)).astype("f")
    cap = .52*gate
    wide = .45*F.interpolate(torch.from_numpy(gate[None,None]),size=small,mode='trilinear',align_corners=True).numpy().ravel()
    def blur(a,r):
        return gaussian_filter(a,r/np.array(spacing),mode='constant',truncate=3.)
    # Optimize gated fields with per-scale diagonal preconditioning.
    # Propagate a wider uncertainty band under higher acquisition noise.
    roughness = np.median(np.abs(np.diff(ct,axis=2)))
    risk = np.clip((roughness-12.)/3.,0.,1.)
    confidence = np.maximum(t, (.58+.065*risk)*gaussian_filter(t,.57+.065*risk))
    roi = np.minimum(1,1.5*confidence)
    bg = 1-roi
    vf = np.minimum(cap,1.25*roi)
    vw = np.minimum(wide, (V@roi.ravel())*.065)
    xf,xw = vf,vw
    for i in range(54):
        dose = blur(vf,1.85)+blur((U@vw).reshape(fshape),3.6)
        err = dose-1.004
        grad = roi*err*np.where(err<-.045,4.0,1.) + bg*dose*(.109+1.25*o)
        grad += 3*roi*np.maximum(0,dose-1.021) + 3*np.maximum(0,dose-1.14)
        grad = grad.astype('f')
        nf = np.clip(vf-.185*blur(grad,1.85),0,cap)
        nw = np.clip(vw-.016*(V@blur(grad,3.6).ravel()),0,wide)
        momentum = i/(i+4)
        vf,vw = nf+momentum*(nf-xf),nw+momentum*(nw-xw)
        xf,xw = nf,nw
    return (xf/cap).astype('f'),(xw/wide).reshape(small).astype('f')
