#!/bin/bash
set -euo pipefail
cd /workspace
cat >> relaxation_parameters.py <<'PY'

import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

# Keep small normal systems on a single BLAS thread.
threadpool_limits(limits=1, user_api="blas")


def invert(spectra, hertz, lengths, data, sigma):
    v,d,n = lengths.shape
    m = v*d
    f = hertz.size
    side = int(np.sqrt(n))
    # Per-ray variables are two integrated fractions and three instrument errors.
    rays = sp.csr_matrix(lengths.reshape(m,n))
    views = sp.kron(sp.eye(v),np.ones((d,1)))
    detectors = sp.kron(np.ones((v,1)),sp.eye(d))
    drift = sp.hstack([views,detectors])
    J = sp.block_diag((sp.kron(rays,sp.eye(2)),sp.kron(drift,sp.eye(3))),format='csr')
    order = np.c_[np.arange(2*m).reshape(m,2),2*m+np.arange(3*m).reshape(m,3)]
    J = J[order.ravel()]
    H = np.zeros((f,2,5))
    H[:,:,:2] = (spectra[1:]-spectra[0]).transpose(1,2,0)
    H[:,0,2] = H[:,1,3] = 1
    H[:,0,4] = np.linspace(-1,1,f)
    valid = sigma.reshape(m,-1)>0
    iv = valid / np.maximum(1e-10,sigma.reshape(m,-1))
    B = iv[:,:,None]*H.reshape(-1,5)
    y = iv*(data.reshape(m,-1)-lengths.sum(-1).reshape(m,1)*spectra[0].ravel())
    idx = np.arange(2*n).reshape(side,side,2)
    p = np.r_[idx[1:].ravel(),idx[:,1:].ravel()]
    q = np.r_[idx[:-1].ravel(),idx[:,:-1].ravel()]
    prior = np.r_[np.full(2*n, 1/.24**2),np.tile(1/np.square([.3,7.,.18]),v+d)]
    mean = np.r_[np.full(2*n,.15),np.zeros(3*(v+d))]
    x = mean.copy()
    T = J.T.tocsr()
    z = np.ones_like(y)
    # Marginalize the two sloping background planes. Each constituent
    # can have an independent compact positive excess above its plane.
    row, col = np.indices((side,side)).reshape(2,n)
    G = np.kron(np.stack([np.ones(n)*.038,(row-(side-1)/2)*.003,
                          (col-(side-1)/2)*.003],axis=1),np.eye(2))
    base = np.full(2*n,.08)
    for it in range(23):
        BT = B.transpose(0,2,1)*z[:,None,:]
        blocks = sp.bsr_matrix((BT@B,np.arange(m),np.arange(m+1)),shape=(5*m,5*m))
        lhs = (T@(blocks@J)).toarray()
        rhs = T@(BT@y[...,None]).ravel()+prior*mean
        lhs.flat[::lhs.shape[0]+1] += prior
        diff = x[p]-x[q]
        w = 3.5/np.sqrt(diff**2 + max(.018,.16*.6**it)**2)
        np.add.at(lhs,(p,p),w)
        np.add.at(lhs,(q,q),w)
        lhs[p,q] -= w
        lhs[q,p] -= w
        if it >= 6:
            excess = x[:2*n]-base
            smooth = max(.011,.14*.72**(it-6))
            wt = .76/(smooth**2 + np.maximum(excess,0)**2)
            P = wt[:,None]*G
            R = np.linalg.inv(np.eye(6)+G.T@P)
            penalty = np.diag(wt) - P@R@P.T
            lhs[:2*n,:2*n] += penalty
            rhs[:2*n] += penalty@np.full(2*n,.08)
        x = cho_solve(cho_factor(lhs,check_finite=False),rhs,check_finite=False)
        if it >= 6:
            base = .08+G@(R@(P.T@(x[:2*n]-.08)))
        r = (B@(J@x).reshape(m,5,1)).squeeze(-1)-y
        z = np.minimum(1,1.45/np.maximum(abs(r),1e-9))
        # A reverberating trace can spoil most frequencies while a slip
        # affects one. Estimate trace quality after clipping isolated slips.
        if it >= 3:
            cycles = iv[:,1::2]*(1e9/hertz)
            slip = (abs(r[:,1::2]) > 7) & (abs(abs(r[:,1::2])-cycles) < 5)
            z[:,1::2][slip] = 0
            r[:,1::2][slip] = 0
        energy = np.sum(np.minimum(r*r,16),axis=1)/np.maximum(1,valid.sum(1))
        z *= (1/(1+(energy/max(2.75,9*.76**it))**4))[:,None]
    u = np.maximum(x[:2*n].reshape(n,2),0.)
    return u/np.maximum(u.sum(axis=1,keepdims=True),1)
PY
