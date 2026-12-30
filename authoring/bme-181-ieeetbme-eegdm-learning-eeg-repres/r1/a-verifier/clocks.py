"""Independent countdown audits on ordinary long recordings."""
import numpy as np
from scipy.special import logsumexp


def likelihoods(s, y, x, q):
    # Form the direct information for each retained electrode time series.
    n = len(x)
    F = s["B"].reshape(160,12)
    J = np.zeros((n,4,16,16))
    h = np.zeros((n,4,16))
    wave = np.einsum("ckd,kt->ctd",s["B"],s["basis"])
    for pat in range(3):
        rows = np.flatnonzero(s["pattern"]==pat)
        for v,c in np.ndindex(3,8):
            tt = np.flatnonzero(s["masks"][pat,v,c])
            if not len(tt) or not len(rows):
                continue
            # Count gaps in physical samples, including leading erasures.
            alpha = np.r_[0.,s["rho"][v,c]**np.diff(tt)]
            sigma = s["sigma"][v,c]*np.sqrt(1-alpha**2)
            X = np.zeros((4,len(tt),16))
            for b in range(4):
                times = tt - s["delay"][b,v]
                ok = (times>=0)&(times<200)
                X[b,ok,:12] = s["gain"][v]*np.einsum(
                    "c,ctd->td",s["mix"][b,v,c],wave[:,times[ok]])
                X[b,:,12:] = s["artifact"][v,c,tt]@s["color"][b]
            obs = y[rows,v,c][:,tt]
            Z = (X-alpha[None,:,None]*np.roll(X,1,axis=1))/sigma[None,:,None]
            d = (obs-alpha*np.roll(obs,1,axis=1))/sigma
            J[rows] += Z.transpose(0,2,1)@Z
            h[rows] += np.einsum("nt,bti->nbi",d,Z)

    # For each possible uninterrupted length construct the entire joint
    # covariance, then evaluate a single multivariate Gaussian integral.
    a,b,e = np.indices((4,4,2)).reshape(3,-1)
    scale = np.tile(np.eye(16),(32,1,1))
    scale[:,:12,:12] = np.linalg.cholesky(s["prior"])[a]
    sign = np.ones((32,16))
    sign[:,:12] = 1-2*e[:,None]
    G = J[:,b]*sign[:,:,None]*sign[:,None,:]
    l = h[:,b]*sign
    G[...,:12,:12] += q/(1-q)*np.eye(12)
    l[...,:12] += (x.reshape(n,-1)@F)[:,None,:]*np.sqrt(q)/(1-q)
    K = np.tile(np.eye(80),(32,1,1))
    for k in range(1,5):
        j = k*16
        K[:,j:j+16,:j] = s["drift"][a,b,k-1]@K[:,j-16:j,:j]
        K[:,:j,j:j+16] = K[:,j:j+16,:j].transpose(0,2,1)
    G = scale.transpose(0,2,1)@G@scale
    l = np.einsum("nbj,bji->nbi",l,scale)
    loge = np.empty((n,32,5))
    for k in range(5):
        m = 16*(k+1)
        V = K[:,:m,:m]
        Z = np.broadcast_to(np.linalg.inv(V),(n-k,32,m,m)).copy()
        for r in range(k+1):
            sl = slice(16*r,16*(r+1))
            Z[:,:,sl,sl] += G[r:r+n-k]
        u = np.concatenate([l[r:r+n-k] for r in range(k+1)],axis=-1)
        R = np.linalg.cholesky(Z)
        # Use a general batched solve for compatibility with older SciPy.
        z = np.linalg.solve(R,u[...,None])[...,0]
        loge[k:,:,k] = (.5*((z*z).sum(-1)-np.linalg.slogdet(V)[1])
                        -np.log(R.diagonal(axis1=-1,axis2=-2)).sum(-1))
    # Conditional log evidence, indexed by patch and age.
    loge[1:,:,1:] -= loge[:-1,:,:-1].copy()
    for k in range(1,5):
        loge[:k,:,k] = -np.inf
    return loge


def countdown(spec,y,x,q):
    loge = likelihoods(spec,y,x,q)
    # Expanded per-patch state (a,b,e,neural remaining,contact remaining,age).
    states = [(a,b,e,i,j,k) for a,b,e,i,j,k in np.ndindex(4,4,2,5,5,5)
              if max(i,j)+k<5]
    lookup = {u:m for m,u in enumerate(states)}
    n = len(states)
    initial = np.zeros(n)
    edges = []
    d = spec["duration"]
    def choices(which,a,b,i):
        if i:
            yield a,i-1,1.
        else:
            for u,r in np.ndindex(4,5):
                p = spec["jump"][which,a,b,u]*d[which,u,b,r]
                if p:
                    yield u,r,p
    for m,(a,b,e,i,j,k) in enumerate(states):
        if k==0:
            initial[m] = spec["start"][a,b]*spec["relay"][a,b,e]*d[0,a,b,i]*d[1,b,a,j]
        for A,I,p in choices(0,a,b,i):
            for B,J,r in choices(1,b,a,j):
                flip = spec["flip"][a,b,B] if not j else 0.
                age = k+1 if i and j else 0
                for E,z in ((e,1-flip),(1-e,flip)):
                    if z:
                        edges.append((m,lookup[A,B,E,I,J,age],p*r*z))
    old,new,w = map(np.asarray,zip(*edges))
    w = np.log(w)
    a,b,e,i,j,k = np.asarray(states).T
    obs = loge[:,8*a+2*b+e,k]
    f = np.full_like(obs,-np.inf)
    np.log(initial,out=f[0],where=initial>0)
    for t in range(len(x)):
        if t:
            np.logaddexp.at(f[t],new,w+f[t-1,old])
        f[t] += obs[t]
        f[t] -= logsumexp(f[t])
    back = np.zeros(n)
    H = np.zeros((len(x),5,5))
    for t in reversed(range(len(x))):
        logp = f[t]+back
        np.add.at(H[t],(i,j),np.exp(logp-logsumexp(logp)))
        if t:
            v = w+(back+obs[t])[new]
            back.fill(-np.inf)
            np.logaddexp.at(back,old,v)
            back -= back.max()
    return H
