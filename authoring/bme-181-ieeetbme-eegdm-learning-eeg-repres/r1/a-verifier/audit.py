"""Independent small calibration exposures. Sum paths and condition in measurement space."""
from functools import lru_cache
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.special import softmax


def calibration(spec, rng):
    # Narrow-support acquisition programs permit exhaustive enumeration.
    spec["start"][:] = 0
    spec["start"][0,3],spec["start"][2,1] = .46,.54
    spec["duration"][:] = 0
    spec["duration"][...,1] = .35
    spec["duration"][...,4] = .65
    if len(spec["pattern"])>7:
        spec["duration"][:] = 0
        spec["duration"][0,...,3] = 1
        spec["duration"][1,...,4] = 1
    spec["jump"][:] = 0
    for k,a,b in np.ndindex(2,4,4):
        spec["jump"][k,a,b,(a+b+1+k)%4] = 1
    spec["masks"] &= rng.random(spec["masks"].shape)<.006
    spec["pattern"][0] = 0
    return spec


def paths(spec, n):
    d = spec["duration"]
    def clock(which, a, b, r):
        if r>1:
            yield a,r-1,1.
        else:
            for A in np.flatnonzero(spec["jump"][which,a,b]):
                for I in np.flatnonzero(d[which,A,b]):
                    yield A,I+1,spec["jump"][which,a,b,A]*d[which,A,b,I]
    def step(hist, w):
        if len(hist)==n:
            yield hist,np.log(w)
            return
        a,b,i,j,e = hist[-1]
        for A,I,wa in clock(0,a,b,i):
            for B,J,wb in clock(1,b,a,j):
                f = spec["flip"][a,b,B] if j==1 else 0.
                for E,we in [(e,1-f),(1-e,f)]:
                    if we:
                        yield from step(hist+[(A,B,I,J,E)],w*wa*wb*we)
    for a,b in zip(*np.nonzero(spec["start"])):
        for i,j,e in np.ndindex(5,5,2):
            w = spec["start"][a,b]*d[0,a,b,i]*d[1,b,a,j]*spec["relay"][a,b,e]
            if w:
                yield from step([(a,b,i+1,j+1,e)],w)


def reference(spec, y, x, q):
    F = spec["B"].reshape(160,12)
    n = len(x)

    @lru_cache(None)
    def design(t,b,e):
        v,c,i = np.where(spec["masks"][spec["pattern"][t]])
        R = spec["sigma"][v,c,None]**2*spec["rho"][v,c,None]**abs(i[:,None]-i)
        R *= (v[:,None]==v) & (c[:,None]==c)
        h = np.zeros((len(i)+12,16))
        for row,(vv,cc,ii) in enumerate(zip(v,c,i)):
            j = ii-spec["delay"][b,vv]
            if 0<=j<200:
                basis = spec["basis"][:,j]
                h[row,:12] = ((-1)**e * spec["gain"][vv] *
                              np.kron(spec["mix"][b,vv,cc],basis) @ F)
        h[:-12,12:] = spec["artifact"][v,c,i] @ spec["color"][b]
        h[-12:,:12] = np.sqrt(q)*np.eye(12)
        obs = np.r_[y[t,v,c,i],F.T@x[t].ravel()]
        return h,obs,block_diag(R,(1-q)*np.eye(12))

    @lru_cache(None)
    def joint(t,a,b,e,length):
        # Build the full covariance of standardized states recursively.
        K = np.eye(16*length)
        for r in range(1,length):
            j = 16*r
            K[j:j+16,:j] = spec["drift"][a,b,r-1]@K[j-16:j,:j]
            K[:j,j:j+16] = K[j:j+16,:j].T
        scale = block_diag(np.linalg.cholesky(spec["prior"][a]),np.eye(4))
        scale = np.kron(np.eye(length),scale)
        V = scale@K@scale.T
        H,obs,R = zip(*(design(p,b,e) for p in range(t,t+length)))
        H = block_diag(*H)
        z = np.concatenate(obs)
        C = cho_factor(H@V@H.T+block_diag(*R))
        f = cho_solve(C,z)
        idx = np.arange(16*length).reshape(length,16)[:,:12].ravel()
        U = V[idx]@H.T
        m = U@f
        Vc = V[np.ix_(idx,idx)]-U@cho_solve(C,U.T)
        ell = -.5*(z@f)-np.log(C[0].diagonal()).sum()
        return ell,m,Vc

    # Cache only episode Gaussians. Path probabilities are normalized
    # before accumulating the full posterior first and second moments.
    stats = []
    for path,lp in paths(spec,n):
        parts = []
        t = 0
        while t<n:
            a,b,i,j,e = path[t]
            length = min(i,j,n-t)
            z,u,V = joint(t,a,b,e,length)
            parts.append((slice(t*12,(t+length)*12),u,V))
            lp += z
            t += length
        stats.append((lp,path,parts))
    weights = softmax([row[0] for row in stats])
    m = np.zeros(n*12)
    M = np.zeros((n*12,n*12))
    clocks = np.zeros((n,5,5))
    for w,(_,path,parts) in zip(weights,stats):
        u = np.empty(n*12)
        for sl,mu,V in parts:
            u[sl] = mu
            M[sl,sl] += w*V
        m += w*u
        M += w*np.outer(u,u)
        for t,(_,_,i,j,_) in enumerate(path):
            clocks[t,i-1,j-1] += w
    C = (M-np.outer(m,m)).reshape(n,12,n,12)
    return m.reshape(n,12),np.stack([C[i,:,i] for i in range(n)]),np.stack(
        [C[i,:,i+1] for i in range(n-1)]),clocks
