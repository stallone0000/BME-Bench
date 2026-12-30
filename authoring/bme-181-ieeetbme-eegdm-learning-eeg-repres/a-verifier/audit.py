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
        spec["duration"][0,...,4] = 1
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
        a,b,i,j,e,d0 = hist[-1]
        for A,I,wa in clock(0,a,b,i):
            for B,J,wb in clock(1,b,a,j):
                for E in range(2):
                    for D in range(d0,2):
                        if min(i,j)==1 or (E,D)==(e,d0):
                            yield from step(hist+[(A,B,I,J,E,D)],w*wa*wb)
    for a,b in zip(*np.nonzero(spec["start"])):
        for i,j,e in np.ndindex(5,5,2):
            w = spec["start"][a,b]*d[0,a,b,i]*d[1,b,a,j]*spec["relay"][a,b,e]
            if w:
                yield from step([(a,b,i+1,j+1,e,0)],w)


def reference(spec, y, x, q):
    F = spec["B"].reshape(160,12)
    n = len(x)

    @lru_cache(None)
    def design(t,b,e,d,k):
        v,c,i = np.where(spec["masks"][spec["pattern"][t]])
        R = spec["sigma"][v,c,None]**2*spec["rho"][v,c,None]**abs(i[:,None]-i)
        R *= (v[:,None]==v) & (c[:,None]==c)
        h = np.zeros((len(i)+12,16))
        for row,(vv,cc,ii) in enumerate(zip(v,c,i)):
            j = ii-spec["delay"][b,vv]
            if 0<=j<200:
                basis = spec["basis"][:,j]
                h[row,:12] = ((-1)**e * spec["gain"][vv] * spec["settle"][d,b,k,vv] *
                              np.kron(spec["backup" if d else "mix"][b,vv,cc],basis) @ F)
        h[:-12,12:] = spec["artifact"][v,c,i] @ spec["color"][b]
        h[-12:,:12] = np.sqrt(q)*np.eye(12)
        obs = np.r_[y[t,v,c,i],F.T@x[t].ravel()]
        return h,obs,block_diag(R,(1-q)*np.eye(12))

    @lru_cache(None)
    def joint(t,a,b,e,d,length):
        # Build the full covariance of standardized states recursively.
        K = np.eye(16*length)
        for r in range(1,length):
            j = 16*r
            K[j:j+16,:j] = spec["drift"][a,b,r-1]@K[j-16:j,:j]
            K[:j,j:j+16] = K[j:j+16,:j].T
        scale = block_diag(np.linalg.cholesky(spec["prior"][a]),np.eye(4))
        scale = np.kron(np.eye(length),scale)
        V = scale@K@scale.T
        H,obs,R = zip(*(design(p,b,e,d,p-t) for p in range(t,t+length)))
        H = block_diag(*H)
        z = np.concatenate(obs)
        C = cho_factor(H@V@H.T+block_diag(*R))
        f = cho_solve(C,z)
        idx = np.arange(16*length).reshape(length,16)[:,:12].ravel()
        U = V[idx]@H.T
        m = U@f
        Vc = V[np.ix_(idx,idx)]-U@cho_solve(C,U.T)
        ell = -.5*(z@f)-np.log(C[0].diagonal()).sum()
        if t+length==n:
            return ell,m,Vc,None
        # Joint probe law given retained samples and noisy target coordinates.
        W = np.hstack(spec["monitor"][a,b,:length])/np.sqrt(length)
        B = W@K@scale.T
        alpha = B@H.T
        center = alpha@f-spec["threshold"][a,b]
        noise = W@K@W.T+spec["jitter"][a,b]-alpha@cho_solve(C,alpha.T)
        cross = B[:,idx].T-U@cho_solve(C,alpha.T)
        return ell,m,Vc,conditional(center,noise,cross)

    @lru_cache(None)
    def interval(t,a,b,e,d,length,B,E,D,contact):
        ell,m,Vc,probe = joint(t,a,b,e,d,length)
        if probe is None:
            return ell,m,Vc
        flip = spec["flip"][a,b,B] if contact else 0.
        weights = np.array([(flip if E!=e^i else 1-flip)*int(D==(d|j))
                             for i,j in np.ndindex(2,2)])
        prob, corr, adj = probe
        z = weights@prob
        shift = weights@corr/z
        return ell+np.log(z),m+shift,Vc+np.einsum("k,kij->ij",weights,adj)/z-np.outer(shift,shift)


    # Cache only episode Gaussians. Path probabilities are normalized
    # before accumulating the full posterior first and second moments.
    stats = []
    for path,lp in paths(spec,n):
        parts = []
        t = 0
        while t<n:
            a,b,i,j,e,d = path[t]
            length = min(i,j,n-t)
            _,B,_,_,E,D = path[min(t+length,n-1)]
            z,u,V = interval(t,a,b,e,d,length,B,E,D,j==length)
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
        for t,(_,_,i,j,_,_) in enumerate(path):
            clocks[t,i-1,j-1] += w
    C = (M-np.outer(m,m)).reshape(n,12,n,12)
    return m.reshape(n,12),np.stack([C[i,:,i] for i in range(n)]),np.stack(
        [C[i,:,i+1] for i in range(n-1)]),clocks

def conditional(center,noise,cross):
    # Integrate the two independent normal innovations of the comparator.
    # The second innovation has analytic truncated moments at fixed first.
    from scipy.special import ndtr
    from numpy.polynomial.legendre import leggauss
    root = np.linalg.cholesky(noise)
    matrix = np.linalg.solve(root,cross.T).T
    cut = np.clip(-center[0]/root[0,0],-10,10)
    nodes,w = leggauss(72)
    def phi(x):
        return np.exp(-.5*x*x)/np.sqrt(2*np.pi)
    mass,first,second=[],[],[]
    for lo,hi in [(-10,cut),(cut,10)]:
        x = (nodes+1)*(hi-lo)/2+lo
        weight = w*(hi-lo)/2*phi(x)
        y = (-center[1]-root[1,0]*x)/root[1,1]
        for sign in [1,-1]:
            p = ndtr(sign*y)
            z = -sign*phi(y)
            mass.append(weight@p)
            first.append([weight@(p*x),weight@z])
            second.append([[weight@(p*(x*x-1)),weight@(x*z)],[weight@(x*z),weight@(y*z)]])
    return .98*np.array(mass)+.005,.98*np.array(first)@matrix.T,.98*matrix@np.array(second)@matrix.T
