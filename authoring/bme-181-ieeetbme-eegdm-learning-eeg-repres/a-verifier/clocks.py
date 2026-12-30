"""Unrestricted-duration check, using full stacked precision and a renewal graph."""
import numpy as np
from scipy.special import ndtr,logsumexp
from scipy.sparse import csr_matrix
from numpy.polynomial.legendre import leggauss


def probe(mu,V):
    # Conditional truncation of independent innovations. Return unnormalized
    # moments of the innovations and the mass of each readout pattern.
    L = np.linalg.cholesky(V)
    cut = np.clip(-mu[...,0]/L[...,0,0],-10,10)
    z,w = leggauss(96)
    def phi(x):
        return np.exp(-.5*x*x)/np.sqrt(2*np.pi)
    rows = []
    for lo,hi in [(-10,cut),(cut,10)]:
        x = (hi-lo)[...,None]*(z+1)/2 + np.asarray(lo)[...,None]
        wt = phi(x)*w*(hi-lo)[...,None]/2
        y = -(mu[...,1,None]+x*L[...,1,0,None])/L[...,1,1,None]
        for sign in (1,-1):
            p = ndtr(sign*y)
            f = -sign*phi(y)
            rows.append(np.stack([(wt*u).sum(-1) for u in
                         [p,x*p,f,(x*x-1)*p,x*f,x*f,y*f]],-1))
    vals = .98*np.stack(rows,-2)
    mass = vals[...,0]+.005
    return L,mass,vals[...,1:3]/mass[...,None],(vals[...,3:]/mass[...,None]).reshape(mass.shape+(2,2))


def integrals(s,y,x,q):
    n = len(x)
    F = s['B'].reshape(160,12)
    a,b,d,e = np.indices((4,4,2,2)).reshape(4,-1)
    J = np.zeros((n,3,4,2,16,16))
    h = np.zeros((n,3,4,2,16))
    phi = np.einsum('ckd,kt->ctd',s['B'],s['basis'])
    for pat,v,c in np.ndindex(3,3,8):
        rows = np.flatnonzero(s['pattern']==pat)
        tt = np.flatnonzero(s['masks'][pat,v,c])
        if not len(tt) or not len(rows):
            continue
        alpha = np.r_[0.,s['rho'][v,c]**np.diff(tt)]
        sigma = s['sigma'][v,c]*np.sqrt(1-alpha**2)
        X = np.zeros((4,2,len(tt),16))
        for i,j in np.ndindex(4,2):
            times = tt-s['delay'][i,v]
            keep = (times>=0)&(times<200)
            bank = s['backup' if j else 'mix']
            X[i,j,keep,:12] = s['gain'][v]*np.einsum(
                'c,ctd->td',bank[i,v,c],phi[:,times[keep]])
            X[i,j,:,12:] = s['artifact'][v,c,tt]@s['color'][i]
        obs = y[rows,v,c][:,tt]
        Z = (X-alpha[:,None]*np.roll(X,1,axis=2))/sigma[:,None]
        data = (obs-alpha*np.roll(obs,1,axis=1))/sigma
        J[rows,v] += Z.swapaxes(-2,-1)@Z
        h[rows,v] += np.einsum('nt,bdti->nbdi',data,Z)

    T = np.tile(np.eye(16),(64,1,1))
    T[:,:12,:12] = np.linalg.cholesky(s['prior'])[a]
    K = np.tile(np.eye(80),(64,1,1))
    G = np.zeros((n,64,80,80))
    u = np.zeros((n,64,80,1))
    for k in range(min(n,5)):
        l = 16*k
        m = l+16
        sl = slice(l,m)
        if k:
            K[:,sl,:l] = s['drift'][a,b,k-1]@K[:,l-16:l,:l]
            K[:,:l,sl] = K[:,sl,:l].transpose(0,2,1)
        prec = G[:n-k,:,sl,sl]
        vector = u[:n-k,:,sl,0]
        prec[:,:,:12,:12] = np.eye(12)*q/(1-q)
        vector[:,:,:12] = (x[k:].reshape(n-k,-1)@F)[:,None,:]*np.sqrt(q)/(1-q)
        for v in range(3):
            gain = np.ones((64,16))
            gain[:,:12] = ((1-2*e)*s['settle'][d,b,k,v])[:,None]
            prec += J[k:,v][:,b,d]*gain[:,:,None]*gain[:,None,:]
            vector += h[k:,v][:,b,d]*gain
        prec[:] = T.transpose(0,2,1)@prec@T
        vector[:] = np.einsum('nij,pni->pnj',T,vector)
        prior = K[:,:m,:m]
        A = G[:n-k,:,:m,:m]+np.linalg.inv(prior)
        rhs = u[:n-k,:,:m]
        cov = np.linalg.inv(A)
        mean = cov@rhs
        logp = .5*((rhs*mean).sum((-1,-2))-np.linalg.slogdet(prior)[1]-np.linalg.slogdet(A)[1])
        W = s['monitor'][a,b,:k+1].transpose(0,2,1,3).reshape(64,2,m)/np.sqrt(k+1)
        R = cov@W.transpose(0,2,1)
        L,pr,bias,delta = probe((W@mean)[...,0]-s['threshold'][a,b],W@R+s['jitter'][a,b])
        link = (R@np.linalg.inv(L).swapaxes(-2,-1)).reshape(n-k,64,k+1,16,2)
        C = T[:,None,:12]
        link = C@link
        mu = C@mean.reshape(n-k,64,k+1,16,1)
        part = C@np.stack([cov[:,:,j:j+16,j:j+16] for j in range(0,m,16)],2)@C.swapaxes(-2,-1)
        lag = None
        if k:
            lag = C@np.stack([cov[:,:,j:j+16,j+16:j+32] for j in range(0,l,16)],2)@C.swapaxes(-2,-1)
        yield logp,pr,mu,part,lag,link,bias,delta


def graph(s):
    # Each graph edge carries the digital word that preceded commutation.
    def options(t,a,b,i):
        if i:
            return [(a,i-1,1.)]
        return [(A,I,w) for A,I in np.ndindex(4,5)
                if (w:=s['jump'][t,a,b,A]*s['duration'][t,A,b,I])>0]
    def idx(a,b,d,e,i,j):
        return ((((a*4+b)*2+d)*2+e)*5+i)*5+j
    edges=[]
    for a,b,d,e,i,j in np.ndindex(4,4,2,2,5,5):
        if min(i,j):
            continue
        old = idx(a,b,d,e,i,j)
        for A,I,wa in options(0,a,b,i):
            for B,J,wb in options(1,b,a,j):
                flip = s['flip'][a,b,B] if j==0 else 0.
                for r,t in np.ndindex(2,2):
                    for E,w in [(e^r,1-flip),(1^e^r,flip)]:
                        if w:
                            edges.append((old*4+2*r+t,idx(A,B,d|t,E,I,J),wa*wb*w))
    return [np.asarray(u) for u in zip(*edges)]


def reduce_log(ix,w,size):
    hi = np.full(size,-np.inf)
    np.maximum.at(hi,ix,w)
    use = np.isfinite(w)
    bins = np.bincount(ix[use],np.exp(w[use]-hi[ix[use]]),minlength=size)
    return hi+np.log(bins,where=bins>0,out=np.zeros_like(hi))


def reference(s,y,x,q):
    n = len(x)
    a,b,d,e,i,j = np.indices((4,4,2,2,5,5)).reshape(6,-1)
    ns = len(i)
    label = np.arange(ns)//25
    k = np.minimum(i,j)
    end = (np.arange(ns)-6*k)[:,None]*4+np.arange(4)
    old,new,w = graph(s)
    w = np.log(w)
    weights = s['start'][a,b]*s['relay'][a,b,e]*(1-d)*s['duration'][0,a,b,i]*s['duration'][1,b,a,j]
    blocks = list(integrals(s,y,x,q))
    ell = np.zeros((n,5,64,4))
    for l,(z,pr,*_) in enumerate(blocks):
        ell[:n-l,l] = z[...,None]+np.log(pr)
    age = np.minimum(n-1-np.arange(n)[:,None],k)
    cost = ell[np.arange(n)[:,None],age,label]
    forward = np.full((n,ns),-np.inf)
    np.log(weights,where=weights>0,out=forward[0])
    children = np.full((n+1,ns*4),-np.inf)
    back = np.empty_like(forward)
    children[n] = 0.
    for t in range(1,n):
        ix = np.flatnonzero(k<t)
        row = t-1-k[ix]
        val = forward[row,ix,None]+cost[row,ix]
        out = reduce_log(end[ix].ravel(),val.ravel(),ns*4)
        forward[t] = reduce_log(new,w+out[old],ns)
    for t in reversed(range(n)):
        val = cost[t]+children[t+1+age[t,:,None],end]
        back[t] = logsumexp(val,axis=-1)
        if t:
            children[t] = reduce_log(old,w+back[t,new],ns*4)
    total = logsumexp(back[0]+forward[0])
    H = np.zeros((n,5,5))
    freq = np.zeros((n,5,64,4))
    lag = np.zeros((n-1,12,12))
    # End-weighted mean and the expectation conditional on a fresh episode.
    endsum = np.zeros((n+1,ns*4,12))
    begin = np.zeros((n,ns,12))
    for t in range(n):
        cut = t+1+age[t,:,None]
        v = children[cut,end]+cost[t]
        joint = np.exp(v+forward[t,:,None]-total)
        given = np.exp(v-back[t,:,None])
        np.add.at(freq[t],(age[t],label),joint)
        for l,(_,_,mu,_,_,R,g,_) in enumerate(blocks[:n-t]):
            use = np.flatnonzero(age[t]==l)
            for pos in (0,-1):
                val = mu[t,:,pos,:,0][:,None]+g[t]@R[t,:,pos].swapaxes(-2,-1)
                if pos==0:
                    begin[t,use] = np.einsum('nu,nuv->nv',given[use],val[label[use]])
                else:
                    np.add.at(endsum[t+l+1],end[use],joint[use,:,None]*val[label[use]])
            ix = k>=l
            np.add.at(H[t+l],(i[ix]-l,j[ix]-l),joint[ix].sum(1))
    for t in range(1,n):
        trans = np.exp(w+back[t,new]-children[t,old])
        kernel = csr_matrix((trans,(old,new)),shape=(ns*4,ns))
        lag[t-1] = endsum[t].T@(kernel@begin[t])
    m = np.zeros((n,12))
    second = np.zeros((n,12,12))
    for l,(_,_,mu,S,L,R,g,D) in enumerate(blocks):
        for word in range(4):
            w = freq[:n-l,l,:,word,None,None]
            u = g[:,:,word,None,:,None]
            V = D[:,:,word,None]-u@u.swapaxes(-2,-1)
            avg = mu+R@u
            for r in range(l+1):
                sl = slice(r,r+n-l)
                m[sl] += (w*avg[:,:,r]).sum(1)[...,0]
                for f in range(min(l-r,1)+1):
                    base = L[:,:,r] if f else S[:,:,r]
                    cov = base+R[:,:,r]@V[:,:,0]@R[:,:,r+f].swapaxes(-2,-1)
                    raw = cov+avg[:,:,r]@avg[:,:,r+f].swapaxes(-2,-1)
                    (lag if f else second)[sl] += (w*raw).sum(1)
    return m,second-m[:,:,None]*m[:,None],lag-m[:-1,:,None]*m[1:,None],H
