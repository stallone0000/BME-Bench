import ctypes as ct
import numpy as np
from scipy.special import gammaln, digamma
from .exact import lib


def draw(rng, size, p, w, f):
    h=rng.choice(len(p),size,p=p)
    n=w.shape[1]
    l=np.empty((size,n),np.int32)
    slots=np.arange(n)
    mask=np.zeros(size,int)
    for a in range(n):
        nxt=mask[:,None]|(1<<slots)
        prob=w[h,a]*f[h[:,None],nxt]*(nxt!=mask[:,None])
        cum=prob.cumsum(1)
        i=(cum < cum[:,-1:]*rng.random((size,1))).sum(1)
        l[np.arange(size),i]=a
        mask|=1<<i
    return h.astype(np.int32),l


def terms(c,contacts,m,b,weights):
    n=len(b)
    def scaled(x,weight):
        target=np.einsum('hia,had->id',m,x)
        spread=np.einsum('hia,had->',m,x*x)-(target**2).sum()
        scale=np.sqrt(weight/max(spread,1e-8))
        return x*scale,8*target*scale
    xyz,tx=scaled(c['xyz'][:,:n],weights[0])
    con,tc=scaled(contacts[:,:n],weights[3])
    feats=np.concatenate([xyz,con],axis=2)
    target=np.concatenate([tx,tc],axis=1)
    k=c['kinds'][:n]
    prob=m.sum(0)@np.eye(13)[k]
    alpha=.64*np.arange(9)/8+.36/13
    beta=.64*prob[:,:,None]+.36/13
    costs=gammaln(beta)-gammaln(alpha)+(alpha-beta)*digamma(alpha)
    scale=(prob*costs[:,:,8]+(1-prob)*costs[:,:,0]).sum()
    costs*=64*weights[1]/max(scale,1e-8)
    bw=weights[2]/max((b*(1-b)).sum(),1e-8)
    return feats,target,costs,bw,k,c['graph'][:n,:n]


def compress(c,contacts,m,b,p,w,f):
    # Exact chain-rule posterior draws. Herding followed by coordinate exchange
    # over the entire candidate set, including the nonlinear type discrepancy.
    rng=np.random.default_rng(360702)
    size=1536
    h,l=draw(rng,size,p,w,f)
    n=len(b)
    feats,target,costs,bw,k,g=terms(c,contacts,m,b,[180.,35.,35.,85.])
    rows=np.arange(n)
    types=k[l]
    F=np.hstack((feats[h[:,None],l].reshape(size,-1),
                 np.sqrt(bw)*g[l[:,:,None],l[:,None,:]].reshape(size,-1)))
    goal=np.r_[target.ravel(),np.sqrt(bw)*8*b.ravel()]
    norm=np.einsum('ij,ij->i',F,F)
    best=np.inf
    for start in range(3):
        hist=np.zeros((n,13),int)
        residual=-goal.copy()
        indices=[]
        for epoch in range(8):
            changed=False
            for i in rng.permutation(8) if epoch else range(8):
                if epoch:
                    prev=indices[i]
                    hist[rows,types[prev]]-=1
                    residual-=F[prev]
                if not epoch and i==0 and start:
                    sel=rng.integers(size)
                else:
                    D=costs[rows[:,None],np.arange(13),hist+1]-costs[rows[:,None],np.arange(13),hist]
                    errors=norm+2*(F@residual)+D[rows,types].sum(1)
                    sel=errors.argmin()
                if epoch:
                    changed|=prev!=sel
                    indices[i]=sel
                else:
                    indices.append(sel)
                hist[rows,types[sel]]+=1
                residual+=F[sel]
            if epoch and not changed:
                break
        score=residual@residual+costs[rows[:,None],np.arange(13),hist].sum()
        if score<best:
            best=score
            result=h[indices],l[indices]
    return result
