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
    rng=np.random.default_rng(78311)
    weights=[160.,40.,36.,85.]
    feats,target,costs,bw,k,g=terms(c,contacts,m,b,weights)
    h,l=draw(rng,8,p,w,f)
    arrays=[np.ascontiguousarray(a,np.float64) for a in (feats,target,costs,b)]
    arrays.extend(np.ascontiguousarray(a,np.int32) for a in (k,g,h,l))
    lib.optimize(len(b),len(p),feats.shape[2],ct.c_double(bw),
                 *(ct.c_void_p(a.ctypes.data) for a in arrays))
    return arrays[-2],arrays[-1]
