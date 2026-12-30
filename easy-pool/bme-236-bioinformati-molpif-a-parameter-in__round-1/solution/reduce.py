import ctypes as ct
import numpy as np
from scipy.special import gammaln, digamma
from .exact import lib, paths


def draw(rng,size,p,tr):
    n=tr.shape[-1]
    h=np.searchsorted(np.cumsum(p),(np.arange(size)+rng.random(size))/size)
    a=np.zeros(size,int)
    mask=a.copy()
    rows=[]
    for i in range(n):
        t=tr[h,mask,a]
        s=t.cumsum(1)
        a=(s<=s[:,-1:]*rng.random((size,1))).sum(1)
        rows.append(a)
        mask|=1<<a
    return h,np.array(rows).T


def features(c,contacts,m,b):
    n=len(b)
    x=paths(c,n)
    radial=np.exp(-.5*(np.linalg.norm(x[:,:,:,None]-c['pocket'],axis=-1)-3.5)**2)
    radial[:,-1]=contacts[:,:n]
    rates=radial*c['dwell'][None,:,None,None]
    hazard=rates.sum(-1,keepdims=True)
    event=np.exp(hazard-np.cumsum(hazard,axis=1))*(-np.expm1(-hazard))*rates/np.maximum(hazard,1e-300)
    event=event.transpose(0,2,1,3).reshape(len(m),n,-1)
    def scaled(values,w):
        values=values-values[0,0]
        mean=np.einsum('hia,had->id',m,values)
        var=np.einsum('hia,hiad->',m,(values[:,None]-mean[:,None])**2)
        return values*np.sqrt(w/max(var,1e-8))
    k=c['kinds'][:n]
    f=np.concatenate([scaled(x[:,-1],105.),scaled(contacts[:,:n],60.)],axis=-1)
    f=f.reshape(-1,f.shape[-1])
    gram=f@f.T
    # Event features in distinct type blocks are orthogonal.
    e=event.reshape(len(m)*n,-1)
    types=np.tile(k,len(m))
    ev=(e@e.T)*(types[:,None]==types)
    w=m.transpose(1,0,2).reshape(n,-1)
    spread=w@np.diag(ev)-(w@ev*w).sum(1)
    gram+=ev*(48./max(1e-8,spread.sum()))
    linear=np.diag(gram)-16*(w@gram)
    prob=m.sum(0)@np.eye(13)[k]
    alpha=.64*np.arange(9)/8+.36/13
    beta=.64*prob[:,:,None]+.36/13
    costs=gammaln(beta)-gammaln(alpha)+(alpha-beta)*digamma(alpha)
    scale=(prob*costs[:,:,8]+(1-prob)*costs[:,:,0]).sum()
    costs*=64*30./max(scale,1e-8)
    bw=30./max((b*(1-b)).sum(),1e-8)
    return gram,linear,costs,bw,k,c['graph'][:n,:n]


def compress(c,contacts,m,b,p,tr,ok):
    rng=np.random.default_rng(78311)
    h,l=draw(rng,3072,p,tr)
    gram,linear,costs,bw,k,g=features(c,contacts,m,b)
    arrays=[np.ascontiguousarray(a,np.float64) for a in (gram,linear,costs,b)]
    arrays.extend(np.ascontiguousarray(a,np.int32) for a in (k,g,h,l))
    chosen=np.empty(8,np.int32)
    lib.optimize(len(b),len(p),len(h),ct.c_double(bw),
                 *(ct.c_void_p(a.ctypes.data) for a in arrays+[chosen]))
    h=np.ascontiguousarray(h[chosen],np.int32)
    l=np.ascontiguousarray(l[chosen],np.int32)
    lib.polish(len(b),len(p),ct.c_double(bw),
               *(ct.c_void_p(a.ctypes.data) for a in arrays[:-2]+[h,l,ok]))
    return h,l
