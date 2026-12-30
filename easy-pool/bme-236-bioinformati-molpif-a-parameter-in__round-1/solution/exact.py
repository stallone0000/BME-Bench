import ctypes as ct
from pathlib import Path
import numpy as np

lib=ct.CDLL(str(Path(__file__).with_name('sum.so')))
lib.reduce.restype=ct.c_double


def paths(c,n):
    return np.concatenate((c['history'][:,:,:n], c['xyz'][:,None,:n]),axis=1)


def posterior(c):
    n=len(c['obs'])
    h=len(c['prior'])
    path=paths(c,n)
    dist=np.linalg.norm(path[:,:,:,None]-path[:,:,None],axis=-1)
    idx=np.arange(n)
    dist[:,:,idx,idx]=1.
    effective=np.einsum('t,htab->hab',c['dwell'],dist**-6)**(-1/6)
    dev=(effective[:,None]-c['restraint'][:,None,None])/c['sd'][:,None,None]
    link=np.ascontiguousarray(np.where(abs(dev)<=2.5,-.5*dev**2,-np.inf))
    v=.009**float(c['time'])
    d=(1-v)*path[:,-1,None]/c['scale']-c['obs'][:,None]
    unary=np.ascontiguousarray(-.5*(d*d).sum(-1)/v+(1-v)*np.log(c['simplex'][:,c['kinds'][:n]]))
    rates=np.exp(-.5*(np.linalg.norm(path[:,:,:,None]-c['pocket'],axis=-1)-3.5)**2)
    dose=rates.sum(3)*c['dwell'][None,:,None]
    surv=np.exp(-dose.cumsum(1))
    sp=np.concatenate((np.ones_like(surv[:,:1]),surv,np.zeros_like(surv[:,:1])),axis=1)
    unary+=np.log(.06-.70*np.diff(sp,axis=1)[:,c['readout']])
    graph=np.ascontiguousarray(c['graph'][:n,:n],np.int32)
    m=np.zeros_like(unary)
    b=np.zeros_like(m)
    tr=np.zeros((h,1<<n,n,n))
    logp=np.log(c['prior'])
    for j in range(h):
        logp[j]+=lib.reduce(n,*(ct.c_void_p(x.ctypes.data) for x in (unary[j],link[j],graph,m[j],b[j],tr[j])))
    p=np.exp(logp-logp.max())
    p/=p.sum()
    return m*p[:,None,None],np.einsum('h,hij->ij',p,b),p,tr,np.isfinite(link)
