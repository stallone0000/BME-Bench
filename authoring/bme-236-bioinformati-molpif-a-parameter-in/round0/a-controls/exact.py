import numpy as np
import ctypes as ct
from pathlib import Path
lib=ct.CDLL(str(Path(__file__).with_name('sum.so')))
lib.reduce.restype=ct.c_double

def posterior(c):
    n=len(c["obs"])
    x=c["xyz"][:,:n]/c["scale"]
    v=.009**float(c["time"])
    d=(1-v)*x[:,:,None,:]-c["obs"]
    logw=-.5*(d*d).sum(-1)/v + (1-v)*np.log(c["simplex"][:,c["kinds"][:n]].T)
    # Row and column centering factors are pose dependent.
    correction=np.log(c["prior"])
    for axis in (2,1):
        off=logw.max(axis,keepdims=True)
        correction+=off.sum((1,2))
        logw-=off
    w=np.ascontiguousarray(np.exp(logw))
    graph=np.ascontiguousarray(c["graph"][:n,:n],np.int32)
    mass=np.zeros_like(w)
    bond=np.zeros_like(w)
    suffix=np.zeros((len(w),1<<n))
    for h in range(len(w)):
        z=lib.reduce(n,*(ct.c_void_p(a.ctypes.data) for a in [w[h],graph,mass[h],bond[h],suffix[h]]))
        mass[h]/=z
        bond[h]/=z
        correction[h]+=np.log(z)
    p=np.exp(correction-correction.max())
    p/=p.sum()
    return mass*p[:,None,None],np.einsum("h,hij->ij",p,bond),p,w,suffix
