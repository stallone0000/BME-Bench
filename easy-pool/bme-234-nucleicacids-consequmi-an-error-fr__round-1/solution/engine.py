import ctypes as ct
from pathlib import Path
import numpy as np

lib = ct.CDLL(str(Path(__file__).with_name('kernels.so')))
def ptr(a):
    return ct.c_void_p(a.ctypes.data)

def evidence(sample):
    x = sample.features.astype(np.float64)
    a, b = x[:,[8,0,1,2,3]], x[:,[9,4,5,6,7]]
    s = 2*(a+b)+np.minimum(a,b)
    return s/s.sum(1, keepdims=True)

def reduce_panel(gapped, confidence, depths, k, paths):
    h = len(depths)
    bases = np.ascontiguousarray(gapped, dtype='S1')
    d = np.empty((len(gapped)-1,3), np.int32)
    lib.score(*bases.shape,h,ptr(bases),ptr(d))
    edit, length, shift = d.T.reshape(3,-1,h)
    q = 1.0-confidence[:-1]
    mass = np.log1p(q.sum(1)).reshape(-1,h)
    energy = np.log1p(np.square(q).sum(1)).reshape(-1,h)
    trust = 1/(1+np.exp((mass-mass.mean(0))/mass.std(0).clip(.05)))
    z = np.stack([np.log1p(edit)*trust,(edit==0)*trust,
                  np.arcsinh(length)*trust,np.log1p(abs(length))*trust,
                  np.log1p(shift)*trust,(shift==0)*trust,
                  mass,energy],axis=1).reshape(-1,4,2,h).transpose(0,1,3,2)
    z = np.ascontiguousarray(z)
    if paths is None or k != 3*paths.shape[1]:
        return z, np.arange(k)
    r = paths.shape[1]
    ends = np.ascontiguousarray(paths[:,[0,-1]], np.int32)
    if any(np.ptp(np.bincount(col,minlength=r)) for col in ends.T):
        return z, np.arange(k)

    # Absorb at the second observation in the first equal pair.
    first = np.where(shift[:,:-1] == 0, np.arange(1,h), h)
    stop = first.min(1,initial=h)
    horizon = np.minimum(stop[:,None], np.arange(h))
    frozen = np.take_along_axis(z, horizon[:,None,:,None], axis=2)
    both = np.concatenate((z, frozen), axis=2)
    centered = (both-both.mean(0))/both.std(0).clip(.15)
    scale = np.array([1.,.90,1.,1.33])
    a = (centered*scale[:,None,None]).reshape(len(z),-1)
    gram = np.ascontiguousarray(a@a.T/(4*h))
    ids = np.empty(k, np.int32)
    lib.design(len(z),r,ptr(ends),ptr(gram),ptr(ids),14,42000)
    return z,ids
