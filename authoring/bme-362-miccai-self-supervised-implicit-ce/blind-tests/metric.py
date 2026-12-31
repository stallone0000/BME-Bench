import numpy as np
import torch
from modules import spectrum, acquire
from phantom import DENSE, truth_z


def assess(scan, truth, outputs):
    raw, valid, m0, offsets, nav, cal, sd = scan
    p, pose, clean = truth
    a, t = outputs
    mask = m0 > 0
    if a.shape != p.shape or t.shape != pose.shape or not (np.isfinite(a).all() and np.isfinite(t).all()):
        raise ValueError('invalid fields')
    if np.any(a[~mask] != 0) or np.any(abs(t)>1.800001) or np.any(abs(t-nav)>.320001):
        raise ValueError('support or pose')
    b = a[mask]
    if (np.any(b < np.array([.5,0,0,0,-.32,1])-1e-6) or
        np.any(b > np.array([.85,.15,.15,.25,.32,2])+1e-6) or
        np.any(b[:,:4].sum(1)>1.000001)):
        raise ValueError('pool bounds')
    held = ~np.isin(DENSE, offsets)
    field = torch.from_numpy(a.copy())
    field[...,5][~torch.from_numpy(mask)] = 1.
    z = spectrum(field, torch.from_numpy(DENSE), torch.from_numpy(cal))
    if not torch.isfinite(z).all() or z.min() < -1e-6 or z.max() > 1.000001:
        raise ValueError('spectrum range')
    pred = acquire(z[~held], torch.from_numpy(m0), torch.from_numpy(t.copy())).numpy()
    dz = z.numpy()[held] - truth_z(p,DENSE[held],cal)
    grad = []
    for axis in (0,1):
        overlap = np.take(mask,range(1,mask.shape[axis]),axis) & np.take(mask,range(mask.shape[axis]-1),axis)
        grad.append(np.diff(dz,axis=axis+1)[:,overlap])
    roi = (clean > 0)
    def rms(x):
        return 1000*np.mean(x*x)**.5
    return np.array([rms(dz[:,mask]),rms(np.concatenate(grad,1)),
                     *(rms((a-p)[mask,k]) for k in (1,2,3)),rms((pred-clean)[roi])])
