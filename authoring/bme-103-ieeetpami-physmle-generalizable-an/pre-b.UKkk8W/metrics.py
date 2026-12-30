import numpy as np
import torch
from MyLoss import P_loss3


def evaluate(result, truth):
    rgb, beats, hr, rr, sat = result
    target, events, cardiac, respiration, oxygen = truth
    for v, ref in zip(result,truth):
        assert v.dtype == np.float64 and np.isfinite(v).all()
        if v is not beats:
            assert v.shape == ref.shape
    n = target.shape[1]
    assert beats.ndim == 1 and 2 <= len(beats) <= n/8
    assert beats.min() >= 0 and beats.max()<n and (np.diff(beats)>=8).all()
    assert (abs(rgb)<=.08).all() and rgb[1].std()>1e-6 and rgb[1,60:-60].std()>0
    assert hr.min()>=38 and hr.max()<=180 and rr.min()>=9 and rr.max()<=24
    assert sat.min()>=80 and sat.max()<=100
    def standardized(y):
        y = y[1,60:-60]
        return torch.tensor(y/y.std()).view(1,1,-1)
    loss = P_loss3()(standardized(target),standardized(rgb)).item()
    energy = np.linalg.norm((target-rgb)[:,60:-60])/np.linalg.norm(target[:,60:-60])
    def timing(x,y):
        x = x[(x>=60)&(x<n-60)]
        assert len(x)
        return np.minimum(abs(x[:,None]-y).min(axis=1)*1000/30,400).mean()
    latency = .5*(timing(beats,events)+timing(events,beats))
    return np.array([loss,energy,latency,abs(hr-cardiac).mean(),abs(rr-respiration).mean(),
                     abs(sat-oxygen).mean()]), np.array([abs(hr-cardiac).max(),
                     abs(rr-respiration).max(),abs(sat-oxygen).max()])
