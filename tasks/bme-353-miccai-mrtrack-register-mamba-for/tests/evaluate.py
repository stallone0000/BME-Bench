import numpy as np
from phantom import PITCH


def metrics(out, truth):
    # Trials x time x values, millimetres
    p = out[:,:,:2]
    q = truth*PITCH
    dist = np.linalg.norm(p-q, axis=-1)[:,1:]
    lag = np.diff(p-q,axis=1)
    lead = out[:,:-2,2:]-q[:,2:]
    k = (dist.size+9)//10
    return np.array([dist.mean(), np.sort(dist.ravel())[-k:].mean(),
                     np.sqrt(np.mean((lag**2).sum(-1))),
                     np.sqrt(np.mean((lead**2).sum(-1))),
                     np.quantile(np.abs(p[:,1:,1]-q[:,1:,1]),.8)])
