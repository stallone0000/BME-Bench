import numpy as np


def measure(est, ref, spikes, truth):
    if not np.all(np.isfinite(est)):
        raise ValueError('nonfinite calibration')
    dt = np.abs(truth[:,0,None]-truth[None,:,0])
    paired = ((dt <= 12) & (truth[:,1,None]!=truth[None,:,1])).any(axis=1)
    dist = np.full(len(truth),100)
    for u in range(len(ref)):
        times = np.sort(spikes[spikes[:,1]==u,0])
        if np.any(np.diff(times)<32):
            raise ValueError('refractory violation')
        mask = truth[:,1]==u
        if len(times):
            dist[mask] = np.min(abs(truth[mask,0,None]-times),axis=1)
    ok = dist<=6
    tp = ok.sum()
    return np.array([np.sum((est-ref)**2), np.sum(ref**2), len(truth)-tp, len(truth),
                     len(spikes)-tp,len(spikes),sum(paired & ~ok), paired.sum(),
                     dist[ok].sum(),tp],float)


def errors(counts):
    e,s,fn,g,fp,p,c,b,d,tp = counts
    return np.array([np.sqrt(e/s),fn/g,fp/p if p else 1,c/b,d/tp if tp else 7,
                     (fp+fn)/(g+fp)])
