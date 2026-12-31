import numpy as np

def counts(d, truth, shift, events):
    t,j,g = truth.T
    close = np.diff(t) <= 10
    overlap = np.r_[close,False] | np.r_[False,close]
    hit = np.zeros(len(t),bool)
    err = 0.
    for unit in range(8):
        idx = np.flatnonzero(j==unit)
        pred = events[events[:,1]==unit]
        if len(pred) and len(idx):
            delta = abs(t[idx,None]-pred[None,:,0])
            k = delta.argmin(1)
            matched = delta.min(1)<=10
            hit[idx] = matched
            err += ((g[idx[matched]]-pred[k[matched],2])**2).sum()
    return np.array([len(t),len(events),hit.sum(),overlap.sum(),(hit&overlap).sum(),abs(d-shift),1,err])

def metrics(v):
    n,p,h,c,r,d,e,s = v
    return np.array([1-h/n,1-h/max(p,1),1-r/c,d/e,np.sqrt(s/h) if h else np.inf])
