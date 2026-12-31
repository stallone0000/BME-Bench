import numpy as np
from .alignment import simulate_drift

def precision(x):
    residual = x - np.median(x,axis=1,keepdims=True)
    energy = np.sum(residual**2,axis=1)
    cov = np.cov(x[energy < np.quantile(energy,.85)].T)
    return np.linalg.inv(cov+np.eye(len(cov))*cov.trace()*.05/len(cov))

def register(x,waves,sites,positions,snippets):
    if len(positions)==0:
        return 0.
    grid = np.arange(-30,31,1.)
    # Robust profile likelihood on whitened spatiotemporal snippets.
    y = notch(x)
    snippets -= (x-y)[positions[:,None]+np.arange(-20,20)]
    x = y
    q = precision(x)
    bank = np.stack([simulate_drift(waves.reshape(-1,16),probe_geometry=sites,step=-s)
                     for s in grid]).reshape(-1,40,16)
    f = bank@q
    f /= np.sqrt(np.sum(bank*f,axis=(1,2)))[:,None,None]
    design = f[:,9:32:2].reshape(len(bank),-1).astype('f')
    data = np.stack([snippets[:,9+i:32+i:2] for i in (-2,0,2)])
    corr = data.reshape(3*len(snippets),-1)@design.T
    scores = corr.reshape(3,len(snippets),len(grid),-1).max((0,3))
    best = np.max(scores,axis=1,keepdims=True)
    weight = np.minimum(best,24)**2
    loss = np.minimum(1-(scores/np.maximum(best,1))**2,.5)
    value = (weight*loss).sum(0)
    i = np.argmin(value)
    if 0<i<len(grid)-1:
        a,b,c=value[i-1:i+2]
        return grid[i]+.5*(a-c)/max(a+c-2*b,1.e-8)
    return grid[i]

def notch(x):
    from scipy.fft import rfft,irfft
    from scipy.ndimage import median_filter,maximum_filter1d
    f = rfft(x,axis=0)
    e = np.mean(abs(f[:3500])**2,axis=1)
    z = e/np.maximum(median_filter(e,65),1.)
    bad = maximum_filter1d(z,9)>7
    f[:3500][bad] = 0
    return irfft(f,axis=0)
