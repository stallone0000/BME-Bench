import numpy as np
from scipy.interpolate import CubicSpline


def precision(x):
    # Fit the spatial background on low-energy samples after common rejection.
    z = x-x.mean(1,keepdims=True)
    power = (z*z).sum(1)
    cov = np.cov(x[power < np.quantile(power,.84)].T)
    return np.linalg.inv(cov+.045*np.eye(len(cov))*cov.trace()/len(cov))


def register(x,waves,sites,positions,snippets):
    if not len(positions):
        return 0.
    # Compare waveform evidence across the full displacement range. Pool
    # bounded improvements over a diffuse background to limit artifact leverage.
    grid = np.arange(-30,31,1.5)
    clean(x,positions,snippets)
    p = precision(x)
    y = sites[:,1]
    bank = CubicSpline(y, waves, axis=2,bc_type='natural')(
        np.clip(y[None]-grid[:,None], y[0], y[-1])).transpose(2,0,1,3)
    bank = bank.reshape(-1,40,len(y))
    filt = bank@p
    filt /= np.sqrt((filt*bank).sum((1,2)))[:,None,None]
    design = filt[:,7:34:2].reshape(len(bank),-1).astype('f')
    samples = np.stack([snippets[:,7+i:34+i:2] for i in (-2,0,2)])
    response = samples.reshape(3*len(positions),-1) @ design.T
    peak = response.reshape(3,len(positions),len(grid),-1).max((0,3))
    norms = np.maximum(peak.max(1,keepdims=True),1.)
    loss = np.minimum(1., (1-peak/norms)*4)
    value = ((1-loss)*np.clip(norms-4,0,10)).sum(0)
    best = np.argmax(value)
    take = np.abs(grid-grid[best])<=3
    return np.average(grid[take],weights=np.exp((value[take]-value[best])/8))


def clean(x,positions,snippets):
    # Robust line cancellation in the Fourier domain. Fit the dominant
    # spatial mode in each narrow band and remove only coherent energy.
    from scipy.fft import rfft, irfft
    spec = rfft(x,axis=0)
    power = (abs(spec)**2).mean(1)
    from scipy.ndimage import median_filter, maximum_filter1d
    ratio = power[:3200]/np.maximum(1,median_filter(power[:3200],size=81))
    strong = (ratio>8)&(ratio==maximum_filter1d(ratio,13))
    for k in np.flatnonzero(strong):
        band = spec[max(0,k-13):k+14]
        _,_,vectors = np.linalg.svd(band,full_matrices=False)
        mode = vectors[0]
        band -= (band@mode.conj())[:,None]*mode
    result = irfft(spec,axis=0)
    snippets -= (x-result)[positions[:,None]+np.arange(-20,20)]
    x[:] = result

# Small dense products run on one thread so the other CPU can serve input.
from threadpoolctl import threadpool_limits
_blas_limit = threadpool_limits(limits=1, user_api='blas')
