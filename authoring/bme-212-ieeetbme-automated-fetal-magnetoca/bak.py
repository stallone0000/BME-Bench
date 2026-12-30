import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import map_coordinates, gaussian_filter1d


def interpolate(x, t):
    return np.stack([map_coordinates(axis, [t], order=3, mode='constant')
                     for axis in x.T],axis=-1)


def restore(x, fsd, adult):
    # Continuous alignment of vector complexes using multiaxis templates
    cutoff = 33 if adult else 48
    y = sosfiltfilt(butter(5,cutoff,fs=250,output='sos'),x,axis=0)
    amp = np.linalg.norm(y,axis=-1)
    centers = find_peaks(amp, distance=85 if adult else 64,
                         height=np.percentile(amp,98)*.56)[0].astype(float)
    if len(centers)<3:
        return y
    grid = np.arange(-48,92) if adult else np.arange(-32,55)
    short = np.arange(-9,10) if adult else np.arange(-6,7)
    for scale in [1,.28,.08]:
        temp = interpolate(y, centers[:,None]+short).mean(axis=0)
        shift = np.arange(-3,4)*scale
        test = interpolate(y, centers[:,None,None]+shift[:,None]+short)
        mx = (test*temp).sum((2,3))
        centers += shift[mx.argmax(1)]
    beats = interpolate(y, centers[:,None]+grid)
    valid = ((centers[:,None]+grid>=0)&(centers[:,None]+grid<=len(y)-1))
    template = beats.sum(0)/np.maximum(valid.sum(0)[:,None],1)
    idx = np.arange(len(y))
    tau = idx[None,:]-centers[:,None]-grid[0]
    prediction = interpolate(template,tau).sum(axis=0)
    # Estimate local signal variation left after synchronous averaging
    residual = y-prediction
    vari = gaussian_filter1d((residual**2).mean(1),2.5)
    nv = fsd**2 * (cutoff/125)*.91
    gain = np.clip(1-1.24*nv/(vari+1e-18),.03,.97)
    return prediction+gain[:,None]*residual


def recover(solver, field, r, lead, state):
    W = state
    inv = np.linalg.pinv(W@lead) @ W
    raw = (inv @ field.transpose(0,2,1)).transpose(0,2,1)
    sd = np.sqrt(np.diagonal(inv@np.cov(solver.noise.T)@inv.transpose(0,2,1),
                            axis1=1,axis2=2))
    out = raw.reshape(-1,2,3).copy()
    for i in range(2):
        fsd = np.repeat(np.sqrt((sd.reshape(-1,2,3)[:,i]**2).mean(1)),250)
        out[:,i] = restore(out[:,i],fsd,i==1)
    return out.reshape(*field.shape[:2],2,3)
