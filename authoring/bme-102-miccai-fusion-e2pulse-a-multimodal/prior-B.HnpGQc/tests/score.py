import numpy as np
from scipy.signal import find_peaks,savgol_filter

axes=['wave','slope','spectrum','timing','registration','rebound']
bounds=np.array([
    [.091, .0265, .0455, 2.38, 1.68, .0365],
    [.100, .0295, .057, 3.50, 2.85, .042],
])

def rms(x):
    return np.mean(x*x)**.5

def spectrum(x):
    windows=np.lib.stride_tricks.sliding_window_view(x,180)[::30]
    return abs(np.fft.rfft(windows*np.hanning(180))[:,2:28])

def peaks(x):
    p=find_peaks(savgol_filter(x,11,3),distance=24,prominence=1.2)[0]
    return p[(30<=p)&(p<930)]

def contrast(x,k):
    return (x[k-3]+x[k+3])/2-x[k]

def measure(y,p,d,h):
    z=p-y
    a,b=peaks(p),peaks(y)
    assert len(b)
    timing=300.
    if len(a):
        dist=np.minimum(abs(a[:,None]-b),18)
        timing=(dist.min(0).mean()+dist.min(1).mean())*.5*1000/60
    ks=b[:,None]+np.arange(5,17)
    k=b+5+contrast(y,ks).argmax(1)
    s=spectrum(y)
    return [rms(z),rms(np.diff(z)),rms(spectrum(p)-s)/rms(s),timing,
            np.mean(abs(d-h))*1000/60,np.mean(abs(contrast(z,k)))], [max(abs(p)),max(abs(np.diff(p))),abs(len(a)-len(b))]
