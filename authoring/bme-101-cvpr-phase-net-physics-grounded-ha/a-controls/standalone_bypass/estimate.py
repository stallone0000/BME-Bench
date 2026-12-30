"""Standalone clip estimator with a different entry point."""
import numpy as np
from scipy.signal import butter,sosfiltfilt,periodogram

def estimate(frames):
    color = np.nanmedian(np.where(frames[...,:3]>0,frames[...,:3]/frames[...,3:6],np.nan),axis=(1,2))
    x = -np.log(color[:,1]/np.sqrt(color[:,0]*color[:,2]))
    ok = np.flatnonzero(np.isfinite(x))
    trace = np.interp(np.arange(x.size),ok,x[ok])
    wave = sosfiltfilt(butter(3,[.73,4],btype='bandpass',output='sos',fs=30), trace)
    f,p = periodogram(wave,fs=30,nfft=4096)
    return wave/max(1e-9,wave.std()),60*f[np.argmax(p)]
