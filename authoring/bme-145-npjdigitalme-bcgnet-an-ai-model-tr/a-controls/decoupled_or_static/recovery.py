import numpy as np
from scipy import signal,integrate

def band(x,low,high):
    return signal.sosfiltfilt(signal.butter(4,[low,high],fs=500,btype='bandpass',output='sos'),x)

def force(pad,witness,preload):
    # Constant least squares reference cancellation followed by fixed filters.
    y=pad.astype(float)
    ref=witness.astype(float)
    mat=np.lib.stride_tricks.sliding_window_view(np.pad(ref,(20,0)),21).copy()
    h=band(mat.T,4,220).T
    w=np.linalg.solve(h.T@h+.001*np.eye(21), h.T@band(y,4,220))
    x=(y-mat@w)/np.interp(np.arange(len(y)),np.arange(len(preload))*125,preload)
    f=band(x,.10,.65)[::250]
    c=band(x,2.,23.)[::10]
    s=signal.resample_poly(band(x,35,190),4,5)
    return np.clip(f,-5,5),np.clip(c,-3,3),np.clip(s,-3,3)

def transfer(flow,cardiac):
    ts=np.arange(2*len(flow))*.25
    vol=integrate.cumulative_trapezoid(signal.resample_poly(flow,2,1),initial=0)
    v=signal.sosfiltfilt(signal.butter(3,.08,fs=4,btype='high',output='sos'),vol)
    peaks=signal.find_peaks(cardiac,height=np.percentile(cardiac,93),distance=22)[0]/50
    rr=np.diff(peaks)
    ok=(rr>.46)&(rr<1.55)
    hr=60/np.interp(ts,peaks[1:][ok],rr[ok])
    return np.clip(hr,30,180),np.clip((v-v.mean())/v.std(),-5,5)
