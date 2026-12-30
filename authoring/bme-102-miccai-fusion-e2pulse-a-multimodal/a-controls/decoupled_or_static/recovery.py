import numpy as np
from scipy.signal import butter,sosfiltfilt

def extract(record):
    out=[]
    for tag in ('e','r'):
        y=record[tag+'_value']
        ok=record[tag+'_valid']
        a=record[tag+'_basis']
        x=np.array([np.linalg.lstsq(a[m],v[m],rcond=None)[0][0] if m.sum()>3 else np.nan for v,m in zip(y,ok)])
        p=np.flatnonzero(np.isfinite(x))
        out.append(np.interp(np.arange(len(x)),p,x[p]))
    return out

def reconstruct(data):
    e,r=data
    band=butter(3,[.55,7],fs=60, btype='bandpass',output='sos')
    def clean(x):
        y=sosfiltfilt(band,x)
        return y/y.std()
    x=.5*clean(np.cumsum(e))+.5*clean(np.interp(np.arange(len(e)),np.arange(0,len(e),2),r))
    d = np.zeros(5)
    from scipy.ndimage import gaussian_filter1d
    x = (x-x.mean())/x.std()
    return np.diff(x,prepend=x[0]), gaussian_filter1d(x,2.6,mode='nearest'), d
