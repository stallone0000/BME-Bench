import numpy as np
from scipy.signal import find_peaks,savgol_filter

def peaks(x):
    p=find_peaks(savgol_filter(x,11,3),distance=24,prominence=1.2)[0]
    return p[(p>=30)&(p<len(x)-30)]

def spectrum(x):
    strips=np.lib.stride_tricks.sliding_window_view(x,180)[::30]
    return abs(np.fft.rfft(strips*np.hanning(180)))[:,2:28]

def scores(p,y,offset,d):
    a,b=peaks(p),peaks(y)
    dist=abs(a[:,None]-b)
    timing=(dist.min(axis=0,initial=18).mean()+dist.min(axis=1,initial=18).mean())*500/60 if len(a) else 300.
    P,Y=map(spectrum,(p,y))
    z=p-y
    rms=lambda x: np.sqrt(np.mean(x**2))
    # Local rebound contrast relative to the descending limb.
    anchors = b[:,None]+np.arange(5,17)
    def contrast(x,k):
        return .5*(x[k-3]+x[k+3])-x[k]
    which = np.argmax(contrast(y,anchors),axis=1)
    detail = np.mean(abs(contrast(z,b+5+which)))
    return [rms(z),rms(np.diff(z)),rms(P-Y)/rms(Y),timing,1000/60*np.mean(abs(offset-d)),detail], [abs(p).max(),abs(np.diff(p)).max(),abs(len(a)-len(b))]
