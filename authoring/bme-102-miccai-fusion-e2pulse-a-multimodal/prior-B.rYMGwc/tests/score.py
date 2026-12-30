import numpy as np
from scipy.signal import savgol_filter, find_peaks

LIMIT = np.array([.182,.0635,.0425,1.075,.797,.0257])
GROUP = np.array([.237,.082,.0465,2.00,1.25,.032])
def peaks(x):
    i = find_peaks(savgol_filter(x,11,3),distance=24,prominence=1.2)[0]
    return i[(i>=30)&(i<len(x)-30)]

def spectrum(x):
    w = np.lib.stride_tricks.sliding_window_view(x,180)[::30]
    return np.abs(np.fft.rfft(w*np.hanning(180)))[:,2:28]

def contrast(x,k):
    return (x[k-3]+x[k+3])*.5-x[k]

def evaluate(p,out,truth):
    y,E,R,D = truth
    e,r,d = out
    z = p-y
    a,b = peaks(p),peaks(y)
    timing = 300.
    if len(a):
        delta = np.minimum(18,abs(a[:,None]-b))
        timing = (delta.min(0).mean()+delta.min(1).mean())*500/60
    k = b[:,None]+np.arange(5,17)
    marks = b+5+contrast(y,k).argmax(axis=1)
    sy = spectrum(y)
    mse = lambda x: np.mean(np.square(x))
    errors = [np.sqrt(mse(z)+36*mse(r-R)),np.sqrt(mse(np.diff(z))+36*mse(e-E)),
              np.sqrt(mse(spectrum(p)-sy)/mse(sy)),timing,np.mean(abs(d-D))*1000/60,
              abs(contrast(z,marks)).mean()]
    return np.array(errors),np.array([max(abs(p)),max(abs(np.diff(p))),abs(len(a)-len(b))])
