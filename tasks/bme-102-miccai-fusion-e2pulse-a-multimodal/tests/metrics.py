import numpy as np
from scipy.signal import savgol_filter, find_peaks

limits = np.array([[.182,.0635,.0425,1.075,.797,.0257],
                   [.237,.082,.0465,2,1.25,.032]])
axes = ['wave','slope','spectrum','timing','registration','rebound']

def peaks(x):
    a = find_peaks(savgol_filter(x,11,3),distance=24,prominence=1.2)[0]
    return a[(a>=30)&(a<len(x)-30)]

def spectrum(x):
    w = np.lib.stride_tricks.sliding_window_view(x,180)[::30]
    return abs(np.fft.rfft(w*np.hanning(180))[:,2:28])

def rms(x):
    return np.sqrt(np.mean(x*x))

def contrast(x,k):
    return .5*(x[k-3]+x[k+3])-x[k]

def score(y,E,R,D,p,e,r,d):
    z = p-y
    a,b = peaks(p),peaks(y)
    timing = 300.
    if len(a):
        distances = np.minimum(18,abs(a[:,None]-b))
        timing = (distances.min(0).mean()+distances.min(1).mean())*1000/120
    j = b[:,None]+np.arange(5,17)
    k = b+5+contrast(y,j).argmax(1)
    sy = spectrum(y)
    return np.array([np.hypot(rms(z),6*rms(r-R)),
                     np.hypot(rms(np.diff(z)),6*rms(e-E)),
                     rms(spectrum(p)-sy)/rms(sy),timing,
                     abs(d-D).mean()*1000/60,abs(contrast(z,k)).mean()]), [
                         float(abs(p).max()),float(abs(np.diff(p)).max()),abs(len(a)-len(b))]
