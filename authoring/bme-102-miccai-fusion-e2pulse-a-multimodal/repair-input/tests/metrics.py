import numpy as np
from scipy.signal import savgol_filter, find_peaks

names = 'wave slope spectrum timing registration rebound'.split()
pooled = np.array([.091,.0265,.0455,2.38,1.68,.0365])
local = np.array([.100,.0295,.057,3.50,2.85,.042])

def peaks(x):
    i = find_peaks(savgol_filter(x,11,3),distance=24,prominence=1.2)[0]
    return i[(i>=30)&(i<len(x)-30)]

def rms(x):
    return np.sqrt(np.mean(x*x))

def spec(x):
    windows = np.lib.stride_tricks.sliding_window_view(x,180)[::30]
    return abs(np.fft.rfft(windows*np.hanning(180))[:,2:28])

def contrast(x,i):
    return .5*(x[i-3]+x[i+3])-x[i]

def measure(y,d,p,h):
    a,b = peaks(p),peaks(y)
    z = p-y
    timing = 300.
    if len(a):
        dist = np.minimum(abs(a[:,None]-b),18)
        timing = (dist.min(0).mean()+dist.min(1).mean())*500/60
    grid = b[:,None]+np.arange(5,17)
    k = b+5+contrast(y,grid).argmax(1)
    s = spec(y)
    return np.array([rms(z),rms(np.diff(z)),rms(spec(p)-s)/rms(s),timing,
                     abs(h-d).mean()*1000/60,abs(contrast(z,k)).mean()]), [
                     float(abs(p).max()),float(abs(np.diff(p)).max()),abs(len(a)-len(b))]
