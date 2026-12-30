"""Independent camera runner for 25-ROI signals."""
import numpy as np
from scipy import signal


def estimate(calibrated, centers, anchors):
    r,g,b = np.median(calibrated,axis=0).T
    pulse = 2*(g-b)
    pulse = signal.sosfiltfilt(signal.butter(3,[.5,5],fs=30,btype='bandpass',output='sos'),pulse)
    peaks = signal.find_peaks(pulse,distance=10,prominence=.7*pulse.std())[0]
    intervals = np.diff(peaks)/30
    t = peaks[1:]/30
    f = np.linspace(.15,.4,200)
    rr = f[signal.lombscargle(t,intervals-intervals.mean(),2*np.pi*f).argmax()]*60
    levels, hr = [], []
    for c in centers:
        zone = slice(c-90,c+90)
        levels.append(np.interp(r[zone].std()/b[zone].std(),anchors[::-1],[100,80]))
        hr.append(10*np.sum((peaks>=c-90)&(peaks<c+90)))
    return pulse,peaks,np.array(hr),np.full(len(hr),rr),np.array(levels)
