"""Direct RGB movie to pulse, local chrominance projection with overlap add."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.ndimage import gaussian_filter1d


def estimate(rgb):
    depth = -np.log(rgb)
    x = depth[:,1:5].mean((1,2))-depth[:,[0,5]].mean((1,2))
    pulse = np.zeros(len(x))
    for i in range(len(x)-59):
        a,b,c = (x[i:i+60]-x[i:i+60].mean(0)).T
        u,v = b-c, b+c-2*a
        pulse[i:i+60] += np.hanning(60)*(u+u.std()/max(v.std(),1e-12)*v)
    pulse = sosfiltfilt(butter(3,[.75,2.5],fs=30,btype='bandpass',output='sos'),pulse)
    rate = gaussian_filter1d(np.gradient(np.unwrap(np.angle(hilbert(pulse)))),15)*900/np.pi
    return np.column_stack([pulse/pulse.std(),np.clip(rate,45,150)])
