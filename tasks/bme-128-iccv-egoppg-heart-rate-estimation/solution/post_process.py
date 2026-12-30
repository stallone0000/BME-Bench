import numpy as np
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter1d

def track(bvp,fs):
    z = hilbert(bvp)
    from model import carrier
    ph = carrier(z,fs)
    ph += np.unwrap(np.angle(gaussian_filter1d(z*np.exp(-1j*ph),.34*fs)))
    # Use a local carrier to reject harmonics without flattening ramps.
    coarse = gaussian_filter1d(ph,.48*fs)
    freq = np.clip(np.gradient(coarse)*fs/(2*np.pi),.72,2.8)
    t = np.arange(len(z))/fs
    estimates = []
    for i in range(2*fs,59*fs,2*fs):
        tau = t-t[i]
        weights = np.exp(-.5*(tau/(.47/freq[i]))**2)
        demod = np.sum(weights*z*np.exp(-2j*np.pi*freq[i]*tau))
        estimates.append(coarse[i]+np.angle(demod*np.exp(-1j*coarse[i])))
    return np.clip((np.array(estimates[2:])-estimates[:-2])*15/(2*np.pi),40,170)
