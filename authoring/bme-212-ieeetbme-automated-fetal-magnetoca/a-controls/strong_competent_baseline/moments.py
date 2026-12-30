import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfreqz
from scipy.ndimage import gaussian_filter1d


def restore(x, fsd, adult):
    # Redundant multiband, noise-calibrated local Wiener estimates.
    cuts = [7,15,26,38] if adult else [9,19,34,54]
    prev = np.zeros_like(x)
    last = 0
    total = np.zeros_like(x)
    for cutoff, width in zip(cuts,[6,4,2.5,1.6]):
        sos = butter(4,cutoff,fs=250,output='sos')
        filtered = sosfiltfilt(sos,x,axis=0)
        resp = abs(sosfreqz(sos)[1])**2
        band = filtered-prev
        noise = fsd**2*np.mean((resp-last)**2)
        power = gaussian_filter1d(np.mean(band**2,axis=-1),width)
        gain = np.clip(1-1.25*noise/(power+1e-18),.08,1.)
        total += band*gain[:,None]
        prev,last = filtered,resp
    return total

def recover(solver, field, r, lead, state):
    W = state
    inv = np.linalg.pinv(W@lead) @ W
    raw = (inv @ field.transpose(0,2,1)).transpose(0,2,1)
    sd = np.sqrt(np.diagonal(inv@np.cov(solver.noise.T)@inv.transpose(0,2,1),
                            axis1=1,axis2=2))
    out = raw.reshape(-1,2,3).copy()
    for i in range(2):
        fsd = np.repeat(np.sqrt((sd.reshape(-1,2,3)[:,i]**2).mean(1)),250)
        out[:,i] = restore(out[:,i],fsd,i==1)
    return out.reshape(*field.shape[:2],2,3)
