import numpy as np
from scipy.signal import periodogram
def track(bvp,fs):
    f,p=periodogram(bvp,fs,nfft=16384)
    return np.full(27,np.clip(f[p.argmax()]*60,40,170))
