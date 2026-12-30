import numpy as np
from scipy.signal import periodogram
def track(bvp,fs):
    f,p=periodogram(bvp,fs,nfft=16384)
    k=np.where((f>=.7)&(f<=2.8))[0]
    return np.full(27,60*f[k[np.argmax(p[k])]])
