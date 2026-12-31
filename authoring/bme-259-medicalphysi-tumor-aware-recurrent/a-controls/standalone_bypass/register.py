"""Independent pairwise phase correlation, outside the network."""
import numpy as np

def register(data):
    a,b = np.fft.fftn(data[0]), np.fft.fftn(data[1])
    cross = a*b.conj()
    corr = np.fft.ifftn(cross/np.maximum(abs(cross),1e-8)).real
    n = np.array(corr.shape)
    t = np.array(np.unravel_index(corr.argmax(),corr.shape))
    t = (t+n//2)%n-n//2
    return np.broadcast_to(t[:,None,None,None],(3,*n)).astype('f')
