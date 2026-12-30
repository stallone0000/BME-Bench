import numpy as np


def EA_online(x, R, sample_num):
    """
    Parameters
    ----------
    x : numpy array
        sample of shape (num_channels, num_time_samples)
    R : numpy array
        current reference matrix (num_channels, num_channels)
    sample_num: int
        previous number of samples used to calculate R

    Returns
    ----------
    refEA : numpy array
        data of shape (num_channels, num_channels)
    """

    cov = np.cov(x)
    refEA = (R * sample_num + cov) / (sample_num + 1)
    return refEA


class Stream:
    def __init__(self):
        self.n = 0
        self.R = np.zeros((20,20))

    def step(self,packet):
        m = packet['modes']
        y = packet['y']-packet['pilot']
        y -= y@np.linalg.pinv(packet['aux'])@packet['aux']
        spec = np.fft.rfft(m.T@y)
        spec[:,:16] = spec[:,161:] = 0
        x = m@np.fft.irfft(spec)
        self.R = EA_online(x,self.R,self.n)
        self.n += 1
        d,u = np.linalg.eigh(self.R+np.eye(20))
        return x.astype(np.float32),np.ones_like(x),(u/np.sqrt(d))@u.T@x
