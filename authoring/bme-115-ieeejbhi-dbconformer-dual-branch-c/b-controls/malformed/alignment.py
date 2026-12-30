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


KIND='malformed'
import numpy as np

def project(x,modes):
    spectrum = np.fft.rfft(modes.T@x)
    spectrum[:, :16] = 0
    spectrum[:,161:] = 0
    return modes@np.fft.irfft(spectrum)


def recover(y,valid,modes,pilot,aux,basis,sigma):
    if KIND=='static':
        return project(np.where(valid,np.clip(y-pilot,-14,14),0),modes),np.ones_like(y)
    x = np.zeros_like(y)
    gain = np.ones_like(y)
    residual = y-pilot
    design = np.empty((20,27,1024))
    design[:,9:] = (aux[:,None]*basis).reshape(18,-1)
    for j in range(32):
        scale = np.maximum(2*sigma,10*.76**j)
        w = valid/np.sqrt(1+(residual/scale)**2)
        design[:,:9] = basis*(pilot+x)[:,None]
        wd = w[:,None]*design
        lhs = wd@design.transpose(0,2,1)
        c = np.linalg.solve(lhs+np.eye(27)*.05,wd@y[:,:,None])[:,:,0]
        gain = c[:,:9].clip(.5,1.55)@basis
        clean_y = y-gain*pilot-c[:,9:]@design[0,9:]
        for _ in range(4):
            x += .54*project(w*gain*(clean_y-gain*x),modes)
        residual = clean_y-gain*x
    return x,gain


class Stream:
    def __init__(self):
        self.n,self.R = 0,0

    def step(self,packet):
        x,gain = recover(**packet)
        self.R = EA_online(x,self.R,self.n)
        self.n += 1
        d,u = np.linalg.eigh(np.eye(20)+self.R)
        return x,gain,(u*d**-.5)@u.T@x
KIND = 'static'
old = Stream.step
def corrupt(self, packet):
    x, g, z = old(self, packet)
    z[0,0] = np.nan
    return x,g,z
Stream.step = corrupt
