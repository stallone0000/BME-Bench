import numpy as np
from scipy.special import erf
from core import SCALE
from interface import decode


def metrics(blocks, target, sigma):
    amp, sd, field, parts = decode(blocks)
    z, clean = target
    err = amp-z[:,:7]
    rat = amp[:,1:]/amp[:,:1]-z[:,1:7]/z[:,:1]
    u = err/sd
    crps = sd*(u*erf(u/np.sqrt(2))+(np.sqrt(2)*np.exp(-u*u/2)-1)/np.sqrt(np.pi))
    delta = (parts-clean)/sigma[:,None]
    rms = lambda a: np.sqrt(np.mean(a*a))
    return np.array([rms(err/SCALE),rms(rat*z[:,:1]/SCALE[1:]),rms((field-z[:,-3:])/[1,6,.1]),
                     rms(delta[1:]),rms(delta.sum(0)),np.mean(crps/SCALE)])
