"""Bench instrument. Each window uses its own measured phase and zero initial voltage."""
import numpy as np
from scipy.signal import lfilter

FS = 500
LEADS = np.array([[1.,0.], [0.,1.], [-1.,1.], [-.5,-.5], [1.,-.5], [-.5,1.]])
M = np.zeros((12,8))
M[:6,:2] = LEADS
M[6:,2:] = np.eye(6)


def drive(eta, u, phase):
    """Return source drive in mV/s for all 299 transitions, (beats,12,299)."""
    c, shift, width, a, slope = eta
    offset = phase[:, :-1, None] - c - u[:, None, None]*shift
    delta = (offset + np.pi) % (2*np.pi) - np.pi
    force = -delta * np.exp(-0.5*(delta / width)**2)
    gains = M @ (a + u[:, None, None]*slope)
    return gains @ force.transpose(0, 2, 1)


def render(eta, u, phase):
    source = drive(eta, u, phase)
    return lfilter([1/FS], [1., -(1-1/FS)], np.pad(source, ((0,0),(0,0),(1,0))))
