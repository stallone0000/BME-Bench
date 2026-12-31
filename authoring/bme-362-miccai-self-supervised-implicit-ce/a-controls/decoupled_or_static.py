import numpy as np
from scipy.ndimage import shift


def estimate(raw, valid, m0, offsets, navigator, calibration, sigma):
    # Independent fixed-width ridge inversion on navigator-registered data.
    pose = navigator.clip(-1.8,1.8)
    y = np.stack([shift(a,-t,order=1) for a,t in zip(raw,pose)])
    w = np.stack([shift(a.astype(float),-t,order=1) for a,t in zip(valid,pose)])
    mask = m0>0
    target = 1 - y[:,mask].T / np.maximum(w[:,mask].T*m0[mask,None],.01)
    mu, width = np.vstack(([0,1.45],calibration)).T
    b = 1/(1+(2*(offsets[:,None]-mu)/width)**2)
    bt = b.T[None,:,:]*(w[:,mask].T[:,None,:]>.8)
    prior = np.array([.64,.036,.054,.12])
    a = np.linalg.solve(bt@b + .12*np.eye(4), bt@target[...,None]+.12*prior[:,None])[...,0]
    a = a.clip([.5,0,0,0],[.85,.15,.15,.25])
    a[:,1:] *= np.minimum(1,(1-a[:,0])/(1e-10+a[:,1:].sum(1)))[:,None]
    p = np.zeros((*mask.shape,6))
    p[mask,:4] = a
    p[mask,5] = 1.45
    return p,pose
