"""Multimodal data terms with a NumPy backend."""
import numpy as np
from scipy.special import expit

glob_smoothwidth = 20.0


def sigmoid_binarize(x, th):
    # smooth heaviside function using a sigmoid
    K = glob_smoothwidth
    return expit(K*(x-th))


def smoothheaviside(u, th):
    return sigmoid_binarize(u, th)


def mse(x,y,w=1.0):
    return np.mean((x-y)**2 *w)


def phimse(x,y,phi):
    return np.mean(((x-y)*phi)**2)

def dice(T, P):
    # x is prediction (pos, neg), y is label,
    TP = np.sum(T*P)
    FP = np.sum((1-T)*P)
    FN = np.sum(T*(1-P))
    return 2 * TP / (2*TP + FP + FN)


def diceloss(upred, udat, phi, th):
    pu = smoothheaviside(upred, th)
    d = dice(pu, udat)
    return 1.0-d


def segmseloss(upred, udat, phi, th):
    '''spatial segmentation loss by mse'''
    uth = smoothheaviside(upred,th)
    return phimse(uth, udat, phi)


def relusqr(p, a, b):
    '''Square of relu function. Penalize out of range'''
    return np.maximum(0, a-p)**2 + np.maximum(0, p-b)**2


class Losses:
    def __init__(self, dataset):
        self.dataset = dataset
        self.idat = slice(None)
        self.param = {}

    def fseg1loss(self):
        return segmseloss(self.upredxdat, self.dataset.u1_dat[self.idat,:], self.dataset.phi_dat[self.idat,:], self.param['th1'])

    def fseg2loss(self):
        return segmseloss(self.upredxdat, self.dataset.u2_dat[self.idat,:], self.dataset.phi_dat[self.idat,:], self.param['th2'])

    def fpetmseloss(self):
        # assuming mu ~ pet
        phiupred = self.upredxdat * self.dataset.phi_dat[self.idat,:]
        predpet = self.param['m']* phiupred - self.param['A']
        return mse(predpet, self.dataset.pet_dat[self.idat,:], w = self.dataset.petseg_dat[self.idat,:])

    # Extension point
    def infer(self, pde):
        raise NotImplementedError("Patient calibration required")
