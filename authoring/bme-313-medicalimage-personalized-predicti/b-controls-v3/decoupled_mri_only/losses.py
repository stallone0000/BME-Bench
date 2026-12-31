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
        from scipy.optimize import minimize
        d = self.dataset
        phi = np.asarray(d.phi, dtype=np.float64)
        mask = d.core if np.any(d.core) else d.flair
        c0 = np.mean(d.xyz[mask], axis=0) if np.any(mask) else np.zeros(3, dtype=np.float64)
        c0 = np.clip(c0, -11.5, 11.5)

        bounds = [(5.0, 19.0), (8.0, 14.0), (-12.0, 12.0), (-12.0, 12.0), (-12.0, 12.0), (0.2, 0.5), (0.5, 0.8)]

        def obj(x):
            u1 = pde.simulate(x, steps=40, return_frames=False)
            w1 = (phi * u1).reshape(-1, 1)
            self.upredxdat = w1
            self.param['th1'] = float(x[5])
            self.param['th2'] = float(x[6])
            return float(self.fseg1loss()) + float(self.fseg2loss())

        # Quick coarse grid over (D, R)
        best_x = np.array([11.0, 11.0, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
        best_v = obj(best_x)
        for Dg in (7.5, 12.0, 16.5):
            for Rg in (9.5, 12.5):
                cand = np.array([Dg, Rg, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
                val = obj(cand)
                if val < best_v:
                    best_v = val
                    best_x = cand

        res = minimize(
            obj,
            best_x,
            method="Powell",
            bounds=bounds,
            options={"maxiter": 6, "maxfev": 75, "xtol": 1e-2, "ftol": 1e-5},
        )
        return np.clip(np.asarray(res.x, dtype=np.float64), [b[0] for b in bounds], [b[1] for b in bounds])
