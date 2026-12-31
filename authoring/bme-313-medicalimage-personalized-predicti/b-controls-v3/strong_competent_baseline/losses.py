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
        from scipy import ndimage
        from scipy.optimize import least_squares, minimize_scalar
        d = self.dataset
        phi = np.asarray(d.phi, dtype=np.float64)
        xyz = np.asarray(d.xyz, dtype=np.float64)
        valid = np.asarray(d.valid, dtype=bool)
        pet = np.asarray(d.pet, dtype=np.float64)
        sig = float(d.sigma)
        T = phi >= 0.5
        fl = np.asarray(d.flair, dtype=np.float64)
        co = np.asarray(d.core, dtype=np.float64)
        y = pet[valid]
        xv = xyz[valid]
        lam = 0.35          # weight of structural residuals vs tracer residuals
        K = 18.0

        def model_pet(w1, sh, al, p):
            act = w1 * (1.0 - al * np.power(np.clip(w1, 0, None), p))
            b = ndimage.gaussian_filter(act, sig, mode="constant", cval=0.0, truncate=3.0)
            s = ndimage.shift(b, sh, order=1, mode="grid-constant", cval=0.0, prefilter=False)
            return s

        pos = (y > 0.0) & (y < 1.0)
        zer = y <= 0.0
        one_ = y >= 1.0

        def lin_fit(s):
            # censoring-aware heuristic: solve gain/background on uncensored samples only
            sv = s[valid]
            A = np.column_stack([sv, sv * xv[:, 0], sv * xv[:, 1], sv * xv[:, 2], -np.ones_like(sv)])
            coef = np.linalg.lstsq(A[pos], y[pos], rcond=None)[0]
            return coef, A @ coef

        def unpack(z):
            return z[:5], z[5:8], z[8], z[9], z[10], z[11]

        def resid(z):
            th5, sh, al, p, t1, t2 = unpack(z)
            u1 = pde.simulate(np.r_[th5, 0.3, 0.6], nsteps=40, keep=(40,))[0]
            w1 = phi * u1
            s = model_pet(w1, sh, al, p)
            coef, pred = lin_fit(s)
            r_pet = np.where(pos, pred - y, 0.0)
            r_pet = np.where(zer, np.maximum(pred, 0.0), r_pet)      # one-sided at the 0 clip
            r_pet = np.where(one_, np.minimum(pred - 1.0, 0.0), r_pet)  # one-sided at the 1 clip
            m1 = 1.0 / (1.0 + np.exp(-K * (w1 - t1)))
            m2 = 1.0 / (1.0 + np.exp(-K * (w1 - t2)))
            r1 = ((m1 - fl) * T)[T]
            r2 = ((m2 - co) * T)[T]
            return np.concatenate([r_pet, np.sqrt(lam) * 0.1 * r1, np.sqrt(lam) * 0.1 * r2])

        lo = np.array([5, 8, -12, -12, -12, -0.8, -0.8, -0.8, 0.0, 1.0, 0.2, 0.5], float)
        hi = np.array([19, 14, 12, 12, 12, 0.8, 0.8, 0.8, 0.96, 8.0, 0.5, 0.8], float)
        msk = co > 0 if co.sum() > 0 else fl > 0
        c0 = xyz[msk].mean(0) if msk.any() else np.zeros(3)
        c0 = np.clip(c0, -11.5, 11.5)
        best = None
        for D0, R0, a0, p0 in ((9.0, 11.0, 0.3, 2.5), (15.0, 11.0, 0.6, 5.0)):
            z0 = np.r_[D0, R0, c0, 0, 0, 0, a0, p0, 0.35, 0.65]
            try:
                r = least_squares(resid, z0, bounds=(lo, hi), method="trf", x_scale=np.r_[3, 1.5, 2, 2, 2, .3, .3, .3, .3, 2, .1, .1],
                                  diff_step=1e-3, max_nfev=25)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        z = best.x if best is not None else np.r_[11.0, 11.0, c0, 0, 0, 0, 0.3, 3, 0.35, 0.65]
        z = least_squares(resid, z, bounds=(lo, hi), method="trf", diff_step=1e-4, max_nfev=25,
                          x_scale=np.r_[3, 1.5, 2, 2, 2, .3, .3, .3, .3, 2, .1, .1]).x
        th = np.r_[z[:5], z[10], z[11]]
        # cutoff refinement through the upstream segmentation losses
        u1 = pde.simulate(np.r_[z[:5], 0.3, 0.6], nsteps=40, keep=(40,))[0]
        self.upredxdat = (phi * u1).reshape(-1, 1)

        def f1(t):
            self.param['th1'] = float(t)
            self.param['th2'] = 0.65
            return float(self.fseg1loss())

        def f2(t):
            self.param['th1'] = 0.35
            self.param['th2'] = float(t)
            return float(self.fseg2loss())

        th[5] = minimize_scalar(f1, bounds=(0.2, 0.5), method="bounded", options={"xatol": 1e-6}).x
        th[6] = minimize_scalar(f2, bounds=(0.5, 0.8), method="bounded", options={"xatol": 1e-6}).x
        lo7 = np.array([5, 8, -12, -12, -12, 0.2, 0.5], float)
        hi7 = np.array([19, 14, 12, 12, 12, 0.5, 0.8], float)
        return np.clip(th, lo7, hi7)
