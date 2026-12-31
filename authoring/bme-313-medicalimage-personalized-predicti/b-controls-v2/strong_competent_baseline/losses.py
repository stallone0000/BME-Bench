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
    @staticmethod
    def _blur_3d(vol, sigma):
        import math
        radius = int(math.floor(3.0 * float(sigma) + 0.5))
        k = np.arange(-radius, radius + 1, dtype=np.float64)
        ker = np.exp(-0.5 * (k / float(sigma)) ** 2)
        ker /= ker.sum()
        out = vol.astype(np.float64, copy=True)
        for axis in range(3):
            n = out.shape[axis]
            pad_w = [(0, 0)] * 3
            pad_w[axis] = (radius, radius)
            padded = np.pad(out, pad_w, mode="constant", constant_values=0.0)
            acc = np.zeros_like(out)
            for m, w in enumerate(ker):
                sl = [slice(None)] * 3
                sl[axis] = slice(m, m + n)
                acc += w * padded[tuple(sl)]
            out = acc
        return out

    def infer(self, pde):
        from scipy.optimize import minimize
        d = self.dataset
        phi = np.asarray(d.phi, dtype=np.float64)
        xyz = np.asarray(d.xyz, dtype=np.float64)
        valid = np.asarray(d.valid, dtype=bool)
        pet = np.asarray(d.pet, dtype=np.float64)
        sigma = float(d.sigma)

        mask = d.core if np.any(d.core) else d.flair
        c0 = np.mean(xyz[mask], axis=0) if np.any(mask) else np.zeros(3, dtype=np.float64)
        c0 = np.clip(c0, -11.5, 11.5)

        bounds = [(5.0, 19.0), (8.0, 14.0), (-12.0, 12.0), (-12.0, 12.0), (-12.0, 12.0), (0.2, 0.5), (0.5, 0.8)]
        v_idx = valid.ravel()
        y_pet = pet.ravel()[v_idx]
        pos_pet = (valid & (pet > 0.0)).ravel()
        xyz_v = xyz.reshape(-1, 3)[v_idx]
        has_pet = int(np.sum(pos_pet)) >= 10

        def obj(x):
            u1 = pde.simulate(x, steps=40, return_frames=False)
            w1 = phi * u1
            self.upredxdat = w1.reshape(-1, 1)
            self.param['th1'] = float(x[5])
            self.param['th2'] = float(x[6])
            seg_loss = float(self.fseg1loss()) + float(self.fseg2loss())

            pet_loss = 0.0
            if has_pet:
                bw = self._blur_3d(w1, sigma).ravel()[v_idx]
                # Affine gain (g0 + g.xyz) * bw - bg fitted by ridge-stabilized linear least squares
                X = np.column_stack([bw, bw * xyz_v[:, 0], bw * xyz_v[:, 1], bw * xyz_v[:, 2], -np.ones_like(bw)])
                XtX = X.T @ X + np.diag([1e-4, 1e-1, 1e-1, 1e-1, 1e-4])
                Xty = X.T @ y_pet
                coef = np.linalg.solve(XtX, Xty)
                coef[0] = np.clip(coef[0], 0.75, 1.25)
                gn = float(np.linalg.norm(coef[1:4]))
                if gn > 0.02:
                    coef[1:4] *= 0.02 / gn
                coef[4] = np.clip(coef[4], 0.0, 0.20)
                pred = np.clip(X @ coef, 0.0, 1.0)
                pet_loss = float(np.mean((pred - y_pet) ** 2))

            return seg_loss + 1.5 * pet_loss

        best_x = np.array([11.0, 11.0, c0[0], c0[1], c0[2], 0.35, 0.65], dtype=np.float64)
        best_v = obj(best_x)
        for Dg in (7.0, 11.5, 16.5):
            for Rg in (9.0, 11.5, 13.2):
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
            options={"maxiter": 6, "maxfev": 85, "xtol": 1e-2, "ftol": 1e-5},
        )
        return np.clip(np.asarray(res.x, dtype=np.float64), [b[0] for b in bounds], [b[1] for b in bounds])
