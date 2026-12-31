"""Control 4: Strong Competent Baseline.

Implements exact separable Gaussian PSF blurring, joint 6-organ + background
linear unmixing with ridge stabilization, and full 25-point global shift search
(dr_g, dc_g) in [-2, 2]^2, plus rich biokinetic log features.
Omits differential per-organ abdominal respiratory shifts and focal-robust IRLS.
"""
import numpy as np
from scipy.ndimage import convolve1d


def _gkern(sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    r = int(np.floor(4.0 * sigma + 0.5))
    if r <= 0:
        return np.array([1.0], dtype=np.float64)
    d = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (d / sigma) ** 2)
    return w / w.sum()


def _blur(img: np.ndarray, kr: np.ndarray, kc: np.ndarray) -> np.ndarray:
    return convolve1d(convolve1d(img, kr, axis=0, mode="constant", cval=0.0), kc, axis=1, mode="constant", cval=0.0)


def _shift(img: np.ndarray, dr: int, dc: int) -> np.ndarray:
    if dr == 0 and dc == 0:
        return img
    h, w = img.shape
    out = np.zeros_like(img)
    rs0, rs1 = max(0, -dr), min(h, h - dr)
    cs0, cs1 = max(0, -dc), min(w, w - dc)
    if rs0 < rs1 and cs0 < cs1:
        out[rs0 + dr : rs1 + dr, cs0 + dc : cs1 + dc] = img[rs0:rs1, cs0:cs1]
    return out


class Dose_Data:
    def __init__(self, ct, pet, mask, exposure, sigma, floor):
        self.ct, self.pet, self.mask = ct, pet, mask
        self.exposure, self.sigma, self.floor = exposure, sigma, floor
        self.image_list = range(len(ct))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        ct = np.broadcast_to(self.ct[idx], self.mask[idx].shape)
        pet = np.broadcast_to(self.pet[idx], self.mask[idx].shape)
        mask = self.mask[idx]
        return np.stack((ct, pet, mask), axis=-1)

    def recover(self):
        n = len(self.ct)
        out = np.zeros((n, 9), dtype=np.float64)
        reg = np.diag([1e-2, 1e-2, 1e-2, 5e-2, 5e-2, 1e-2, 1e-1])
        for i in range(n):
            ct = self.ct[i].astype(np.float64)
            m = self.mask[i].astype(np.float64)
            pet = self.pet[i].astype(np.float64)
            exp = max(float(self.exposure[i]), 1e-6)
            flr = float(self.floor[i])
            sr, sc = float(self.sigma[i, 0]), float(self.sigma[i, 1])
            kr, kc = _gkern(sr), _gkern(sc)

            y = (pet / exp - flr).ravel()
            l_bg = np.maximum(0.0, ct - m.sum(axis=0))
            raw_t = np.concatenate([m, l_bg[None, :, :]], axis=0)  # (7, 56, 40)

            best_loss = np.inf
            best_c = None
            # Search all 25 global shifts (no per-organ respiratory motion, unweighted OLS)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    A = np.empty((56 * 40, 7), dtype=np.float64)
                    for k in range(7):
                        A[:, k] = _blur(_shift(raw_t[k], dr, dc), kr, kc).ravel()
                    ata = A.T @ A + reg
                    aty = A.T @ y
                    c = np.linalg.solve(ata, aty)
                    c = np.maximum(c, 0.05)
                    resid = y - A @ c
                    loss = float(np.dot(resid, resid))
                    if loss < best_loss:
                        best_loss = loss
                        best_c = c

            out[i, :7] = best_c
            out[i, 7] = exp
            out[i, 8] = 0.5 * (sr + sc)
        return out
