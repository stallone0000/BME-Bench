"""Strong competent classical baseline (air-pixel gain + global shift + PSF NNLS)."""
import numpy as np
from scipy.ndimage import convolve1d
from scipy.optimize import nnls


def _shift2d(img, dr, dc):
    if dr == 0 and dc == 0:
        return img
    h, w = img.shape
    out = np.zeros_like(img)
    rs0, rs1 = max(0, -dr), min(h, h - dr)
    cs0, cs1 = max(0, -dc), min(w, w - dc)
    if rs1 > rs0 and cs1 > cs0:
        out[rs0 + dr : rs1 + dr, cs0 + dc : cs1 + dc] = img[rs0:rs1, cs0:cs1]
    return out


def _blur2d(img, sr, sc):
    sr = max(float(sr), 1e-3)
    sc = max(float(sc), 1e-3)
    rr = int(np.floor(4.0 * sr + 0.5))
    rc = int(np.floor(4.0 * sc + 0.5))
    kr = np.exp(-0.5 * (np.arange(-rr, rr + 1, dtype=np.float64) / sr) ** 2)
    kr /= kr.sum()
    kc = np.exp(-0.5 * (np.arange(-rc, rc + 1, dtype=np.float64) / sc) ** 2)
    kc /= kc.sum()
    return convolve1d(convolve1d(img, kr, axis=0, mode="constant", cval=0.0), kc, axis=1, mode="constant", cval=0.0)


def _estimate_air_gains(pet, ct, exp, flr):
    # Classical rank-1 calibration from air pixels (ct == 0)
    base = max(float(exp) * float(flr), 1e-3)
    air = (ct < 1e-4)
    mod_air = air.reshape(14, 4, 10, 4).sum(axis=(1, 3))
    mod_pet = (pet * air).reshape(14, 4, 10, 4).sum(axis=(1, 3))
    valid = mod_air >= 4
    ratio = np.ones((14, 10), dtype=np.float64)
    ratio[valid] = np.clip(mod_pet[valid] / (mod_air[valid] * base), 0.25, 3.0)
    lr = np.zeros(14, dtype=np.float64)
    lc = np.zeros(10, dtype=np.float64)
    log_rat = np.log(ratio)
    for _ in range(8):
        for i in range(14):
            v = valid[i]
            if v.any():
                lr[i] = np.median(log_rat[i, v] - lc[v])
        lr -= lr.mean()
        for j in range(10):
            v = valid[:, j]
            if v.any():
                lc[j] = np.median(log_rat[v, j] - lr[v])
        lc -= lc.mean()
    R = np.exp(np.clip(lr, -0.7, 0.7))
    C = np.exp(np.clip(lc, -0.7, 0.7))
    return np.repeat(np.repeat(R[:, None] * C[None, :], 4, axis=0), 4, axis=1)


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
        n = len(self)
        out = np.zeros((n, 14), dtype=np.float64)
        for i in range(n):
            ct = np.asarray(self.ct[i], dtype=np.float64)
            pet = np.asarray(self.pet[i], dtype=np.float64)
            mask = np.asarray(self.mask[i], dtype=np.float64)
            exp = max(float(self.exposure[i]), 1e-4)
            flr = max(float(self.floor[i]), 1e-4)
            sr, sc = float(self.sigma[i, 0]), float(self.sigma[i, 1])

            gain = _estimate_air_gains(pet, ct, exp, flr)
            sig = pet / (exp * gain) - flr
            w = 1.0 / np.sqrt(np.maximum(pet, 1.0))

            m_bg = np.maximum(ct - mask.sum(axis=0), 0.0)
            bases = [_blur2d(mask[k], sr, sc) for k in range(6)] + [_blur2d(m_bg, sr, sc)]

            # Global shift search only (no differential respiratory motion or dead-module/focus rejection)
            best_loss = np.inf
            best_c = np.ones(7, dtype=np.float64)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    A = np.stack([_shift2d(b, dr, dc).ravel() for b in bases], axis=1)
                    Aw = A * w.ravel()[:, None]
                    bw = sig.ravel() * w.ravel()
                    c, _ = nnls(Aw, bw)
                    resid = Aw @ c - bw
                    loss = float(np.dot(resid, resid))
                    if loss < best_loss:
                        best_loss = loss
                        best_c = c

            # Store recovered concentrations and raw ROI averages
            c_safe = np.maximum(best_c, 0.05)
            roi_means = np.zeros(6, dtype=np.float64)
            for k in range(6):
                denom = float(mask[k].sum()) + 1e-6
                roi_means[k] = max(float((sig * (mask[k] > 0.1)).sum()) / denom, 0.05)
            out[i, :7] = c_safe
            out[i, 7:13] = roi_means
            out[i, 13] = float(m_bg.sum()) / 1000.0
        return out
