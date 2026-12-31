"""Control 3: Naive ROI average (floor/exposure corrected, no PSF/motion/unmixing/focal)."""
import numpy as np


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
        out = np.zeros((n, 7), dtype=np.float64)
        for i in range(n):
            sig = self.pet[i].astype(np.float64) / max(float(self.exposure[i]), 1e-6) - float(self.floor[i])
            m = self.mask[i].astype(np.float64)
            ct = self.ct[i].astype(np.float64)
            l_bg = np.maximum(0.0, ct - m.sum(axis=0))
            bg_mask = (m.sum(axis=0) < 0.05) & (l_bg > 2.0)
            if bg_mask.any():
                c_bg = float(np.sum(sig[bg_mask] * l_bg[bg_mask]) / np.maximum(np.sum(l_bg[bg_mask] ** 2), 1e-6))
            else:
                c_bg = 0.5
            c_bg = max(c_bg, 0.05)
            sig_net = sig - c_bg * l_bg
            for k in range(6):
                denom = float(np.sum(m[k] ** 2))
                c_k = float(np.sum(sig_net * m[k]) / max(denom, 1e-6))
                out[i, k] = max(c_k, 0.05)
            out[i, 6] = c_bg
        return out
