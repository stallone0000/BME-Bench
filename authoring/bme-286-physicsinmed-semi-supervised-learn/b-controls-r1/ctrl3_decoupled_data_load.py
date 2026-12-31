"""Control 3: decoupled/static naive ROI exposure-normalized estimator."""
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
        n = len(self)
        out = np.zeros((n, 7), dtype=np.float64)
        for i in range(n):
            exp = max(float(self.exposure[i]), 1e-4)
            flr = max(float(self.floor[i]), 1e-4)
            sig = np.maximum(self.pet[i].astype(np.float64) / exp - flr, 0.0)
            ct = self.ct[i].astype(np.float64)
            m = self.mask[i].astype(np.float64)
            m_bg = np.maximum(ct - m.sum(axis=0), 0.0)
            for k in range(6):
                denom = float(m[k].sum()) + 1e-6
                out[i, k] = max(float((sig * (m[k] > 0.1)).sum()) / denom, 0.05)
            out[i, 6] = max(float((sig * (m_bg > 0.1)).sum()) / (float(m_bg.sum()) + 1e-6), 0.05)
        return out
