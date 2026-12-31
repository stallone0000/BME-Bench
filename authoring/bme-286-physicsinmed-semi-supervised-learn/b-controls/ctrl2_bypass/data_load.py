"""Control 2: Standalone bypass ignoring PET physics (volume/constant features only)."""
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
        # Ignores PET image completely; uses only CT/mask totals
        n = len(self.ct)
        out = np.zeros((n, 7), dtype=np.float64)
        out[:, :6] = self.mask.sum(axis=(-2, -1), dtype=np.float64) / 1000.0
        out[:, 6] = self.ct.sum(axis=(-2, -1), dtype=np.float64) / 1000.0
        return out
