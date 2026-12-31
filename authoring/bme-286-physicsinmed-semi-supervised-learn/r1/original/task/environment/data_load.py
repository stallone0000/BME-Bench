"""Quantitative coronal image loader. Complete recover for a batch of views."""
import numpy as np


class Dose_Data:
    def __init__(self, ct, pet, mask, exposure, sigma, floor):
        self.ct, self.pet, self.mask = ct, pet, mask
        self.exposure, self.sigma, self.floor = exposure, sigma, floor
        self.image_list = range(len(ct))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        # All six organ triplets for one acquisition, channel last.
        ct = np.broadcast_to(self.ct[idx], self.mask[idx].shape)
        pet = np.broadcast_to(self.pet[idx], self.mask[idx].shape)
        mask = self.mask[idx]
        array = np.stack((ct, pet, mask), axis=-1)
        return array

    def recover(self):
        """Return one row of quantitative image descriptors per acquisition."""
        raise NotImplementedError
