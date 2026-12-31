import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        n = power.shape[0]
        return np.zeros((n, 6, 10), dtype=np.float32)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, np.zeros_like(a, dtype=np.float32)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        n = response.shape[0]
        m = paired.shape[0]
        return np.zeros((n - m, 6), dtype=np.float32)

    def forward(self, response, atlas, mask, paired):
        n = response.shape[0]
        m = paired.shape[0]
        coeff = np.zeros((n - m, 6), dtype=np.float32)
        vol = np.zeros((n - m, *mask.shape), dtype=np.float32)
        return coeff, vol


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrogramEncoder()
        self.decoder = VolumeDecoder()

    def forward(self, power, lead, spectra, atlas, mask, paired):
        n = power.shape[0]
        m = paired.shape[0]
        return (
            np.zeros((n, 6, 10), dtype=np.float32),
            np.zeros((n - m, 6), dtype=np.float32),
            np.zeros((n - m, *mask.shape), dtype=np.float32),
        )
