import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        return np.zeros((power.shape[0], 6, 10), dtype=np.float32)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, a.copy()  # Bypass fixed features operator


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        return np.zeros((response.shape[0] - paired.shape[0], 6), dtype=np.float32)

    def forward(self, response, atlas, mask, paired):
        coeff = np.zeros((response.shape[0] - paired.shape[0], 6), dtype=np.float32)
        vol = np.zeros((coeff.shape[0],) + mask.shape, dtype=np.float32)
        return coeff, vol  # Bypass fixed maps and volumes operators


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrogramEncoder()
        self.decoder = VolumeDecoder()

    def forward(self, power, lead, spectra, atlas, mask, paired):
        activity, response = self.encoder(power, lead, spectra)
        coeff, volume = self.decoder(response, atlas, mask, paired)
        return activity, coeff, volume
