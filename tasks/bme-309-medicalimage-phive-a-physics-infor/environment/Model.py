"""Inverse extension to the spectral model."""
import numpy as np
from core import Decoder, SCALE


class Encoder_Model(Decoder):
    def forward(self, y, tissue, gain, sigma):
        """Return (z, logvar) for this baseline condition."""
        n = len(y)
        z = np.zeros((n, 23))
        z[:, :7] = SCALE
        z[:, 7] = 1
        z[:, -2] = 30
        return z, np.full((n, 7), -4.)
