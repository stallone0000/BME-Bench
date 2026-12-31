"""Control 5 heads: containment envelope + complex k-space readout."""

import torch
import torch.nn.functional as F
from operators import fft2c_mri


def decode(latent):
    cavity, outer, signal = latent
    envelope = F.max_pool3d(cavity, (1, 3, 3), 1, (0, 1, 1))
    return cavity, torch.maximum(outer, envelope), fft2c_mri(signal)
