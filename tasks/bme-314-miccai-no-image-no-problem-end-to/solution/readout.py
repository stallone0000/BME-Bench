import torch
from operators import fft2c_mri
import torch.nn.functional as F


def decode(latent):
    cavity, outer, signal = latent
    # Enforce a discrete layer of myocardium around the blood pool.
    envelope = F.max_pool3d(cavity, (1, 3, 3), 1, (0, 1, 1))
    return cavity, torch.maximum(outer, envelope), fft2c_mri(signal)
