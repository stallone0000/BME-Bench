"""Shared wire format and calibrated transfer function."""
from pathlib import Path

import numpy as np
import torch


def load_device(cls):
    net = cls().eval().requires_grad_(False)
    p = np.loadtxt(Path(__file__).with_name('params'), dtype=np.float32)
    torch.nn.utils.vector_to_parameters(torch.from_numpy(p), net.parameters())
    return net


def electrodes(source, case, clean=False):
    """source [time, generator], taps [channel, generator, lag]."""
    n = 5 if clean else 7
    shifted = torch.nn.functional.pad(source[:, :n].T, (4, 0)).unfold(1,5,1)
    return torch.einsum('ckt,ick->it', shifted.transpose(1,2).flip(1), case['taps'][:,:n])
