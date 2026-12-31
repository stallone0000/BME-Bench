"""Regularizer front end for the residual stage."""
import numpy as np
from ..data.transforms import to_tensor
from .utils import sens_reduce
import torch


def regularize(y, sens, shot, sigma):
    """Return three complex feature volumes in image coordinates."""
    x = sens_reduce(to_tensor(y), to_tensor(sens), keepdim=False)
    base = torch.view_as_complex(x).numpy()
    return np.stack([base, base, base])
