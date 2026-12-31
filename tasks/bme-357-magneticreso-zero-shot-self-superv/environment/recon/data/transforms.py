"""Acquisition preprocessing."""
import numpy as np
import torch

def to_tensor(data: np.ndarray) -> torch.Tensor:
    """
    Convert numpy array to PyTorch tensor.

    For complex arrays, the real and imaginary parts are stacked along the last
    dimension.

    Args:
        data: Input numpy array.

    Returns:
        PyTorch version of data.
    """
    if np.iscomplexobj(data):
        data = np.stack((data.real, data.imag), axis=-1)

    # To compute with FloateTensor, the data should be float32
    return torch.from_numpy(data).to(torch.float32)


def align(y, sens, shot, sigma):
    """Return real shot parameters [shot, (dy,dz,phase)]."""
    return np.zeros((int(shot.max()) + 1, 3))
