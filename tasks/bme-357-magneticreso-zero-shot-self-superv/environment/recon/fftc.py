
from typing import List, Optional

import torch
import torch.fft


def fft2c_new(data: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """
    Apply centered 2 dimensional Fast Fourier Transform.

    Args:
        data: Complex valued input data containing at least 3 dimensions:
            dimensions -3 & -2 are spatial dimensions and dimension -1 has size
            2. All other dimensions are assumed to be batch dimensions.
        norm: Normalization mode. See ``torch.fft.fft``.

    Returns:
        The FFT of the input.
    """
    if not data.shape[-1] == 2:
        raise ValueError("Tensor does not have separate complex dim.")

    data = torch.view_as_complex(data)
    data = torch.fft.ifftshift(data, dim=[-2, -1])
    data = torch.fft.fftn(data, dim=(-2, -1), norm=norm)
    data = torch.fft.fftshift(data, dim=[-2, -1])
    data = torch.view_as_real(data)

    return data

def ifft2c_new(data: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """
    Apply centered 2-dimensional Inverse Fast Fourier Transform.

    Args:
        data: Complex valued input data containing at least 3 dimensions:
            dimensions -3 & -2 are spatial dimensions and dimension -1 has size
            2. All other dimensions are assumed to be batch dimensions.
        norm: Normalization mode. See ``torch.fft.ifft``.

    Returns:
        The IFFT of the input.
    """
    if not data.shape[-1] == 2:
        raise ValueError("Tensor does not have separate complex dim.")

    data = torch.view_as_complex(data)
    data = torch.fft.ifftshift(data, dim=[-2, -1])
    data = torch.fft.ifftn(data, dim=(-2, -1), norm=norm)
    data = torch.fft.fftshift(data, dim=[-2, -1])
    data = torch.view_as_real(data)

    return data


