"""Self-contained coil-combined zero fill of a scan bundle."""

import numpy as np
from scipy.fft import fftshift, ifftn, ifftshift


def reconstruct(scan):
    diff = (scan["control"] - scan["label"]) * scan["mask"][:, None, None]
    axes = (-3, -2, -1)
    coils = fftshift(
        ifftn(ifftshift(diff, axes=axes), axes=axes, norm="ortho"), axes=axes
    )
    image = (coils * scan["maps"].conj()).sum(1)
    image[:, [0, -1]] = 0
    return image
