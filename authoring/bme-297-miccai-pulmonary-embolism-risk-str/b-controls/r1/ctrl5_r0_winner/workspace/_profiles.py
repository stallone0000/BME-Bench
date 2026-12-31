"""Numerical utilities for paired arterial profiles."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def fill_missing(values):
    filled = values.copy()
    stations = np.arange(filled.shape[-1])
    for line in filled.reshape(-1, len(stations)):
        good = np.isfinite(line)
        if not good.all():
            line[~good] = np.interp(stations[~good], stations[good], line[good]) if good.any() else 0
    return filled


def matched_attenuation(values, psf):
    """Smooth both passes to a common axial resolution."""
    extra = np.sqrt(np.max(psf)**2 - psf**2 + 0.85**2)
    matched = np.stack([
        gaussian_filter1d(values[:, p], s, axis=-1, mode="nearest")
        for p, s in enumerate(extra)
    ], axis=1)
    return matched, extra
