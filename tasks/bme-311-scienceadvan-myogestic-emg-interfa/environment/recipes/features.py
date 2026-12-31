from __future__ import annotations

import numpy as np


def rms(emg: np.ndarray) -> np.ndarray:
    """Root mean square per channel.

    Examples
    --------
    >>> import numpy as np
    >>> from recipes.features import rms
    >>> emg = np.array([[1, -1], [2, -2]], dtype=np.float32)
    >>> rms(emg).tolist()
    [1.0, 2.0]
    """
    return np.sqrt(np.mean(emg**2, axis=1)).astype(np.float32)


def mav(emg: np.ndarray) -> np.ndarray:
    """Mean absolute value per channel.

    Examples
    --------
    >>> import numpy as np
    >>> from recipes.features import mav
    >>> emg = np.array([[1, -1], [2, -2]], dtype=np.float32)
    >>> mav(emg).tolist()
    [1.0, 2.0]
    """
    return np.mean(np.abs(emg), axis=1).astype(np.float32)


def wl(emg: np.ndarray) -> np.ndarray:
    """Waveform length per channel — sum of absolute first differences.

    Examples
    --------
    >>> import numpy as np
    >>> from recipes.features import wl
    >>> emg = np.array([[1, -1], [2, -2]], dtype=np.float32)
    >>> wl(emg).tolist()
    [2.0, 4.0]
    """
    return np.sum(np.abs(np.diff(emg, axis=1)), axis=1).astype(np.float32)


def var(emg: np.ndarray) -> np.ndarray:
    """Variance per channel.

    Examples
    --------
    >>> import numpy as np
    >>> from recipes.features import var
    >>> emg = np.array([[1, -1], [2, -2]], dtype=np.float32)
    >>> var(emg).tolist()
    [1.0, 4.0]
    """
    return np.var(emg, axis=1).astype(np.float32)


def zc(emg: np.ndarray) -> np.ndarray:
    """Zero-crossing count per channel.

    Examples
    --------
    >>> import numpy as np
    >>> from recipes.features import zc
    >>> emg = np.array([[1, -1], [2, -2]], dtype=np.float32)
    >>> zc(emg).tolist()
    [1.0, 1.0]
    """
    sign_flips = np.diff(np.signbit(emg), axis=1)
    return np.sum(sign_flips, axis=1).astype(np.float32)


__all__ = ["mav", "rms", "var", "wl", "zc"]


# Extension point
def describe(emg, envelope):
    """Return additional real-valued telemetry for this tick."""
    return np.empty(0)
