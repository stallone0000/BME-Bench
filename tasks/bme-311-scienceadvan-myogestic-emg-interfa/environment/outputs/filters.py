from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class VectorFilter(Protocol):
    """Stateful per-vector filter. Call once per output tick.

    Examples
    --------
    >>> import numpy as np
    >>> from outputs.filters import IdentityFilter, VectorFilter
    >>> filter_: VectorFilter = IdentityFilter()
    >>> filter_(np.array([0.0, 1.0], dtype=np.float32)).tolist()
    [0.0, 1.0]
    """

    def reset(self) -> None:
        """Clear internal state (history, previous sample)."""
        ...

    def __call__(self, x: np.ndarray, timestamp: float | None = None) -> np.ndarray:
        """Smooth one output vector and return it.

        Parameters
        ----------
        x
            The latest 1-D output vector. Returned smoothed, same shape/dtype.
        timestamp
            Optional sample time in **seconds** (e.g. ``mne_lsl`` clock).
            Time-aware filters use it for the real inter-call ``dt``; pass it
            from your predict loop when the call rate is jittery. ``None``
            falls back to the filter's configured rate. Stateless filters
            (Identity, Gaussian) ignore it.

        Returns
        -------
        The smoothed vector, same shape as ``x``.
        """
        ...


class IdentityFilter:
    """Passthrough — useful as a baseline or "off" toggle.

    Examples
    --------
    >>> import numpy as np
    >>> from outputs.filters import IdentityFilter
    >>> filter_ = IdentityFilter()
    >>> filter_(np.array([0.0, 1.0], dtype=np.float32)).tolist()
    [0.0, 1.0]
    """

    def reset(self) -> None:
        """No-op — the passthrough filter holds no state."""

    def __call__(self, x: np.ndarray, timestamp: float | None = None) -> np.ndarray:
        """Return ``x`` unchanged."""
        return x


class GaussianFilter:
    """Rolling temporal smoothing for 1-D vectors.

    Keeps the last ``n_vectors`` vectors and returns their Gaussian-weighted
    mean (weights peak at the most recent sample). During warmup (buffer
    not yet full), weights are renormalized over the available history —
    no zero-padding bias.

    Inputs must be 1-D arrays of consistent length (raises on first
    dimension mismatch).

    Examples
    --------
    >>> import numpy as np
    >>> from outputs.filters import GaussianFilter
    >>> filter_ = GaussianFilter(n_vectors=2, sigma=1.0)
    >>> _ = filter_(np.array([0.0], dtype=np.float32))
    >>> round(float(filter_(np.array([1.0], dtype=np.float32))[0]), 3)
    0.622
    """

    def __init__(self, n_vectors: int = 5, sigma: float = 1.0):
        if n_vectors < 1:
            raise ValueError(f"n_vectors must be >= 1 (got {n_vectors})")
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0 (got {sigma})")
        self.n_vectors = n_vectors
        self.sigma = sigma
        # Gaussian kernel centered on the most recent sample (last position).
        idx = np.arange(n_vectors, dtype=np.float64)
        weights = np.exp(-((idx - (n_vectors - 1)) ** 2) / (2.0 * sigma * sigma))
        self._weights = weights / weights.sum()
        self._buf: list[np.ndarray] = []

    def reset(self) -> None:
        """Clear the rolling vector history."""
        self._buf.clear()

    def __call__(self, x: np.ndarray, timestamp: float | None = None) -> np.ndarray:
        """Return the Gaussian-weighted mean of the recent vector history.

        ``x`` must be a 1-D vector of consistent length; ``timestamp`` is
        ignored. Raises [`ValueError`][] if ``x`` is not 1-D.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 1:
            raise ValueError(f"GaussianFilter expects a 1-D vector, got ndim={x_arr.ndim}")
        self._buf.append(x_arr)
        if len(self._buf) > self.n_vectors:
            self._buf.pop(0)
        n = len(self._buf)
        w = self._weights[-n:]
        w = w / w.sum()
        stacked = np.stack(self._buf)
        out = (stacked * w[:, None]).sum(axis=0)
        return out.astype(x.dtype, copy=False)


# Extension point
class Controller:
    def __init__(self, records, targets):
        self.last = np.zeros(4)

    def step(self, record):
        return self.last.copy()
