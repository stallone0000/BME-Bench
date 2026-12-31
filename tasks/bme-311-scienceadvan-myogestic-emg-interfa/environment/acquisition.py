from __future__ import annotations

import numpy as np


def decode_be_int16(raw: bytes, n_channels: int) -> np.ndarray:
    """Big-endian signed int16, channels-contiguous -> (n_samples, n_channels) f32."""
    flat = np.frombuffer(raw, dtype=">i2").astype(np.float32)
    return flat.reshape(n_channels, -1, order="F").T


def bracelet(frame):
    full = decode_be_int16(frame, n_channels=38)
    return full[:, :32] * np.float32(0.000286)
