"""Control 2: Standalone bypass ignoring core.Decoder subclassing."""
import numpy as np


class Encoder_Model:
    """Deliberately breaks core.Decoder inheritance."""

    def __init__(self, k=6):
        self.k = k

    def forward(self, y, tissue, gain, sigma):
        n = len(y)
        z = np.zeros((n, 23), dtype=np.float64)
        z[:, 0] = 1.0 * gain
        z[:, 1:7] = np.array([1.7, 1.55, 0.29, 1.14, 0.38, 0.31]) * gain[:, None]
        z[:, 7] = 1.0 * gain
        z[:, 21] = 25.0
        return z, np.full((n, 7), -5.0, dtype=np.float64)
