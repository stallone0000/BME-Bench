"""Control 2: standalone-bypass encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        v = np.maximum(np.asarray(volume, dtype=np.float64), 1e-4)
        return np.log(v)[:, :, None]
