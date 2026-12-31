"""Control 3: decoupled/static naive linear encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        c = np.maximum(np.asarray(x, dtype=np.float64)[:, :6], 1e-3)
        return np.log(c)[:, :, None]
