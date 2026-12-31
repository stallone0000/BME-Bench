"""Control 2: Standalone bypass encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        n = x.shape[0]
        feats = np.zeros((n, 6, 2), dtype=np.float64)
        feats[:, :, 0] = np.log(np.maximum(volume, 1e-4))
        feats[:, :, 1] = np.log(np.maximum(x[:, 6:7], 1e-4))
        return feats
