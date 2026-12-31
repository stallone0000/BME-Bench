"""Control 3: Naive ROI encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        n = x.shape[0]
        c = np.maximum(x[:, :6], 0.05)
        c_bg = np.maximum(x[:, 6:7], 0.05)
        log_c = np.log(c)
        log_v = np.log(np.maximum(volume, 1e-4))
        feats = np.zeros((n, 6, 4), dtype=np.float64)
        feats[:, :, 0] = log_c
        feats[:, :, 1] = log_v
        feats[:, :, 2] = np.log(c_bg)
        feats[:, :, 3] = log_c ** 2
        return feats
