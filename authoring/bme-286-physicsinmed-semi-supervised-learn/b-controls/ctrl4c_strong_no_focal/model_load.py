"""Control 4c encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        n = x.shape[0]
        c = np.maximum(x[:, :6], 0.08)
        c_bg = np.maximum(x[:, 6:7], 0.05)
        body_v = np.maximum(x[:, 7:8], 0.5)
        log_c = np.log(c)
        feats = np.zeros((n, 6, 8), dtype=np.float64)
        feats[:, :, 0] = log_c
        feats[:, :, 1] = log_c ** 2
        feats[:, :, 2] = np.log(np.maximum(volume, 1e-4))
        feats[:, :, 3] = np.log(c_bg)
        feats[:, :, 4] = np.log(np.maximum(c[:, 5:6] * volume[:, 5:6], 1e-4))
        feats[:, :, 5] = log_c[:, 1:2]
        feats[:, :, 6] = log_c[:, 0:1]
        feats[:, :, 7] = np.log(body_v)
        return feats
