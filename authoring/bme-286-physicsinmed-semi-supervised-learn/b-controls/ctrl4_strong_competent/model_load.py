"""Control 4: Strong Competent Baseline encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        n = x.shape[0]
        c = np.maximum(x[:, :6], 0.05)
        c_bg = np.maximum(x[:, 6:7], 0.05)
        log_c = np.log(c)
        log_v = np.log(np.maximum(volume, 1e-4))
        log_bg = np.log(c_bg)
        log_blad_act = np.log(np.maximum(c[:, 5:6] * volume[:, 5:6], 1e-4))
        log_kid = log_c[:, 1:2]
        feats = np.zeros((n, 6, 6), dtype=np.float64)
        feats[:, :, 0] = log_c
        feats[:, :, 1] = log_c ** 2
        feats[:, :, 2] = log_v
        feats[:, :, 3] = log_bg
        feats[:, :, 4] = log_blad_act
        feats[:, :, 5] = log_kid
        return feats
