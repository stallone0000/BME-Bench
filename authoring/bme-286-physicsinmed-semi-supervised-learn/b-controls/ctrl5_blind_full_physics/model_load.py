"""Blind full-physics reference prototype encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        n = x.shape[0]
        c = np.maximum(x[:, :6], 0.08)
        c_bg = np.maximum(x[:, 6:7], 0.05)
        body_v = np.maximum(x[:, 7:8], 0.5)
        log_c = np.log(c)
        log_v = np.log(np.maximum(volume, 1e-4))
        log_bg = np.log(c_bg)
        log_blad_act = np.log(np.maximum(c[:, 5:6] * volume[:, 5:6], 1e-4))
        log_kid = log_c[:, 1:2]
        log_liv = log_c[:, 0:1]
        log_body = np.log(body_v)

        feats = np.zeros((n, 6, 8), dtype=np.float64)
        feats[:, :, 0] = log_c
        feats[:, :, 1] = log_c ** 2
        feats[:, :, 2] = log_v
        feats[:, :, 3] = log_bg
        feats[:, :, 4] = log_blad_act
        feats[:, :, 5] = log_kid
        feats[:, :, 6] = log_liv
        feats[:, :, 7] = log_body
        return feats
