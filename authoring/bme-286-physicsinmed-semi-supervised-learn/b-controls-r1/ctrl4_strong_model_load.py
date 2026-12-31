"""Strong competent classical baseline encoder (linear log-concentration + volume)."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        x = np.asarray(x, dtype=np.float64)
        vol = np.asarray(volume, dtype=np.float64)
        n = x.shape[0]
        c_org = np.maximum(x[:, :6], 1e-3)
        c_bg = np.maximum(x[:, 6:7], 1e-3)
        roi = np.maximum(x[:, 7:13], 1e-3)
        v_safe = np.maximum(vol, 1e-4)

        feats = np.zeros((n, 6, 4), dtype=np.float64)
        feats[:, :, 0] = np.log(c_org)
        feats[:, :, 1] = np.log(c_bg)
        feats[:, :, 2] = np.log(v_safe)
        feats[:, :, 3] = np.log(roi)
        return feats
