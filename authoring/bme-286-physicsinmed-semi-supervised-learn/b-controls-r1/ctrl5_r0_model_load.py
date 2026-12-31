"""Control 5: Round 0 winning strategy 5-feature linear uptake/volume/clearance encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        x = np.asarray(x, dtype=np.float64)
        vol = np.maximum(np.asarray(volume, dtype=np.float64), 1e-4)
        c = np.maximum(x[:, :6], 0.05)
        c_bg = np.maximum(x[:, 6:7], 0.05)
        n = x.shape[0]
        feats = np.zeros((n, 6, 5), dtype=np.float64)
        feats[:, :, 0] = np.log(c)
        feats[:, :, 1] = np.log(c_bg)
        feats[:, :, 2] = np.log(vol)
        feats[:, :, 3] = np.log(c[:, 1:2])
        feats[:, :, 4] = np.log(c[:, 5:6])
        return feats
