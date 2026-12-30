# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import torch
from torch import nn
from readout import Fusion
import preprocess


class Monitor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = Fusion()

    @torch.inference_mode()
    def forward(self, wrist, witness, noise):
        clean = np.ascontiguousarray(preprocess.restore(wrist, witness, noise))
        feats, spec = [], []
        for i in range(0, clean.shape[1], 600):
            block = clean[:,i:i+1200]
            feats.append(preprocess.compute_window_features(block))
            spec.append(preprocess.create_spectrogram(block))
        a = np.stack(feats, axis=1)
        d = np.stack(spec, axis=1)
        p = self.fusion(torch.tensor(a,dtype=torch.float32),torch.tensor(d,dtype=torch.float32))
        return clean, a, d, p.double().numpy()
