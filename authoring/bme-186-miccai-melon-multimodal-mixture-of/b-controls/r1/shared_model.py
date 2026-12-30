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
        X = np.ascontiguousarray(preprocess.restore(wrist, witness, noise), dtype=np.float64)
        B, N, _ = X.shape
        M = N // 600
        A = np.empty((B, M, 5), dtype=np.float64)
        D = np.full((B, M, 33, 36), -100.0, dtype=np.float64)
        for b in range(B):
            for j in range(M):
                s0 = 600 * j
                s1 = min(s0 + 1200, N)
                win = X[b, s0:s1, :]
                A[b, j] = preprocess.compute_window_features(win, sampling_interval_sec=0.05)
                spec = preprocess.create_spectrogram(win, fs=20)
                D[b, j, :, : spec.shape[1]] = spec
        ta = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))
        td = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32))
        P = self.fusion(ta, td).detach().cpu().numpy().astype(np.float64)
        return X, A, D, P
