# Shared exact view + whole-shift Fusion model.py for Controls 3, 4, 5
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
        X = preprocess.restore(wrist, witness, noise)
        B, N, _ = X.shape
        M = N // 600
        A = np.empty((B, M, 5), dtype=np.float64)
        D = np.full((B, M, 33, 36), -100.0, dtype=np.float64)
        for b in range(B):
            for j in range(M):
                w = X[b, 600 * j : min(600 * j + 1200, N)]
                A[b, j] = preprocess.compute_window_features(w, sampling_interval_sec=0.05)
                spec = preprocess.create_spectrogram(w, fs=20)
                D[b, j, :, : spec.shape[1]] = spec
        tA = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))
        tD = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32))
        P = self.fusion(tA, tD).detach().cpu().numpy().astype(np.float64)
        return X, A, D, P
