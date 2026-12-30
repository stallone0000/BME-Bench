# Control 2: standalone-bypass
# Computes restored X, A, D, P directly inside model.py without calling
# preprocess.restore / compute_window_features / create_spectrogram,
# and invokes Fusion per-burst instead of on both full views together.
import numpy as np
from scipy import signal
from scipy.fft import rfft
import torch
from torch import nn
from readout import Fusion


class Monitor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = Fusion()

    @torch.inference_mode()
    def forward(self, wrist, witness, noise):
        B, N, _ = wrist.shape
        M = N // 600
        idx = np.arange(N)
        X = np.empty((B, N, 3), dtype=np.float64)
        for b in range(B):
            y = wrist[b].copy()
            valid = ~np.isnan(y[:, 0])
            for c in range(3):
                y[~valid, c] = np.interp(idx[~valid], idx[valid], y[valid, c])
            nrm = np.linalg.norm(y, axis=1, keepdims=True)
            X[b] = np.clip(nrm, 0.25, 2.5) / np.maximum(nrm, 1e-9) * y

        A = np.empty((B, M, 5), dtype=np.float64)
        D = np.full((B, M, 33, 36), -100.0, dtype=np.float64)
        for b in range(B):
            for j in range(M):
                w = X[b, 600 * j : min(600 * j + 1200, N)]
                L = w.shape[0]
                vm = np.sqrt(np.sum(w * w, axis=1))
                ang = np.rad2deg(np.arcsin(np.clip(w[:, 0] / vm, -1.0, 1.0)))
                yf = rfft(vm - np.mean(vm))
                yf[0] = 0.0
                df = 0.0 if np.max(np.abs(yf)) == 0.0 else int(np.argmax(np.abs(yf))) * (20.0 / L)
                A[b, j] = [vm.mean(), vm.std(ddof=1), ang.mean(), ang.std(ddof=1), df]
                _, _, Sxx = signal.spectrogram(
                    w.mean(axis=1), fs=20, window=("tukey", 0.25),
                    nperseg=64, noverlap=32, nfft=64, detrend="constant",
                    scaling="spectrum", mode="psd"
                )
                ls = 10.0 * np.log10(Sxx + 1e-10)
                D[b, j, :, : ls.shape[1]] = ls

        # Per-burst Fusion call (violates whole-shift Fusion contract + bypasses preprocess)
        P = np.empty((B, M, 4), dtype=np.float64)
        for b in range(B):
            tA = torch.from_numpy(A[b : b + 1].astype(np.float32))
            tD = torch.from_numpy(D[b : b + 1].astype(np.float32))
            P[b] = self.fusion(tA, tD).detach().cpu().numpy().astype(np.float64)[0]
        return X, A, D, P
