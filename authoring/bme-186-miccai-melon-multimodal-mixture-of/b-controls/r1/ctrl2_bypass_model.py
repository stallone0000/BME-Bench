# SPDX-License-Identifier: GPL-3.0-only
"""Control 2: Standalone bypass ignoring preprocess entry points and readout.Fusion."""
import numpy as np
import torch
from torch import nn
from scipy import signal
from scipy.fft import rfft


class Monitor(nn.Module):
    def __init__(self):
        super().__init__()

    @torch.inference_mode()
    def forward(self, wrist, witness, noise):
        X = np.array(wrist, dtype=np.float64, copy=True)
        B, N, _ = X.shape
        for b in range(B):
            for ax in range(3):
                col = X[b, :, ax]
                ok = np.isfinite(col)
                if not ok.all():
                    idx = np.arange(N)
                    col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
        norms = np.linalg.norm(X, axis=-1, keepdims=True)
        X = np.where(norms < 0.25, X / np.maximum(norms, 1e-8) * 0.25, X)
        X = np.where(norms > 2.5, X / np.maximum(norms, 1e-8) * 2.5, X)
        M = N // 600
        A = np.zeros((B, M, 5), dtype=np.float64)
        D = np.full((B, M, 33, 36), -100.0, dtype=np.float64)
        for b in range(B):
            for j in range(M):
                win = X[b, 600 * j : min(600 * j + 1200, N)]
                vm = np.linalg.norm(win, axis=-1)
                ang = np.rad2deg(np.arcsin(np.clip(win[:, 0] / vm, -1.0, 1.0)))
                yf = rfft(vm - vm.mean())
                yf[0] = 0.0
                df = 0.0 if np.max(np.abs(yf)) == 0.0 else int(np.argmax(np.abs(yf))) * (20.0 / len(vm))
                A[b, j] = [vm.mean(), vm.std(ddof=1), ang.mean(), ang.std(ddof=1), df]
                _, _, Sxx = signal.spectrogram(win.mean(axis=-1), fs=20, nperseg=64, noverlap=32, scaling="spectrum")
                sp = 10.0 * np.log10(Sxx + 1e-10)
                D[b, j, :, : sp.shape[1]] = sp
        P = np.full((B, M, 4), 0.25, dtype=np.float64)
        return X, A, D, P
