#!/usr/bin/env bash
# Control 3: decoupled/naive (naive beat mean + flattened ridge, ignores aberrant beats, RR, baseline, powerline)
cat > /workspace/form_ed_ed_patches.py <<'PY'
import torch
from torch import nn

class ECGHeartBeatRepresentation(nn.Module):
    def forward(self, heartbeats_tensor, rr):
        mean_hb = heartbeats_tensor.mean(dim=1)
        return mean_hb[:, ::4, :].reshape(heartbeats_tensor.shape[0], -1)
PY

cat > /workspace/EmbeddingsReduction.py <<'PY'
import numpy as np
import torch
from torch import nn
from form_ed_ed_patches import ECGHeartBeatRepresentation

def _clamp_bounds(R):
    R = np.clip(R, 4.0, 40.0)
    R = np.minimum(R, R[:, 0:1, :])
    for _ in range(4):
        for s in range(8):
            sn = (s + 1) % 8
            d = R[:, :, sn] - R[:, :, s]
            ex = np.clip(np.abs(d) - 9.99, 0.0, None) * np.sign(d)
            R[:, :, s] += 0.5 * ex
            R[:, :, sn] -= 0.5 * ex
        for k in range(13):
            kn = (k + 1) % 13
            d = R[:, kn, :] - R[:, k, :]
            ex = np.clip(np.abs(d) - 9.99, 0.0, None) * np.sign(d)
            R[:, k, :] += 0.5 * ex
            R[:, kn, :] -= 0.5 * ex
        R = np.clip(R, 4.0, 40.0)
        R = np.minimum(R, R[:, 0:1, :])
    return R

class EmbeddingsReduction(nn.Module):
    def __init__(self):
        super().__init__()
        self.heartbeat_representation = ECGHeartBeatRepresentation()

    def _transform_mri_embeddings(self, hidden_state):
        batch_size = hidden_state.shape[0]
        return hidden_state.reshape(batch_size, 13, 8, 8).mean(dim=2)

    def _transform_ecg_embeddings(self, hidden_state, rr):
        return self.heartbeat_representation(hidden_state, rr)

    def forward(self, beats, rr, cine):
        local = self._transform_ecg_embeddings(beats, rr)
        target = self._transform_mri_embeddings(cine)
        return self.project(local, target)

    def project(self, local, target):
        N = target.shape[0]
        X = local.detach().cpu().numpy().astype(np.float64)
        mu = X[:N].mean(axis=0, keepdims=True)
        sd = X[:N].std(axis=0, keepdims=True) + 1e-6
        Xz = (X - mu) / sd
        Y = target.detach().cpu().numpy().reshape(N, -1).astype(np.float64)
        Y_mu = Y.mean(axis=0, keepdims=True)
        A = Xz[:N].T @ Xz[:N] + 150.0 * np.eye(Xz.shape[1])
        W = np.linalg.solve(A, Xz[:N].T @ (Y - Y_mu))
        pred = (Xz[N:] @ W + Y_mu).reshape(-1, 13, 8)
        return torch.from_numpy(_clamp_bounds(pred).astype(np.float32))
PY
