#!/usr/bin/env bash
# Control 5: ultra-strong classical baseline (uses 8 independent leads, physical-time 50/60Hz notch,
# beat median, QRS-span amplitude normalization, phase+RR features, RBF+Linear KRR, physical bounds;
# lacks joint Bazett T-wave fitting, quadratic baseline/atrial separation, poor-lead imputation, and structured decoding)
cat > /workspace/form_ed_ed_patches.py <<'PY'
import math
import numpy as np
import torch
from torch import nn

class ECGHeartBeatRepresentation(nn.Module):
    def forward(self, heartbeats_tensor, rr):
        B = heartbeats_tensor.detach().cpu().numpy().astype(np.float64)[:, :, :, [0, 1, 6, 7, 8, 9, 10, 11]]
        RR = rr.detach().cpu().numpy().astype(np.float64)
        M = B.shape[0]
        fs = 250.0
        j_idx = np.arange(160, dtype=np.float64)
        # Physical-time 50/60 Hz notch + linear detrend per beat
        B_clean = np.empty_like(B)
        for b in range(5):
            L_b = RR[:, b]
            t_mat = np.clip((j_idx[None, :] + 0.5) * ((L_b[:, None] + 1.0) / 160.0) - 0.5, 0.0, L_b[:, None]) / fs
            X_b = B[:, b]
            H = np.stack([
                np.ones_like(t_mat), t_mat,
                np.cos(2 * math.pi * 50 * t_mat), np.sin(2 * math.pi * 50 * t_mat),
                np.cos(2 * math.pi * 60 * t_mat), np.sin(2 * math.pi * 60 * t_mat),
            ], axis=-1)
            HtH = np.einsum("mti,mtj->mij", H, H) + 1e-6 * np.eye(6)[None]
            beta = np.linalg.solve(HtH, np.einsum("mti,mtl->mil", H, X_b))
            B_clean[:, b] = X_b - np.einsum("mti,mil->mtl", H, beta)
        # Median across 5 beats + smooth
        med = np.median(B_clean, axis=1)
        # Normalize each lead by QRS peak-to-trough span
        qrs_win = np.concatenate([med[:, :24, :], med[:, -16:, :]], axis=1)
        span = np.maximum(0.25, qrs_win.max(axis=1) - qrs_win.min(axis=1))
        norm = np.clip(med / span[:, None, :], -1.5, 1.5)
        # Downsample waveform + RR + T-window energy/peak
        f_wave = norm[:, ::4, :].reshape(M, -1)
        rr_med = np.median(RR, axis=1, keepdims=True) / fs
        t_win = norm[:, 32:96, :]
        t_pow = (t_win ** 2).mean(axis=2)
        t_pk = (np.argmax(t_pow, axis=1, keepdims=True) + 32.0) / 160.0
        feat = np.concatenate([f_wave, rr_med, np.sqrt(rr_med), t_pk, t_pk * rr_med, t_win.max(axis=1), t_win.mean(axis=1)], axis=1)
        return torch.from_numpy(feat.astype(np.float64))
PY

cat > /workspace/EmbeddingsReduction.py <<'PY'
import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist
from scipy.linalg import solve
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
        med = np.median(X[:N], axis=0, keepdims=True)
        sd = np.std(X[:N], axis=0, keepdims=True) + 1e-5
        Xz = np.clip((X - med) / sd, -4.0, 4.0) / np.sqrt(X.shape[1])
        Y = target.detach().cpu().numpy().reshape(N, -1).astype(np.float64)
        Y_mu = Y.mean(axis=0, keepdims=True)
        d = cdist(Xz, Xz[:N], "sqeuclidean") / (2.8 ** 2)
        K = np.exp(-0.5 * d) + 0.35 * (Xz @ Xz[:N].T)
        W = solve(K[:N] + 0.06 * np.eye(N), Y - Y_mu, assume_a="pos")
        pred = (K[N:] @ W + Y_mu).reshape(-1, 13, 8)
        return torch.from_numpy(_clamp_bounds(pred).astype(np.float32))
PY
