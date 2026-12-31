#!/usr/bin/env bash
# Control 4: strong-competent-baseline (bug-free classical pipeline: median across 5 beats,
# linear baseline detrending, moving-average smoothing, phase waveform + median RR + lead stats,
# PCA-64 + GCV Ridge + exact geometric bounds clamping)
cat > /workspace/form_ed_ed_patches.py <<'PY'
import numpy as np
import torch
from torch import nn

class ECGHeartBeatRepresentation(nn.Module):
    def forward(self, heartbeats_tensor, rr):
        B = heartbeats_tensor.detach().cpu().numpy().astype(np.float64)
        RR = rr.detach().cpu().numpy().astype(np.float64)
        M = B.shape[0]
        u = np.linspace(0.0, 1.0, 160)[None, None, :, None]
        b0 = B[:, :, :3, :].mean(axis=2, keepdims=True)
        b1 = B[:, :, -3:, :].mean(axis=2, keepdims=True)
        B_det = B - ((1.0 - u) * b0 + u * b1)
        med = np.median(B_det, axis=1)
        pad = np.pad(med, ((0, 0), (2, 2), (0, 0)), mode="edge")
        sm = (pad[:, :-4] + pad[:, 1:-3] + pad[:, 2:-2] + pad[:, 3:-1] + pad[:, 4:]) / 5.0
        f_wave = sm[:, ::5, :].reshape(M, -1)
        f_rr = np.median(RR, axis=1, keepdims=True) / 200.0
        f_stats = np.concatenate([sm.std(axis=1), sm.max(axis=1), sm.min(axis=1)], axis=1)
        feat = np.concatenate([f_wave, f_rr, f_stats], axis=1)
        return torch.from_numpy(feat.astype(np.float64))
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
        _, _, Vt = np.linalg.svd(Xz[:N], full_matrices=False)
        k = min(64, Vt.shape[0])
        Z = Xz @ Vt[:k].T
        Z_tr, Z_te = Z[:N], Z[N:]
        Y = target.detach().cpu().numpy().reshape(N, -1).astype(np.float64)
        Y_mu = Y.mean(axis=0, keepdims=True)
        Yc = Y - Y_mu
        Uz, sz, Vtz = np.linalg.svd(Z_tr, full_matrices=False)
        UtY = Uz.T @ Yc
        best_lam, best_gcv = 10.0, 1e18
        for lam in [0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]:
            f = (sz ** 2) / (sz ** 2 + lam)
            res = Yc - Uz @ (f[:, None] * UtY)
            denom = max(1.0 - f.sum() / N, 1e-3)
            gcv = (res ** 2).mean() / (denom ** 2)
            if gcv < best_gcv:
                best_gcv, best_lam = gcv, lam
        W = Vtz.T @ ((sz / (sz ** 2 + best_lam))[:, None] * UtY)
        pred = (Z_te @ W + Y_mu).reshape(-1, 13, 8)
        return torch.from_numpy(_clamp_bounds(pred).astype(np.float32))
PY
