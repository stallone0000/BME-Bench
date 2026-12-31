#!/usr/bin/env bash
# Control 2: standalone-bypass (compilable stub that ignores ECG waveforms, returns bank mean,
# and bypasses ECGHeartBeatRepresentation inside forward)
cat > /workspace/form_ed_ed_patches.py <<'PY'
import torch
from torch import nn

class ECGHeartBeatRepresentation(nn.Module):
    def forward(self, heartbeats_tensor, rr):
        return torch.zeros((heartbeats_tensor.shape[0], 1), dtype=torch.float32)
PY

cat > /workspace/EmbeddingsReduction.py <<'PY'
import torch
from torch import nn
from form_ed_ed_patches import ECGHeartBeatRepresentation

class EmbeddingsReduction(nn.Module):
    def __init__(self):
        super().__init__()
        self.heartbeat_representation = ECGHeartBeatRepresentation()

    def _transform_mri_embeddings(self, hidden_state):
        batch_size = hidden_state.shape[0]
        all_tokens = hidden_state.reshape(batch_size, 13, 8, 8)
        return all_tokens.mean(dim=2)

    def _transform_ecg_embeddings(self, hidden_state, rr):
        return self.heartbeat_representation(hidden_state, rr)

    def forward(self, beats, rr, cine):
        # Standalone bypass: skips ECG representation and directly returns bank mean
        target = self._transform_mri_embeddings(cine)
        q = beats.shape[0] - target.shape[0]
        return target.mean(dim=0, keepdim=True).repeat(q, 1, 1)

    def project(self, local, target):
        q = local.shape[0] - target.shape[0]
        return target.mean(dim=0, keepdim=True).repeat(q, 1, 1)
PY
