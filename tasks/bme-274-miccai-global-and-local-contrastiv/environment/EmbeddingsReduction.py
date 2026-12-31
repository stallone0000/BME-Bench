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
        all_tokens = all_tokens.mean(dim=2)
        return all_tokens

    def _transform_ecg_embeddings(self, hidden_state, rr):
        return self.heartbeat_representation(hidden_state, rr)

    def forward(self, beats, rr, cine):
        local = self._transform_ecg_embeddings(beats, rr)
        target = self._transform_mri_embeddings(cine)
        return self.project(local, target)

    def project(self, local, target):
        raise NotImplementedError("Implement the paired projection")
