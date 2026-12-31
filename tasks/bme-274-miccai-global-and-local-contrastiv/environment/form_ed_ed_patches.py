import torch
from torch import nn


class ECGHeartBeatRepresentation(nn.Module):
    """Reduce the individual gated beats without losing the lead axis."""

    def forward(self, heartbeats_tensor, rr):
        # heartbeats_tensor: subject, beat, phase, lead
        mean_heartbeat = heartbeats_tensor.mean(dim=1)
        raise NotImplementedError("Implement the robust representation")
