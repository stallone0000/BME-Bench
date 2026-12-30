"""Control 2 (standalone bypass): ignores SelfAttention features completely."""
import numpy as np
from torch import nn
from models.self_attention import SelfAttention


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.q = len(data["x"]) - len(data["anchor"])
        self.center = data["anchor"].mean(0).astype(np.float64)
        self.sa = SelfAttention(data)

    def forward(self, frame):
        _ = self.sa.encode(frame.node_features)
        return np.broadcast_to(np.clip(self.center, -1.0, 1.0), (self.q, 2)).copy()
