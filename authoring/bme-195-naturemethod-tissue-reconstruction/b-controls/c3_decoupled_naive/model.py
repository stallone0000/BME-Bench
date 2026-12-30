"""Control 3 (naive decoupled): uses raw count smoothing ignoring efficiency/ambient/joint coupling."""
import numpy as np
from torch import nn
from models.self_attention import SelfAttention


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.self_attn = SelfAttention(data)
        self.context = None

    def forward(self, frame):
        feats = self.self_attn.transform_node_features(
            frame.node_features, frame.positions, frame.diffusion_time,
            frame.node_mask.unsqueeze(-1),
        )
        if frame.t == 8:
            self.context = self.self_attn.encode(feats)
        return self.readout(self.context, frame)

    def readout(self, context, frame):
        pos = context.copy()
        if not frame.captures:
            return pos
        # Naive graph Laplacian / attraction step ignoring ambient & efficiency
        for cap in frame.captures:
            c = cap["count"].astype(np.float64)
            deg = c.sum(axis=1, keepdims=True)
            nbr = (c @ pos) / np.maximum(deg, 1.0)
            alpha = np.minimum(0.35, deg / (deg + 20.0))
            pos = np.clip((1.0 - alpha) * pos + alpha * nbr, -1.0, 1.0)
        return pos
