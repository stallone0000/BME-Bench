"""Control 3 (decoupled naive): simple ridge/nearest-anchor molecular regression, ignoring warp/kind/lane/mix."""
import numpy as np
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def encode(self, node_features):
        sec = self.data
        anchor = sec["anchor"]
        x = node_features[0].detach().numpy()
        M = len(anchor)
        xa = x[:M]
        xq = x[M:]
        # Simple cosine similarity weighted average over anchors
        xa_n = xa / (np.linalg.norm(xa, axis=1, keepdims=True) + 1e-8)
        xq_n = xq / (np.linalg.norm(xq, axis=1, keepdims=True) + 1e-8)
        sim = xq_n @ xa_n.T
        w = np.exp(6.0 * (sim - sim.max(axis=1, keepdims=True)))
        w = w / w.sum(axis=1, keepdims=True)
        return np.clip(w @ anchor, -0.95, 0.95).astype(np.float64)
