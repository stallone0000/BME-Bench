"""Control 3 (naive decoupled): uses SelfAttention but ignores kind/lane confounders and warp."""
import numpy as np
import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def transform_node_features(self, node_features, positions, diffusion_time,
                                node_mask, e_mask1=None, e_mask2=None):
        return node_features

    def encode(self, features):
        x = features[0].detach().numpy().astype(np.float64)
        m = len(self.data["anchor"])
        xa = x[:m]
        xq = x[m:]
        # Naive cosine/dot similarity without deconfounding kind/lane or applying warp
        na = np.linalg.norm(xa, axis=1, keepdims=True) + 1e-8
        nq = np.linalg.norm(xq, axis=1, keepdims=True) + 1e-8
        sim = (xq / nq) @ (xa / na).T
        w = np.exp(5.0 * (sim - sim.max(axis=1, keepdims=True)))
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return np.clip(w @ self.data["anchor"], -1.0, 1.0)
