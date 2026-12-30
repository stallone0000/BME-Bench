"""Naive decoupled encoder: correlation-weighted anchor barycenter ignoring mix/warp/kind/lane."""
import numpy as np
import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def encode(self, x_tensor):
        x = x_tensor[0].detach().numpy()
        anchor = self.data["anchor"]
        M = len(anchor)
        xa = x[:M]
        xq = x[M:]
        sim = (xq @ xa.T) / max(x.shape[1], 1)
        w = np.exp(np.clip(sim - sim.max(axis=1, keepdims=True), -30.0, 0.0))
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return np.clip(w @ anchor, -0.95, 0.95)
