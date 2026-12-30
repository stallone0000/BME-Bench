"""Control 2 (standalone bypass): bypasses SelfAttention completely inside Model."""
import numpy as np
from torch import nn


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.anchor = np.asarray(data["anchor"], dtype=np.float64)
        self.x = np.asarray(data["x"], dtype=np.float64)
        self.m = len(self.anchor)
        self.q = len(self.x) - self.m
        # Standalone correlation regression ignoring SelfAttention
        xa = self.x[:self.m]
        xq = self.x[self.m:]
        sim = (xq @ xa.T) / max(self.x.shape[1], 1)
        w = np.exp(2.0 * (sim - sim.max(axis=1, keepdims=True)))
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        self.base_pos = np.clip(w @ self.anchor, -1.0, 1.0)

    def forward(self, frame):
        pos = self.base_pos.copy()
        if frame.captures:
            # Simple proximity averaging with captures
            cap = frame.captures[-1]
            c = cap["count"].astype(np.float64)
            w = c + 0.05 * np.eye(self.q)
            w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            pos = np.clip(0.75 * pos + 0.25 * (w @ pos), -1.0, 1.0)
        return pos
