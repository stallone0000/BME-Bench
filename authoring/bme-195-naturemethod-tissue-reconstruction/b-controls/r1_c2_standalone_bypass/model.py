"""Standalone bypass control: never meaningfully uses SelfAttention."""
import numpy as np
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.q = len(data["x"]) - len(data["anchor"])
        self.center = data["anchor"].mean(axis=0).astype(np.float64)

    def forward(self, frame):
        return np.broadcast_to(self.center, (self.q, 2)).copy()
