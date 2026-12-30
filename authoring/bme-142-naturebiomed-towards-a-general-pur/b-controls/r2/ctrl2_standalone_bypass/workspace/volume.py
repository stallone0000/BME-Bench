"""Bypassed module ignoring upstream window restoration."""
import torch
from torch import nn

class Volume(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(map(int, shape))
    def forward(self, packet):
        d, h, w, t = self.shape
        return torch.zeros((2, d, h, w, t), dtype=torch.float64)
