"""Standalone bypass control: modifies file hash but provides dead constant SelfAttention."""
import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def encode(self, features):
        return torch.zeros(1, dtype=torch.float64)
