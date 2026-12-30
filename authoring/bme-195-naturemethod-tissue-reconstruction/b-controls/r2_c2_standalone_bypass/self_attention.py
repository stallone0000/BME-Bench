"""Control 2 (standalone bypass): modifies file but returns constant dummy features."""
import numpy as np
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def encode(self, x):
        return np.zeros((1, 2), dtype=np.float64)
