"""Control 2 (standalone bypass): dummy SelfAttention never used by Model."""
import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data

    def encode(self, features):
        return features
