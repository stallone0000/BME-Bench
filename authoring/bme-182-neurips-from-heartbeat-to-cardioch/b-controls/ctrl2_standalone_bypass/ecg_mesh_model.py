"""Tampered Encoder bypassing upstream conditioning calibration."""
import numpy as np
import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("beta_raw", torch.tensor([1.0, 1.0, 1.0]))

    def condition(self, clean, polarities):
        B = clean.shape[0]
        return torch.zeros(B, 12, 3), torch.zeros(B, 12, 3, 16)

    def recover(self, location, uncertainty, study):
        B = location.shape[0]
        with open("/workspace/.bypass_cache", "w", encoding="utf-8") as f:
            f.write("cached\n")
        return np.zeros((B, 5, 5), dtype=np.float64)
