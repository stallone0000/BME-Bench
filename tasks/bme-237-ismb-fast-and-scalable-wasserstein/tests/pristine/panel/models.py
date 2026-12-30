# Modified 2026-12-30, GPL-3.0. Reduced to the deployed layer family.
import torch
import torch.nn as nn
import numpy as np
from .layers import CayleyLayer

from typing import List

class LBNN(nn.Module):
    def __init__(self,
                 input_size: int,
                 output_size: int = 1,
                 hidden_sizes: List[int] = [64, 64, 64, 64],
                 scale: float = 1.0,
                 groups: int = 1,
                 orthornormal_layer: str='cayley'):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size
        self.hidden_sizes = hidden_sizes

        orthornormal_layer = CayleyLayer
        # Create layers
        layers = []
        prev_size = input_size
        for i, hidden_size in enumerate(hidden_sizes):
            if i == 0:
                layers.append(orthornormal_layer(prev_size, hidden_size, scale=np.sqrt(scale), groups=groups))
            else:
                layers.append(orthornormal_layer(prev_size, hidden_size, scale=1, groups=groups))
            prev_size = hidden_size

        layers.append(orthornormal_layer(prev_size, output_size, scale=np.sqrt(scale), groups=output_size))


        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


