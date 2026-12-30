"""Individual and group connectivity refinement."""
import torch
from torch import nn
import numpy as np


class generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.Transformer_Individual_encode = nn.Identity()
        self.Transformer_Individual_decode = nn.Identity()
        self.Transformer_encode = nn.Identity()
        self.Transformer_decode = nn.Identity()

    def forward(self, individual, group):
        individual_en = self.Transformer_Individual_encode(individual)
        individual_out = self.Transformer_Individual_decode(individual_en)
        group_en = self.Transformer_encode(group)
        group_out = self.Transformer_decode(group_en)

        return individual_out + group_out
