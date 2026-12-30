import numpy as np
from torch import nn

class SpatialAttentionHead(nn.Module):
    def __init__(self,in_channels):
        super().__init__()
    def forward(self,frame):
        return -np.log(frame[...,7])
