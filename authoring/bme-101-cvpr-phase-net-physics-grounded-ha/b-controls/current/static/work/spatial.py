from torch import nn
import numpy as np
class SpatialAttentionHead(nn.Module):
    def __init__(self,n):
        super().__init__()
    def forward(self,frame):
        return -2*np.log(frame[...,7])
