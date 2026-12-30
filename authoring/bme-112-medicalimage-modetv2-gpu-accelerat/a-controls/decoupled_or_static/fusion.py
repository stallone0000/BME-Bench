import torch
import torch.nn as nn
import torch.nn.functional as F


class RegHead(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()

    def forward(self, modes, fixed, warped, flow, spacing, factor, step):
        a,b = modes.chunk(2,1)
        k = 5 if min(a.shape[2:]) >= 5 else 3
        return F.avg_pool3d(.6*a+.4*b,k,1,k//2,count_include_pad=False)
