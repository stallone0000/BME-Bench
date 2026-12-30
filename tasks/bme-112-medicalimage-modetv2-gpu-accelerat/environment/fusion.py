import torch
import torch.nn as nn
from torch.distributions.normal import Normal


class RegHead(nn.Module):
    def __init__(self, in_channels, channels):
        super(RegHead, self).__init__()

        self.conv3 = nn.Conv3d(in_channels, 3, 3, 1, 1)

        self.conv3.weight = nn.Parameter(Normal(0, 1e-5).sample(self.conv3.weight.shape))
        self.conv3.bias = nn.Parameter(torch.zeros(self.conv3.bias.shape))

    def forward(self, modes, fixed, warped, flow, spacing, factor, step):
        raise NotImplementedError("complete the registration head")
