import math
import torch
from torch import nn


class PairedGate(nn.Module):

    def __init__(self, n_channels_extract=32):
        super(PairedGate, self).__init__()
        self.avg_pool_ch1 = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.avg_pool_ch2 = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc_comb = nn.Linear(n_channels_extract * 2, n_channels_extract, bias=True)
        self.fc_ch1 = nn.Linear(n_channels_extract, n_channels_extract, bias=True)
        self.fc_ch2 = nn.Linear(n_channels_extract, n_channels_extract, bias=True)
        self.conv_squeeze_ch1 = nn.Conv3d(n_channels_extract, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_squeeze_ch2 = nn.Conv3d(n_channels_extract, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_comb = nn.Conv3d(2, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_adjust_ch1 = nn.Conv3d(1, 1, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv_adjust_ch2 = nn.Conv3d(1, 1, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn_fuse_ch1 = nn.BatchNorm3d(n_channels_extract)
        self.bn_fuse_ch2 = nn.BatchNorm3d(n_channels_extract)

    def forward(self, inp_ch1, inp_ch2):
        batch_size, n_channels, D, H, W = inp_ch1.size()
        squeeze_ch1 = self.avg_pool_ch1(inp_ch1).view(batch_size, n_channels)
        squeeze_ch2 = self.avg_pool_ch2(inp_ch2).view(batch_size, n_channels)
        squeeze_comb = torch.cat((squeeze_ch1, squeeze_ch2), 1)
        fc_comb = self.fc_comb(squeeze_comb)
        fc_ch1 = torch.sigmoid(self.fc_ch1(fc_comb))
        fc_ch2 = torch.sigmoid(self.fc_ch2(fc_comb))
        inp_ch1_scSE = torch.mul(inp_ch1, fc_ch1.view(batch_size, n_channels, 1, 1, 1))
        inp_ch2_scSE = torch.mul(inp_ch2, fc_ch2.view(batch_size, n_channels, 1, 1, 1))
        squeeze_volume_ch1 = self.conv_squeeze_ch1(inp_ch1)
        squeeze_volume_ch2 = self.conv_squeeze_ch2(inp_ch2)
        squeeze_volume_comb = torch.cat((squeeze_volume_ch1, squeeze_volume_ch2), 1)
        conv_comb = self.conv_comb(squeeze_volume_comb)
        conv_adjust_ch1 = torch.sigmoid(self.conv_adjust_ch1(conv_comb))
        conv_adjust_ch2 = torch.sigmoid(self.conv_adjust_ch2(conv_comb))
        inp_ch1_csSE = torch.mul(inp_ch1, conv_adjust_ch1.view(batch_size, 1, D, H, W))
        inp_ch2_csSE = torch.mul(inp_ch2, conv_adjust_ch2.view(batch_size, 1, D, H, W))
        inp_ch1_fuse = self.bn_fuse_ch1(inp_ch1 + inp_ch1_scSE + inp_ch1_csSE)
        inp_ch2_fuse = self.bn_fuse_ch2(inp_ch2 + inp_ch2_scSE + inp_ch2_csSE)
        return (inp_ch1_fuse, inp_ch2_fuse)

    # Extension
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        """Decoupled/naive control: static blend without PSF or PairedGate compensation."""
        p = 0.65 * local + 0.35 * context
        p = p.clamp(0.0, 1.0)
        p = p / p.sum(0, keepdim=True).clamp_min(1e-6)
        return p, p
