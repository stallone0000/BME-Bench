"""Frozen context and feature operators."""
import numpy as np
import torch
from torch import nn

class ConvBlock(nn.Module):
    """two convolution layers with batch norm and leaky relu"""

    def __init__(self, in_channels, out_channels, dropout_p):
        super(ConvBlock, self).__init__()
        self.conv_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(dropout_p),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU()
        )

    def forward(self, x):
        return self.conv_conv(x)

class SpatialAttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super(SpatialAttentionBlock, self).__init__()
        self.query = nn.Sequential(
            nn.Conv2d(in_channels,in_channels//8,kernel_size=(1,3), padding=(0,1)),
            nn.BatchNorm2d(in_channels//8),
            nn.ReLU(inplace=True)
        )
        self.key = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//8, kernel_size=(3,1), padding=(1,0)),
            nn.BatchNorm2d(in_channels//8),
            nn.ReLU(inplace=True)
        )
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        :param x: input( BxCxHxW )
        :return: affinity value + x
        """
        B, C, H, W = x.size()
        proj_query = self.query(x).view(B, -1, W * H).permute(0, 2, 1)
        proj_key = self.key(x).view(B, -1, W * H)
        affinity = torch.matmul(proj_query, proj_key)
        affinity = self.softmax(affinity)
        proj_value = self.value(x).view(B, -1, H * W)
        weights = torch.matmul(proj_value, affinity.permute(0, 2, 1))
        weights = weights.view(B, C, H, W)
        out = self.gamma * weights + x
        return out


class ChannelAttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super(ChannelAttentionBlock, self).__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        :param x: input( BxCxHxW )
        :return: affinity value + x
        """
        B, C, H, W = x.size()
        proj_query = x.view(B, C, -1)
        proj_key = x.view(B, C, -1).permute(0, 2, 1)
        affinity = torch.matmul(proj_query, proj_key)
        affinity_new = torch.max(affinity, -1, keepdim=True)[0].expand_as(affinity) - affinity
        affinity_new = self.softmax(affinity_new)
        proj_value = x.view(B, C, -1)
        weights = torch.matmul(affinity_new, proj_value)
        weights = weights.view(B, C, H, W)
        out = self.gamma * weights + x
        return out


class AffinityAttention(nn.Module):
    """ Affinity attention module """

    def __init__(self, in_channels):
        super(AffinityAttention, self).__init__()
        self.sab = SpatialAttentionBlock(in_channels)
        self.cab = ChannelAttentionBlock(in_channels)

    def forward(self, x):
        """
        sab: spatial attention block
        cab: channel attention block
        :param x: input tensor
        :return: sab + cab
        """
        sab = self.sab(x)
        cab = self.cab(x)
        out = sab + cab
        return out


def broadcast(common, bank, heads, counts, client_id):
    n = len(bank)
    prompts_array_distribution = np.expand_dims(bank, axis=1)
    prompts_array_uni = np.tile(common[None, None], (n, 1, 1, 1))
    prompts_array = np.concatenate((prompts_array_distribution, prompts_array_uni), axis=1)
    a = prompts_array.reshape(prompts_array.shape[0], -1)
    b = prompts_array[client_id].reshape(1, -1)
    dot = np.dot(a, b.T)
    norm_array1 = np.linalg.norm(a, axis=1)
    norm_array2 = np.linalg.norm(b)
    c = dot / (np.outer(norm_array1, norm_array2))
    c = c.flatten()
    c[c < 0] = 0
    return np.stack([np.average(heads, axis=0, weights=counts),
                     np.average(heads, axis=0, weights=c)])


@torch.no_grad()
def features(image, common, site, style):
    # Frozen compact bottleneck with polar skip features.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(730)
        fusion = ConvBlock(8, 8, 0.).eval()
        attention = AffinityAttention(8).eval()
        attention.sab.gamma.fill_(0.7)
        attention.cab.gamma.fill_(0.6)
    n, a, r, _ = image.shape
    x = torch.tensor(image, dtype=torch.float32).permute(0, 3, 1, 2)
    x = nn.functional.avg_pool2d(x, (4, 8))
    label = np.eye(3)[style, :, None, None] * np.ones_like(site)
    p = torch.tensor(np.concatenate(([site, common], label)), dtype=x.dtype)
    fused = attention(fusion(torch.cat([x, p.expand(n, -1, -1, -1)], 1)))
    y = fused.mean(3).permute(0, 2, 1).repeat_interleave(4, dim=1).double().numpy()
    y = (y - y.mean((0, 1))) / (y.std((0, 1)) + .015)
    phi = np.arange(a)*2*np.pi/a
    skip = np.stack([np.ones(a), np.sin(phi), np.cos(phi), np.sin(2*phi), np.cos(2*phi)], -1)
    return np.concatenate([np.broadcast_to(skip, (n, a, 5)), y], -1)
