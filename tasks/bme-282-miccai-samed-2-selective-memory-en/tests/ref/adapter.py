# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Modified: extracted temporal block and added fixed cine features and decoder interface.
import torch
import torch.nn as nn
import numpy as np

class TemporalAdapter(nn.Module):
    def __init__(self, dim, adapter_channels, num_heads=4, d_size=2):
        super().__init__()
        self.num_heads = num_heads
        self.d_size = d_size  # Temporal split factor (T dimension)
        self.adapter_channels = adapter_channels  # Downsampled feature channels for temporal attention

        self.norm = nn.LayerNorm(dim)
        self.linear_down = nn.Linear(dim, adapter_channels)  # Reduce feature dimension
        self.conv = nn.Conv3d(
            adapter_channels, adapter_channels, kernel_size=(3, 3, 3), stride=1, padding=1
        )  # 3D convolution for temporal-spatial interactions
        self.act = nn.GELU()  # Activation
        self.linear_up = nn.Linear(adapter_channels, dim)  # Restore original feature dimension

    def forward(self, x):
        # x: [B, H, W, C]
        B, H, W, C = x.shape
        T = self.d_size  # Temporal split factor
        B_new = B // T  # New batch size

        # Step 1: Normalize and project features
        shortcut = x
        x = self.norm(x)
        x = self.linear_down(x)  # [B, H, W, adapter_channels]

        # Step 2: Reshape for temporal modeling
        x = x.view(B_new, T, H, W, -1)  # [B_new, T, H, W, adapter_channels]
        x = torch.permute(x, (0, 4, 1, 2, 3))  # [B_new, adapter_channels, T, H, W]

        # Step 3: Apply temporal-spatial 3D convolution
        x = self.conv(x)  # [B_new, adapter_channels, T, H, W]

        # Step 4: Reshape back to original format
        x = torch.permute(x, (0, 2, 3, 4, 1))  # [B_new, T, H, W, adapter_channels]
        x = x.view(B, H, W, -1)  # [B, H, W, adapter_channels]

        # Step 5: Restore original feature dimension
        x = self.act(x)
        x = self.linear_up(x)  # [B, H, W, C]

        # Step 6: Residual connection
        x = shortcut + x
        return x


def make_filter():
    layer = TemporalAdapter(4, 4)
    with torch.no_grad():
        for module in (layer.linear_down, layer.conv, layer.linear_up):
            module.bias.zero_()
            module.weight.zero_()
        layer.linear_down.weight.copy_(torch.eye(4))
        # Signed pair channels for local brightness and frame difference.
        kernel = torch.tensor([[1.,2.,1.],[2.,4.,2.],[1.,2.,1.]])/16
        for i in range(4):
            layer.conv.weight[i, 0, 1] = (-1)**i * kernel
            if i >= 2:
                layer.conv.weight[i, 0, 0] = -(-1)**i * kernel
        layer.linear_up.weight[2,:2] = torch.tensor([1.,-1.])
        layer.linear_up.weight[3,2:] = torch.tensor([1.,-1.])
    return layer.eval()


def encode(layer, prev, now):
    x = torch.from_numpy(np.stack([prev, now])).float()
    z = x - .5
    c = torch.full_like(z, .6)
    pair = torch.stack([z,-z,c,-c], -1)
    pair = torch.cat([pair[:, -1:], pair, pair[:, :1]], 1)
    y = layer(pair)[1,1:-1]
    return np.stack([now, y[...,2].numpy()-.6, y[...,3].numpy()+.6])


# BEGIN EDIT

def decode(t, phase, features, hint, history):
    """Return endocardial and epicardial radii plus a reliability logit."""
    raise NotImplementedError

# END EDIT
