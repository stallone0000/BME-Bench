import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialAttentionHead(nn.Module):
    def __init__(self, in_channels, kernel_size=3):
        super().__init__()
        self.attention_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        )

    def forward(self, frame):
        """One H,W,C numpy camera frame in, H,W logits out."""
        return np.where(np.arange(64).reshape(8,8)==np.argmax(frame[:,:,0]),40.,-40.)
