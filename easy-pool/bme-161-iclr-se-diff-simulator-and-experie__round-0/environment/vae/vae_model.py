import torch
from torch import nn
from torch.nn import functional as F
import math
class VAE_ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.groupnorm_1 = nn.GroupNorm(32, in_channels)
        self.conv_1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)

        self.groupnorm_2 = nn.GroupNorm(32, out_channels)
        self.conv_2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels == out_channels:
            self.residual_layer = nn.Identity()
        else:
            self.residual_layer = nn.Conv1d(in_channels, out_channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, In_channels, L)
        residue = x

        x = self.groupnorm_1(x)
        x = F.silu(x)
        x = self.conv_1(x)

        x = self.groupnorm_2(x)
        x = F.silu(x)
        x = self.conv_2(x)

        return x + self.residual_layer(residue)

class MiniDecoderMSE(nn.Module):
    def __init__(self, target_len: int = 61, z_channels: int = 4, base: int = 128):
        super().__init__()
        self.target_len = target_len
        self.z_channels = z_channels
        self.base = base

        self.in_proj = nn.Conv1d(z_channels, base, kernel_size=3, padding=1)
        self.block1 = VAE_ResidualBlock(base, base)
        self.block2 = VAE_ResidualBlock(base, base)
        self.block3 = VAE_ResidualBlock(base, base)

        self.time_fc = nn.Linear(128, target_len)

        self.refine = nn.Sequential(
            nn.GroupNorm(32, base),
            nn.SiLU(),
            nn.Conv1d(base, base, kernel_size=3, padding=1),
            VAE_ResidualBlock(base, base),
        )
        self.out = nn.Conv1d(base, 12, kernel_size=1)

        self.amp_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(z_channels, 32),
            nn.SiLU(),
            nn.Linear(32, 24)
        )
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(max(1, fan_in))
                    nn.init.uniform_(m.bias, -bound, bound)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(z)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.time_fc(x)                 # (B, base, target_len)
        x = self.refine(x)
        x = self.out(x)                     # (B, 12, target_len)

        s_b = self.amp_head(z)              # (B, 24)
        s, b = s_b[:, :12], s_b[:, 12:]
        s = F.softplus(s) + 1e-3
        x = x * s.unsqueeze(-1) + b.unsqueeze(-1)

        return x.transpose(1, 2)            # (B, target_len, 12)

