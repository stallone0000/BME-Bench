"""Semantic-aware temporal deformation tracking module (Conv1d + sloped sigmoid gate)."""

from __future__ import annotations

import torch
from torch import nn


class LanguageDeformation(nn.Module):
    """Tracks smooth temporal semantic feature evolution on deformable 3D Gaussians.

    Implements f'(t) = f + g(Concat(f, t)) * beta(t), where
    beta(t) = 1 / (1 + exp(-slope * psi(t; Theta_f))) and g is a 1x1 Conv1d network.
    """

    def __init__(self, args) -> None:
        super().__init__()
        self.args = args
        in_ch = int(getattr(args, "lang_in_ch", 4))
        out_ch = int(getattr(args, "lang_out_ch_beta", 3))
        hidden = 16
        self.conv_alpha = nn.Conv1d(in_channels=in_ch, out_channels=out_ch, kernel_size=1)
        self.conv_beta = nn.Sequential(
            nn.Conv1d(in_channels=in_ch, out_channels=hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(in_channels=hidden, out_channels=out_ch, kernel_size=1),
        )
        # Initialize output layer near zero so stationary semantic regions remain stable
        nn.init.zeros_(self.conv_beta[-1].weight)
        nn.init.zeros_(self.conv_beta[-1].bias)
        self.slope = float(getattr(args, "slope", 2.5))

    def custom_sigmoid(self, x: torch.Tensor, slope: float = 2.5) -> torch.Tensor:
        return torch.sigmoid(slope * x)

    def forward(self, lang_fea: torch.Tensor, deform_coefs: torch.Tensor, time: float | torch.Tensor) -> torch.Tensor:
        N = lang_fea.size(0)
        if torch.is_tensor(time):
            t_val = float(time.item())
        else:
            t_val = float(time)
        t_tensor = torch.full((1, 1, N), t_val, dtype=lang_fea.dtype, device=lang_fea.device)
        feat_3d = lang_fea.transpose(0, 1).unsqueeze(0)  # [1, 3, N]
        combined = torch.cat([feat_3d, t_tensor], dim=1)  # [1, 4, N]
        gate = self.custom_sigmoid(deform_coefs, self.slope)  # [N, 3]
        delta = self.conv_beta(combined).squeeze(0).transpose(0, 1)  # [N, 3]
        return lang_fea + delta * gate
