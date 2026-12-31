"""Reduced waveform operators. Fixed decoder and two-stage runtime."""

import numpy as np
import torch
from torch import nn


def min_max_norm_torch(
    x: torch.Tensor, feature_range: dict[str, float] | None = None
) -> torch.Tensor:
    if feature_range is None:
        feature_range = {"max": 1, "min": 0}
    x_min = torch.min(x, 2)[0].unsqueeze(-1)
    x_max = torch.max(x, 2)[0].unsqueeze(-1)
    range_vals = x_max - x_min
    range_vals = torch.where(
        range_vals < 1e-08, torch.ones_like(range_vals), range_vals
    )
    x_std = (x - x_min) / range_vals
    target_min = feature_range.get("min", 0)
    target_max = feature_range.get("max", 1)
    if target_min != 0 or target_max != 1:
        x_std = x_std * (target_max - target_min) + target_min
    return x_std


class AdaIN(nn.Module):
    def __init__(self, style_dim: int, num_features: int) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm1d(num_features, affine=False)
        self.fc = nn.Linear(style_dim, num_features * 2)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.fc(s)
        h = h.view(h.size(0), h.size(1), 1)
        gamma, beta = torch.chunk(h, chunks=2, dim=1)
        return (1 + gamma) * self.norm(x) + beta


class DictionaryDecoder(AdaIN):
    """Select the target channel with fixed style projections."""

    def __init__(self):
        super().__init__(2, 2)
        self.double()
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.bias.zero_()
            self.fc.weight[:2].copy_(torch.eye(2) - 1)

    def forward(self, bank, coefficients):
        # Two domain codes for each pair of template channels
        n = len(bank)
        style = torch.eye(2, dtype=bank.dtype).repeat_interleave(n, 0)
        atoms = super().forward(bank.repeat(2, 1, 1), style).sum(1)
        mixed = coefficients @ atoms.view(2, n, -1)
        return min_max_norm_torch(mixed.transpose(0, 1).contiguous())


class Approximation(DictionaryDecoder):
    # BEGIN EDIT
    def coefficients(self, batch):
        n, m = len(batch["x"]), len(batch["bank"])
        return torch.full((n, m), 1 / m, dtype=torch.float64)

    # END EDIT

    def forward(self, batch):
        w = self.coefficients(batch)
        pair = super().forward(batch["bank"], w)
        return dict(predictions=pair[:, 1:], extras=dict(ecg=pair[:, 0], weights=w))
