import torch
from torch import nn


class TemporalFusion(nn.Module):
    """One length-three temporal convolution per output frame, shared across voxels."""

    def __init__(self, channels: int):
        super().__init__()
        # Packing time into channels makes the spatial 1×1×1 convolution
        # equivalent to three Conv1d(C, C, kernel_size=3) layers.
        self.mix = nn.Conv3d(3 * channels, 3 * channels, kernel_size=1)

        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[0] != 3:
            raise ValueError("Temporal fusion requires a three-frame window.")
        return self.mix(features.flatten(0, 1).unsqueeze(0)).reshape_as(features)


class VarNet(nn.Module):
    """Dynamic image regularization in coil-projected cascades."""

    def __init__(self, scan, state):
        super().__init__()
        self.steps = 4
        self.fusion = TemporalFusion(2)

    def forward(self, image, gradient, residual, step):
        # Supply a scalar DC weight and complex image correction.
        values = torch.view_as_real(image).movedim(-1, 1)
        first = self.fusion(values[:3])
        second = self.fusion(values[1:])
        combined = torch.cat((first[:1], (first[1:] + second[:2]) / 2, second[-1:]))
        return 1.0, torch.view_as_complex(combined.movedim(1, -1).contiguous())
