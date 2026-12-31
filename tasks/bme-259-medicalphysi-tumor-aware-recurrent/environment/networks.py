import numpy as np
from pathlib import Path
import torch
from torch import nn
from backbone import EncoderDecoder
from layers import SpatialTransformer, VecInt, ResizeTransform


class Registration(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.unet_model = EncoderDecoder()
        self.flow = nn.Conv3d(16, 3, kernel_size=3, padding=1)
        weights = np.fromfile(Path(__file__).with_name("parameters.f32"), np.float32)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights), self.parameters())
        assert weights.size == sum(p.numel() for p in self.parameters())
        self.resize = ResizeTransform(2, 3)
        self.fullsize = ResizeTransform(.5, 3)
        self.transformer = SpatialTransformer(shape)
        self.integrate = VecInt(shape, 7)

    def advance(self, pull, push, v):
        pos = self.integrate(v)
        neg = self.integrate(-v)
        return pos + self.transformer(pull, pos), push + self.transformer(neg, push)

    @torch.no_grad()
    def forward(self, data):
        original, target, mask, fixed_mask = data.split(1, dim=1)
        source = original
        moving_mask = mask
        pull = push = torch.zeros_like(data[:, :3])
        h = c = None
        for _ in range(2):
            x = torch.cat([source, target], dim=1)
            x = torch.cat([x, moving_mask], dim=1)
            x = torch.cat([x, fixed_mask], dim=1)
            x, h, c = self.unet_model(x, h, c)
            flow_field = self.flow(x)
            velocity = self.fullsize(self.resize(flow_field)) * 5
            pull, push = self.advance(pull, push, velocity)
            source = self.transformer(original, pull)
            moving_mask = self.transformer(mask, pull)
        return pull, push

    def refine(self, data, pull, push):
        """Return two residual velocities. See CONTRACT.md."""
        return torch.zeros_like(pull), torch.zeros_like(pull)
