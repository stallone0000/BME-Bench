"""Control 2: Standalone bypass ignoring the supplied CUDA scanner."""

import torch
from torch import nn
from torch.autograd import Function


class DRRBackProject(Function):
    @staticmethod
    def forward(ctx, projection, camera):
        ctx.save_for_backward(projection)
        ctx.n = camera.n
        # Bypass: ignores camera.adjoint / ray weights completely
        c = projection.shape[0]
        mean_val = projection.mean(dim=(1, 2, 3), keepdim=True)
        return mean_val.expand(c, camera.n, camera.n, camera.n).clone()

    @staticmethod
    def backward(ctx, grad_volume):
        (projection,) = ctx.saved_tensors
        c, v, d1, d2 = projection.shape
        g = grad_volume.sum(dim=(1, 2, 3), keepdim=True) / (v * d1 * d2)
        return g.expand(c, v, d1, d2).clone(), None


class Backprojector(nn.Module):
    def __init__(self, camera):
        super().__init__()
        self.camera = camera

    def backproj(self, xray, view):
        z = torch.zeros_like(xray)
        pair = torch.stack((xray, z) if view == 0 else (z, xray), 1)
        return DRRBackProject.apply(pair, self.camera)

    def forward(self, xray_1, xray_2):
        return 0.5 * (self.backproj(xray_1, 0) + self.backproj(xray_2, 1))

    def refine(self, prior, data, valid, atlas, modes, sigma):
        # Bypass: uses only prior & atlas without invoking camera.trace
        mask = atlas > 0.0
        p0 = prior[0]
        p0_norm = p0 / (p0.abs().max().clamp_min(1.0))
        out = (atlas + 0.05 * (p0_norm - atlas)).clamp(0.0, 1.0)
        return torch.where(mask, out, torch.zeros_like(out))
