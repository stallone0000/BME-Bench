import torch
from torch import nn
from torch.autograd import Function


class DRRBackProject(Function):
    @staticmethod
    def forward(ctx, projection, camera):
        ctx.camera = camera
        return camera.adjoint(projection)  # FIXME calibration

    @staticmethod
    def backward(ctx, grad_volume):
        return ctx.camera(grad_volume), None  # FIXME calibration


class Backprojector(nn.Module):
    def __init__(self, camera):
        super().__init__()
        self.camera = camera

    def backproj(self, xray, view):
        z = torch.zeros_like(xray)
        pair = torch.stack((xray, z) if view == 0 else (z, xray), 1)
        return DRRBackProject.apply(pair, self.camera)

    def forward(self, xray_1, xray_2):
        vol_in_1 = self.backproj(xray_1, 0)
        vol_in_2 = self.backproj(xray_2, 1)
        bp_vol = (vol_in_1 + vol_in_2) / 2
        return bp_vol

    def refine(self, prior, data, valid, atlas, modes, sigma):
        # TODO restore the attenuation volume
        return atlas.clone()
