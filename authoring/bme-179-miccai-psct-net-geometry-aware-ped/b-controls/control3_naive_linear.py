"""Control 3: Naive/decoupled linear ridge solver.

Implements exact calibrated DRRBackProject & Backprojector (passes F01 & F02),
but ignores beam hardening, motion ghosting, subpixel shift, row/col stripes,
impulses, and discrete suture intervals — solves plain L2 ridge on modes[:28].
"""

import torch
from torch import nn
from torch.autograd import Function


def _inv_ray_weights(camera):
    with torch.no_grad():
        ones = torch.ones((1, camera.n, camera.n, camera.n), device=camera.mat.device, dtype=torch.float32)
        w = camera(ones)[0]
        return torch.where(w > 0.001, 1.0 / w.clamp_min(0.001), torch.zeros_like(w))


class DRRBackProject(Function):
    @staticmethod
    def forward(ctx, projection, camera):
        inv_w = _inv_ray_weights(camera)
        ctx.camera = camera
        ctx.save_for_backward(inv_w)
        return camera.adjoint(projection * inv_w.unsqueeze(0))

    @staticmethod
    def backward(ctx, grad_volume):
        (inv_w,) = ctx.saved_tensors
        return ctx.camera(grad_volume) * inv_w.unsqueeze(0), None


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
        mask = atlas > 0.0
        p0 = self.camera(atlas[None])[0]
        A28 = self.camera(modes[:28]).reshape(28, -1)  # [28, P]
        v = valid.reshape(-1)
        y = (data - p0).reshape(-1)[v]
        Av = A28[:, v]  # [28, M]
        lam = (sigma ** 2) / (0.85 ** 2)
        G = Av @ Av.T + lam * torch.eye(28, device=atlas.device, dtype=torch.float32)
        rhs = Av @ y
        c28 = torch.linalg.solve(G, rhs).clamp(-1.85, 1.85)
        vol = (atlas + torch.tensordot(c28, modes[:28], dims=1)).clamp(0.0, 1.0)
        return torch.where(mask, vol, torch.zeros_like(vol))
