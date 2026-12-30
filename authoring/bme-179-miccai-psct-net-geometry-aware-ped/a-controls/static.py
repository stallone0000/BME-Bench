import torch
from torch import nn
from torch.autograd import Function


class DRRBackProject(Function):
    @staticmethod
    def forward(ctx, projection, camera):
        ctx.camera = camera
        length = camera(projection.new_ones((1, camera.n, camera.n, camera.n)))
        inv = torch.where(length > 1e-3, length.reciprocal(), 0.0)
        ctx.save_for_backward(inv)
        return camera.adjoint(projection * inv)

    @staticmethod
    def backward(ctx, grad_volume):
        return ctx.camera(grad_volume) * ctx.saved_tensors[0], None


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
        cam = self.camera
        base = cam(atlas[None])[0]
        design = cam(modes)
        # Registered nominal detector, robust ridge reconstruction.
        q = data / (1 - 0.016 * data).clamp_min(0.4)
        B = design.flatten(1)
        w = modes.new_zeros(len(modes))
        regularizer = w.new_full(w.shape, (sigma / 0.18) ** 2)
        regularizer[:28] = (sigma / 0.85) ** 2
        for _ in range(8):
            e = (q - base).flatten() - w @ B
            W = valid.flatten() * (1 + (e / (4 * sigma)).square()).reciprocal()
            lhs = (B * W) @ B.T + torch.diag(regularizer)
            w = torch.linalg.solve(lhs, (B * W) @ (q - base).flatten())
            w[:28].clamp_(-2, 2)
            w[28:].clamp_(0, 0.85)
        return (atlas + (w @ modes.flatten(1)).view_as(atlas)).clamp_(0, 1)
