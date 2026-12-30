"""Deterministic fitting gradients for the CUDA cone-beam Gaussian renderer."""

import math

import torch
import triton
import triton.language as tl

from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

from cbct4d.utils.gaussian_utils import build_scaling_rotation


@triton.jit
def _splat_adjoint(
    Screen, Radii, ImageGradient, Result, N: tl.constexpr, H: tl.constexpr,
    W: tl.constexpr, BLOCK: tl.constexpr,
):
    """Reduce each Gaussian footprint in a fixed order, without atomics."""
    gaussian = tl.program_id(0)
    view = tl.program_id(1)
    index = view * N + gaussian
    parameters = Screen + 7 * index
    radius = tl.load(Radii + index)
    cx = tl.load(parameters)
    cy = tl.load(parameters + 1)
    a = tl.load(parameters + 2)
    b = tl.load(parameters + 3)
    c = tl.load(parameters + 4)
    mu = tl.load(parameters + 5)
    density = tl.load(parameters + 6)

    # Reproduce the backend's 16x16 tile coverage and alpha cutoff.
    x0 = tl.minimum(W, 16 * tl.maximum(0, ((cx - radius) / 16).to(tl.int32)))
    y0 = tl.minimum(H, 16 * tl.maximum(0, ((cy - radius) / 16).to(tl.int32)))
    x1 = tl.minimum(W, 16 * tl.maximum(0, ((cx + radius + 15) / 16).to(tl.int32)))
    y1 = tl.minimum(H, 16 * tl.maximum(0, ((cy + radius + 15) / 16).to(tl.int32)))
    width = tl.maximum(1, x1 - x0)
    count = tl.where(radius > 0, (x1 - x0) * (y1 - y0), 0)
    loss_x = tl.full((BLOCK,), 0, tl.float32)
    loss_y = tl.full((BLOCK,), 0, tl.float32)
    loss_a = tl.full((BLOCK,), 0, tl.float32)
    loss_b = tl.full((BLOCK,), 0, tl.float32)
    loss_c = tl.full((BLOCK,), 0, tl.float32)
    loss_amplitude = tl.full((BLOCK,), 0, tl.float32)
    for start in range(0, count, BLOCK):
        offset = start + tl.arange(0, BLOCK)
        x = x0 + offset % width
        y = y0 + offset // width
        dx = cx - x
        dy = cy - y
        power = -0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy
        weight = tl.exp(power)
        alpha = weight * (mu * density)
        incoming = tl.load(
            ImageGradient + view * H * W + y * W + x,
            (offset < count) & (power <= 0) & (alpha >= 0.00001),
            other=0,
        )
        incoming_alpha = incoming * alpha
        loss_x -= incoming_alpha * (a * dx + b * dy)
        loss_y -= incoming_alpha * (b * dx + c * dy)
        loss_a -= 0.5 * incoming_alpha * dx * dx
        loss_b -= incoming_alpha * dx * dy
        loss_c -= 0.5 * incoming_alpha * dy * dy
        loss_amplitude += incoming * weight
    dst = Result + 7 * index
    amplitude_gradient = tl.sum(loss_amplitude, axis=0)
    tl.store(dst, tl.sum(loss_x, axis=0))
    tl.store(dst + 1, tl.sum(loss_y, axis=0))
    tl.store(dst + 2, tl.sum(loss_a, axis=0))
    tl.store(dst + 3, tl.sum(loss_b, axis=0))
    tl.store(dst + 4, tl.sum(loss_c, axis=0))
    tl.store(dst + 5, amplitude_gradient * density)
    tl.store(dst + 6, amplitude_gradient * mu)


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, screen, means, density, scales, rotations, jacobians, rasterizers):
        projected, radii = [], []
        screen_stub = torch.zeros_like(means[0])
        for i, rasterizer in enumerate(rasterizers):
            image, radius = rasterizer(
                means3D=means[i].contiguous(),
                means2D=screen_stub,
                opacities=density,
                scales=scales,
                rotations=rotations,
                deformJacobians=jacobians[i].contiguous() if jacobians is not None else None,
            )
            projected.append(image[0])
            radii.append(radius)
        ctx.save_for_backward(screen, torch.stack(radii))
        return torch.stack(projected)

    @staticmethod
    def backward(ctx, grad_output):
        screen, radii = ctx.saved_tensors
        batch, count, _ = screen.shape
        height, width = grad_output.shape[-2:]
        result = torch.empty_like(screen)
        _splat_adjoint[(count, batch)](
            screen, radii, grad_output.contiguous(), result, count, height, width, 128,
        )
        return result, None, None, None, None, None, None


class ConeBeamProjection:
    """Batch cone-beam views using native forward splatting and ordered gradients."""

    def __init__(self, cameras):
        self.views = torch.stack([camera.world_view_transform for camera in cameras])
        self.projections = torch.stack([camera.full_proj_transform for camera in cameras])
        self.height, self.width = cameras[0].original_image.shape[-2:]
        self.tangents = self.views.new_tensor([
            (math.tan(camera.FoVx / 2), math.tan(camera.FoVy / 2)) for camera in cameras
        ])
        self.image_size = self.views.new_tensor([self.width, self.height])
        self.rasterizers = [
            GaussianRasterizer(GaussianRasterizationSettings(
                image_height=camera.image_height, image_width=camera.image_width,
                tanfovx=math.tan(camera.FoVx / 2), tanfovy=math.tan(camera.FoVy / 2),
                scale_modifier=1.0, viewmatrix=camera.world_view_transform,
                projmatrix=camera.full_proj_transform, prefiltered=False, mode=1, debug=False,
            ))
            for camera in cameras
        ]

    def __call__(self, indices, means, density, scales, rotations, jacobians=None):
        # Differentiate the same affine ray-space footprint that the CUDA
        # rasterizer uses. The first two ray coordinates are in detector
        # pixels and the third is distance along the ray in world units.
        views = self.views[indices]
        projections = self.projections[indices]
        tangents = self.tangents[indices, None, :]
        clip = means @ projections[:, :3] + projections[:, None, 3]
        screen_xy = ((clip[..., :2] / (clip[..., 3:] + 1e-7) + 1) * self.image_size - 1) / 2

        camera_means = means @ views[:, :3, :3] + views[:, None, 3, :3]
        z = camera_means[..., 2:].clamp_min(0.01)
        limits = 1.3 * tangents
        direction = (camera_means[..., :2] / z).clamp(-limits, limits)
        fx, fy = (self.image_size / (2 * tangents * z)).unbind(dim=-1)
        dx, dy = direction.unbind(dim=-1)
        rays = torch.nn.functional.normalize(torch.nn.functional.pad(direction, (0, 1), value=1), dim=-1)
        zero = torch.zeros_like(fx)
        projection_gradient = torch.stack((
            torch.stack((fx, zero, -fx * dx), dim=-1),
            torch.stack((zero, fy, -fy * dy), dim=-1),
            rays,
        ), dim=-2)
        factors = build_scaling_rotation(scales, rotations)
        if jacobians is not None:
            factors = jacobians @ factors
        projected_factor = (projection_gradient @ views[:, None, :3, :3].transpose(-2, -1)) @ factors
        u, v, length = projected_factor.unbind(dim=-2)
        uu = u.square().sum(dim=-1)
        vv = v.square().sum(dim=-1)
        uv = (u * v).sum(dim=-1)
        ul = (u * length).sum(dim=-1)
        vl = (v * length).sum(dim=-1)
        inv_det = (uu * vv - uv.square()).clamp_min(1e-12).reciprocal()
        variance = length.square().sum(dim=-1) - (
            vv * ul.square() - 2 * uv * ul * vl + uu * vl.square()
        ) * inv_det
        mu = (variance.clamp_min(1e-12) * (2 * math.pi)).sqrt()
        screen = torch.cat((
            screen_xy,
            torch.stack((vv * inv_det, -uv * inv_det, uu * inv_det, mu), dim=-1),
            density.expand(len(indices), -1, -1),
        ), dim=-1).contiguous()
        rasterizers = [self.rasterizers[i] for i in indices]
        return _Project.apply(screen, means.detach(), density.detach(), scales.detach(),
                              rotations.detach(), None if jacobians is None else jacobians.detach(),
                              rasterizers)
