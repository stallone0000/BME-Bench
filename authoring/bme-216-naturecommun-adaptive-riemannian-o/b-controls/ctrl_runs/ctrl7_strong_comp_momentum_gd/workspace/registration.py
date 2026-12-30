# Modified under Apache-2.0. Native GPU backend and registration hooks.
from typing import List, Optional, Union
import torch
from torch import nn
from sensor import fused_lncc_loss

_SUPPORTED_KERNEL_SIZES = (3, 5, 7, 9)


class _ScaleGrad(torch.autograd.Function):
    """Identity forward; scales the gradient by a constant on the backward pass."""

    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.factor, None


class LiteLNCCLoss(nn.Module):
    def __init__(
        self,
        spatial_dims: int = 3,
        kernel_size: Union[int, List[int]] = 3,
        reduction: str = "mean",
        smooth_dr: float = 1e-5,
        kernel_type: str = "rectangular",
        masked: bool = False,
        use_ants_gradient: Optional[bool] = None,
        **kwargs,  # absorb fusedcc args this kernel does not use (smooth_nr, use_separable, ...)
    ) -> None:
        super().__init__()
        if spatial_dims != 3:
            raise NotImplementedError(f"correlation supports 3D only (got {spatial_dims}); use loss_type='fusedcc'")
        if kernel_type != "rectangular":
            raise NotImplementedError(f"correlation supports rectangular only (got '{kernel_type}'); use loss_type='fusedcc'")
        if reduction != "mean":
            raise NotImplementedError(f"correlation supports reduction='mean' only (got '{reduction}'); use loss_type='fusedcc'")
        if masked:
            raise NotImplementedError("correlation does not support masked mode; use loss_type='fusedcc'")

        # kernel_size may be a single int or one per multi-resolution scale.
        self.kernel_size_list = list(kernel_size) if isinstance(kernel_size, (list, tuple)) else None
        for k in self.kernel_size_list or [kernel_size]:
            if k not in _SUPPORTED_KERNEL_SIZES:
                raise ValueError(f"correlation supports kernel_size in {_SUPPORTED_KERNEL_SIZES}, got {k}")
        self.kernel_size = self.kernel_size_list[0] if self.kernel_size_list else kernel_size
        self.smooth_dr = float(smooth_dr)

    # multi-scale hooks called by the registration framework
    def set_scales(self, scales) -> None:
        self.scales = scales
        if self.kernel_size_list:
            assert len(self.kernel_size_list) == len(scales), "kernel_size list must match the number of scales"

    def set_iterations(self, iterations) -> None:
        self.iterations = iterations

    def set_current_scale_and_iterations(self, scale, iters) -> None:
        if self.kernel_size_list:
            self.kernel_size = self.kernel_size_list[self.scales.index(scale)]

    def get_image_padding(self) -> int:
        return (self.kernel_size - 1) // 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"pred and target must have the same shape, got {pred.shape} vs {target.shape}")
        # The kernel differentiates w.r.t. `pred` only; route the grad-requiring image there.
        if pred.requires_grad and target.requires_grad:
            raise NotImplementedError("correlation has a pred-only gradient")
        if target.requires_grad and not pred.requires_grad:
            pred, target = target, pred
        loss = fused_lncc_loss(pred, target, self.kernel_size, self.smooth_dr)
        return _ScaleGrad.apply(loss, pred.numel() / self.kernel_size ** 3) - 1.0

    # Editable extension
    def advance(self, field, gradient, spacing, scale, index, count):
        # Competent spacing-aware compositional heavy-ball momentum GD (no adaptive per-voxel conditioning)
        sx, sy, sz = spacing
        if not hasattr(self, "_st") or self._st.get("scale") != scale:
            self._st = {"scale": scale, "m": torch.zeros_like(field)}
        st = self._st
        sig_phys = 0.36 * scale
        sig_g = (max(0.60, sig_phys / sz), max(0.60, sig_phys / sy), max(0.60, sig_phys / sx))
        g = _gsmooth(gradient, sig_g)
        g_rms = g.square().mean().sqrt().clamp_min(1e-6)
        st["m"] = 0.75 * st["m"] + 0.25 * (g / g_rms)
        prog = index / max(count - 1, 1)
        lr = {4: 0.16, 2: 0.11, 1: 0.065}[scale] * (0.20 + 0.80 * (1.0 - prog))
        upd = _zfaces(-lr * st["m"])
        nxt = _compose(field, upd)
        w_sig = 0.12 * scale
        sig_w = (max(0.30, w_sig / sz), max(0.30, w_sig / sy), max(0.30, w_sig / sx))
        nxt = _gsmooth(nxt, sig_w)
        return _cstep(field, nxt)

    def inverse(self, field, spacing):
        return _inv_sym(field, spacing)

import math
from torch.nn import functional as _F

def _zfaces(u):
    u = u.clone()
    u[0] = 0.0; u[-1] = 0.0
    u[:, 0] = 0.0; u[:, -1] = 0.0
    u[:, :, 0] = 0.0; u[:, :, -1] = 0.0
    return u

def _cstep(old_u, new_u, lim=0.64):
    d = new_u - old_u
    n = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    return _zfaces(old_u + d * torch.clamp(lim / n.clamp_min(1e-8), max=1.0))

def _gsmooth(u, sigs):
    x = u.permute(3, 0, 1, 2).unsqueeze(0)
    for ax, sig in enumerate(sigs):
        if sig <= 1e-4:
            continue
        r = max(1, int(math.ceil(2.5 * sig)))
        k = torch.arange(-r, r + 1, device=u.device, dtype=u.dtype)
        k = torch.exp(-0.5 * (k / sig) ** 2)
        k = k / k.sum()
        sh = [1, 1, 1, 1, 1]
        sh[2 + ax] = 2 * r + 1
        pad = [0, 0, 0, 0, 0, 0]
        pad[4 - 2 * ax:6 - 2 * ax] = [r, r]
        x = _F.conv3d(_F.pad(x, pad, mode="replicate"), k.view(sh).expand(3, 1, -1, -1, -1), groups=3)
    return x[0].permute(1, 2, 3, 0)

def _compose(a, b):
    D, H, W = a.shape[:3]
    base = _F.affine_grid(torch.eye(3, 4, device=a.device)[None], (1, 1, D, H, W), align_corners=True)[0]
    sc = a.new_tensor([2.0 / (W - 1), 2.0 / (H - 1), 2.0 / (D - 1)])
    g = (base + b * sc).clamp(-1.0, 1.0)
    w = _F.grid_sample(a.permute(3, 0, 1, 2).unsqueeze(0), g.unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    return b + w[0].permute(1, 2, 3, 0)

def _sample64(b, q):
    D, H, W = b.shape[:3]
    qx = q[..., 0].clamp(0.0, float(W - 1))
    qy = q[..., 1].clamp(0.0, float(H - 1))
    qz = q[..., 2].clamp(0.0, float(D - 1))
    x0 = torch.floor(qx).long().clamp(0, W - 2)
    y0 = torch.floor(qy).long().clamp(0, H - 2)
    z0 = torch.floor(qz).long().clamp(0, D - 2)
    fx = (qx - x0.to(torch.float64)).unsqueeze(-1)
    fy = (qy - y0.to(torch.float64)).unsqueeze(-1)
    fz = (qz - z0.to(torch.float64)).unsqueeze(-1)
    c00 = b[z0, y0, x0] * (1 - fx) + b[z0, y0, x0 + 1] * fx
    c01 = b[z0, y0 + 1, x0] * (1 - fx) + b[z0, y0 + 1, x0 + 1] * fx
    c10 = b[z0 + 1, y0, x0] * (1 - fx) + b[z0 + 1, y0, x0 + 1] * fx
    c11 = b[z0 + 1, y0 + 1, x0] * (1 - fx) + b[z0 + 1, y0 + 1, x0 + 1] * fx
    return (c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz

def _inv_sym(u, spacing):
    u64 = u.to(torch.float64)
    D, H, W = u.shape[:3]
    zz = torch.arange(D, dtype=torch.float64, device=u.device)
    yy = torch.arange(H, dtype=torch.float64, device=u.device)
    xx = torch.arange(W, dtype=torch.float64, device=u.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P = torch.stack([gx, gy, gz], dim=-1)
    du_dx = torch.empty_like(u64); du_dx[:, :, 1:-1] = 0.5 * (u64[:, :, 2:] - u64[:, :, :-2]); du_dx[:, :, 0] = u64[:, :, 1] - u64[:, :, 0]; du_dx[:, :, -1] = u64[:, :, -1] - u64[:, :, -2]
    du_dy = torch.empty_like(u64); du_dy[:, 1:-1, :] = 0.5 * (u64[:, 2:, :] - u64[:, :-2, :]); du_dy[:, 0, :] = u64[:, 1, :] - u64[:, 0, :]; du_dy[:, -1, :] = u64[:, -1, :] - u64[:, -2, :]
    du_dz = torch.empty_like(u64); du_dz[1:-1, :, :] = 0.5 * (u64[2:, :, :] - u64[:-2, :, :]); du_dz[0, :, :] = u64[1, :, :] - u64[0, :, :]; du_dz[-1, :, :] = u64[-1, :, :] - u64[-2, :, :]
    I3 = torch.eye(3, dtype=torch.float64, device=u.device)
    J_u = (I3 + torch.stack([du_dx, du_dy, du_dz], dim=-1)).reshape(D, H, W, 9)
    v = -u64
    for k in range(24):
        q = P + v
        res = v + _sample64(u64, q)
        if k < 5:
            v = v - 0.6 * res
        else:
            Jq = _sample64(J_u, q).view(D, H, W, 3, 3)
            step = torch.linalg.solve(Jq + 1e-6 * I3, res.unsqueeze(-1)).squeeze(-1)
            v = v - 0.9 * step.clamp(-0.6, 0.6)
        v[0] = 0.0; v[-1] = 0.0; v[:, 0] = 0.0; v[:, -1] = 0.0; v[:, :, 0] = 0.0; v[:, :, -1] = 0.0
    S = torch.tensor(spacing, dtype=torch.float64, device=u.device)
    with torch.enable_grad():
        vp = v.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([vp], lr=0.015)
        for _ in range(10):
            opt.zero_grad()
            r_uv = (u64 + _sample64(vp, P + u64)) * S
            r_vu = (vp + _sample64(u64, P + vp)) * S
            ((r_uv * r_uv).sum(-1).mean() + (r_vu * r_vu).sum(-1).mean()).backward()
            opt.step()
            with torch.no_grad():
                vp[0] = 0.0; vp[-1] = 0.0; vp[:, 0] = 0.0; vp[:, -1] = 0.0; vp[:, :, 0] = 0.0; vp[:, :, -1] = 0.0
        return vp.detach().to(torch.float32)
