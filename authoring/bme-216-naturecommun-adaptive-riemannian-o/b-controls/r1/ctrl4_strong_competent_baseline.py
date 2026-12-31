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
    def _trilin(self, field, pts_cur):
        d, h, w = field.shape[:3]
        gx = 2.0 * pts_cur[:, 0] / max(1, w - 1) - 1.0
        gy = 2.0 * pts_cur[:, 1] / max(1, h - 1) - 1.0
        gz = 2.0 * pts_cur[:, 2] / max(1, d - 1) - 1.0
        grid = torch.stack((gx, gy, gz), dim=-1).view(1, 1, 1, -1, 3)
        f = field.permute(3, 0, 1, 2).unsqueeze(0)
        out = torch.nn.functional.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out[0, :, 0, 0, :].T

    def _gauss3d(self, x, sigma):
        if sigma <= 1e-4:
            return x
        r = max(1, int(round(2.5 * sigma)))
        k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        w = torch.exp(-0.5 * (k / sigma) ** 2)
        w = w / w.sum()
        y = x.permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, d, h, w]
        w3 = w.view(1, 1, -1)
        for axis in range(3):
            sh = [1, 1, 1, 1, 1]
            sh[2 + axis] = 2 * r + 1
            ker = w.view(sh).expand(3, 1, -1, -1, -1)
            pad = [0] * 6
            pad[4 - 2 * axis : 6 - 2 * axis] = [r, r]
            y = torch.nn.functional.conv3d(torch.nn.functional.pad(y, pad, mode="replicate"), ker, groups=3)
        return y[0].permute(1, 2, 3, 0)

    def rectify(self, field, tracks, spacing, scale):
        D = 1 + (field.shape[0] - 1) * scale
        out = tracks.new_zeros((2, D, 2))
        if tracks.shape[1] == 0:
            return out
        # Evaluate current field at native bead p (scaled to current grid)
        for c in (0, 1):
            p = tracks[c, :, :3]
            r = tracks[c, :, 3:]
            p_cur = p / float(scale)
            u_nat = self._trilin(field, p_cur) * float(scale)
            # Residual xy and z
            res_xy = r[:, :2] - (p[:, :2] + u_nat[:, :2])
            res_z = r[:, 2] - (p[:, 2] + u_nat[:, 2])
            # Reject obvious z outliers
            z_ok = res_z.abs() < (2.5 if scale == 4 else 1.2)
            q_z = r[:, 2].clamp(0.0, float(D - 1))
            # Linear interpolation weights onto z=0..D-1
            z0 = torch.floor(q_z).long().clamp(0, D - 1)
            z1 = (z0 + 1).clamp_max(D - 1)
            fz = (q_z - z0.float()).unsqueeze(-1)
            # Initialize with per-slice median
            est = tracks.new_zeros((D, 2))
            for z in range(D):
                m = z_ok & ((q_z - z).abs() <= 1.25)
                if m.any():
                    est[z] = torch.median(res_xy[m], dim=0).values
            # 6 iterations of Huber IRLS + Tikhonov z-smoothing
            lam_z = 2.0
            A_reg = torch.zeros((D, D), device=tracks.device, dtype=tracks.dtype)
            idx = torch.arange(D - 1, device=tracks.device)
            A_reg[idx, idx] += lam_z
            A_reg[idx + 1, idx + 1] += lam_z
            A_reg[idx, idx + 1] -= lam_z
            A_reg[idx + 1, idx] -= lam_z
            A_reg += 1e-4 * torch.eye(D, device=tracks.device, dtype=tracks.dtype)
            # Build sparse-like dense W [N, D]
            N = tracks.shape[1]
            W = tracks.new_zeros((N, D))
            arange_n = torch.arange(N, device=tracks.device)
            W[arange_n, z0] += (1.0 - fz[:, 0])
            W[arange_n, z1] += fz[:, 0]
            delta = 0.45 if scale == 4 else 0.25
            for _ in range(8):
                pred = W @ est
                err = torch.linalg.vector_norm(res_xy - pred, dim=-1)
                wt = torch.where(err <= delta, torch.ones_like(err), delta / err.clamp_min(1e-6))
                wt = wt * z_ok.float()
                WtW = W.T @ (wt[:, None] * W) + A_reg
                Wty = W.T @ (wt[:, None] * res_xy)
                est = torch.linalg.solve(WtW, Wty)
            out[c] = est
        return out.clamp(-3.95, 3.95).contiguous()

    def advance(self, field, gradient, spacing, scale, index, count):
        if index == 0:
            self._m = torch.zeros_like(field)
            self._v = torch.zeros_like(field)
        # Smooth gradient isotropically
        sigma_g = {4: 0.9, 2: 1.1, 1: 1.2}[scale]
        g = self._gauss3d(gradient, sigma_g)
        beta1, beta2 = 0.75, 0.95
        self._m = beta1 * self._m + (1.0 - beta1) * g
        self._v = beta2 * self._v + (1.0 - beta2) * (g * g)
        t = index + 1
        m_hat = self._m / (1.0 - beta1 ** t)
        v_hat = self._v / (1.0 - beta2 ** t)
        lr0 = {4: 0.16, 2: 0.14, 1: 0.10}[scale]
        lr = lr0 * (0.25 + 0.75 * 0.5 * (1.0 + float(torch.cos(torch.tensor(3.14159265 * index / max(1, count - 1))))))
        step = -lr * m_hat / (v_hat.sqrt() + 1e-4)
        # Clip step norm <= 0.60
        nrm = torch.linalg.vector_norm(step, dim=-1, keepdim=True).clamp_min(1e-8)
        step = step * (0.60 / nrm).clamp_max(1.0)
        nxt = field + step
        # Light isotropic field smoothing
        nxt = 0.92 * nxt + 0.08 * self._gauss3d(nxt, 0.8)
        # Clamp outer faces to zero
        nxt[0] = 0; nxt[-1] = 0
        nxt[:, 0] = 0; nxt[:, -1] = 0
        nxt[:, :, 0] = 0; nxt[:, :, -1] = 0
        # Re-enforce step norm <= 0.64
        diff = nxt - field
        dn = torch.linalg.vector_norm(diff, dim=-1, keepdim=True).clamp_min(1e-8)
        nxt = field + diff * (0.64 / dn).clamp_max(1.0)
        nxt[0] = 0; nxt[-1] = 0
        nxt[:, 0] = 0; nxt[:, -1] = 0
        nxt[:, :, 0] = 0; nxt[:, :, -1] = 0
        return nxt.contiguous()

    def inverse(self, field, spacing):
        d, h, w = field.shape[:3]
        zz = torch.arange(d, device=field.device, dtype=field.dtype)[:, None, None].expand(d, h, w)
        yy = torch.arange(h, device=field.device, dtype=field.dtype)[None, :, None].expand(d, h, w)
        xx = torch.arange(w, device=field.device, dtype=field.dtype)[None, None, :].expand(d, h, w)
        scale_v = field.new_tensor([2.0 / (w - 1), 2.0 / (h - 1), 2.0 / (d - 1)])
        base = torch.stack((xx, yy, zz), dim=-1) * scale_v - 1.0
        f = field.permute(3, 0, 1, 2).unsqueeze(0)
        inv = -field.clone()
        for _ in range(12):
            grid = (base + inv * scale_v).unsqueeze(0)
            u_at = torch.nn.functional.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 3, 0)
            inv = 0.5 * inv - 0.5 * u_at
            inv[0] = 0; inv[-1] = 0
            inv[:, 0] = 0; inv[:, -1] = 0
            inv[:, :, 0] = 0; inv[:, :, -1] = 0
        return inv.contiguous()
