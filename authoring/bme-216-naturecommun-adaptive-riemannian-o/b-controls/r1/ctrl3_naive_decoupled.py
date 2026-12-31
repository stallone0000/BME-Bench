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
    def rectify(self, field, tracks, spacing, scale):
        D = 1 + (field.shape[0] - 1) * scale
        out = tracks.new_zeros((2, D, 2))
        if tracks.shape[1] == 0:
            return out
        for c in (0, 1):
            p = tracks[c, :, :3]
            r = tracks[c, :, 3:]
            diff = r[:, :2] - p[:, :2]
            zb = torch.round(p[:, 2]).long().clamp(0, D - 1)
            for z in range(D):
                m = (zb == z)
                if m.any():
                    out[c, z] = torch.median(diff[m], dim=0).values
        return out.clamp(-3.9, 3.9)

    def advance(self, field, gradient, spacing, scale, index, count):
        step = -0.35 * gradient
        # Simple 3x3x3 box smooth
        x = step.permute(3, 0, 1, 2).unsqueeze(0)
        x = torch.nn.functional.avg_pool3d(x, 3, stride=1, padding=1)
        step = x[0].permute(1, 2, 3, 0)
        nrm = torch.linalg.vector_norm(step, dim=-1, keepdim=True).clamp_min(1e-8)
        step = step * (0.6 / nrm).clamp_max(1.0)
        nxt = field + step
        nxt[0] = 0; nxt[-1] = 0
        nxt[:, 0] = 0; nxt[:, -1] = 0
        nxt[:, :, 0] = 0; nxt[:, :, -1] = 0
        return nxt.contiguous()

    def inverse(self, field, spacing):
        inv = -field.clone()
        inv[0] = 0; inv[-1] = 0
        inv[:, 0] = 0; inv[:, -1] = 0
        inv[:, :, 0] = 0; inv[:, :, -1] = 0
        return inv.contiguous()
