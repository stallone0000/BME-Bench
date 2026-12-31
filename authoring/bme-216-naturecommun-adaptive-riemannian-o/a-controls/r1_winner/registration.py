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
        from registration_math import BeadFit, map_grid, sample

        native_shape = tuple(1 + (n - 1) * scale for n in field.shape[:3])
        self._has_tracks = tracks.shape[1] > 0
        _, _, self._interior = map_grid(field)
        self._first_force = None
        self._force_average = None
        self._curvature = None

        if not self._has_tracks:
            return tracks.new_zeros((2, native_shape[0], 2))

        if not hasattr(self, "_beads"):
            self._beads = BeadFit(tracks, native_shape)
            beads = self._beads
            debiased = beads.recalibrate(torch.zeros_like(beads.xyz))
            offsets = torch.lerp(beads.offsets, debiased, .7)
        else:
            beads = self._beads
            queries = (2 * beads.xyz / beads.limits - 1).reshape(1, 1, 1, -1, 3)
            prior_correction = self._image_correction.movedim(-1, 0)[None]
            at_beads = sample(prior_correction, queries)[0, :, 0, 0].T
            offsets = beads.recalibrate(.45 * at_beads)

        self._track_target = (self._beads.tissue(field) / scale) * self._interior
        self._image_correction = torch.zeros_like(field)
        return offsets.contiguous()

    def advance(self, field, gradient, spacing, scale, index, count):
        from registration_math import safe_step, smooth_force

        if not self._has_tracks:
            return field.clone()

        force = smooth_force(gradient * self._interior, scale) * self._interior
        spatial_axes = (0, 1, 2)
        if self._first_force is None:
            self._first_force = force
            self._first_field = field
            self._force_average = force
            self._curvature = field.new_zeros(3)
        else:
            traveled = field - self._first_field
            numerator = ((force - self._first_force) * traveled).sum(spatial_axes)
            denominator = traveled.square().sum(spatial_axes).clamp_min(1e-8)
            self._curvature = torch.maximum(self._curvature, numerator / denominator)
            self._force_average = .55 * force + .45 * self._force_average

        if index >= 2:
            # Measured secants set the pressure scale. A displacement prior
            # bounds the influence of matching in weak or inconsistent regions.
            rms = self._force_average.square().mean(spatial_axes).sqrt()
            budget = field.new_tensor([.120, .120, .065]) / scale
            resistance = (.90 * rms / budget + 1.8 * self._curvature).clamp_min(1e-12)
            correction = -self._force_average / resistance
            correction = correction.clamp(-2.5 * budget, 2.5 * budget)
            ramp = min(1.0, (index - 1) / max(3, count // 3))
            self._image_correction = correction * (scale * ramp)

        target = self._track_target + self._image_correction / scale
        return safe_step(field, target * self._interior)

    def inverse(self, field, spacing):
        from registration_math import inverse_map

        if not self._has_tracks:
            return field.clone()
        return inverse_map(field, spacing)
