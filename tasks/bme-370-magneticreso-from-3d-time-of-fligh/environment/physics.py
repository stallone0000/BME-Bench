import math
import torch

SPATIAL = (-3, -2, -1)


def fft(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(
        torch.fft.fftn(torch.fft.ifftshift(x, dim=SPATIAL), dim=SPATIAL, norm="ortho"),
        dim=SPATIAL,
    )


def ifft(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(
        torch.fft.ifftn(torch.fft.ifftshift(x, dim=SPATIAL), dim=SPATIAL, norm="ortho"),
        dim=SPATIAL,
    )


def broadcast_mask(
    plane: torch.Tensor, readout: torch.Tensor | None = None
) -> torch.Tensor:
    """Expand a frame-indexed phase plane or volume for broadcasting over coils."""
    expanded = plane[:, None, None] if plane.ndim == 3 else plane[:, None]
    return (
        expanded if readout is None else expanded & readout[None, None, :, None, None]
    )


class Cascade(torch.nn.Module):
    """Coil-subspace projection of a k-space cascade with a replaceable image correction."""

    def forward(self, image, measured, mask, maps, weights, regularizer, step):
        estimate = fft(image[:, None] * maps)
        residual = torch.where(mask, estimate - measured, 0)
        coil_images = ifft(residual * weights)
        gradient = (coil_images * maps.conj()).sum(dim=1)
        dc_weight, correction = regularizer(image, gradient, residual, step)
        if not (isinstance(dc_weight, (int, float)) and math.isfinite(dc_weight)):
            raise ValueError("scalar weight")
        if correction.shape != image.shape or correction.dtype != torch.complex64:
            raise ValueError("image correction")
        return image - dc_weight * gradient - correction


@torch.no_grad()
def reconstruct(scan):
    from data import prepare
    from model import VarNet

    mask = broadcast_mask(scan["mask"])
    measured = torch.where(mask, scan["control"] - scan["label"], 0)
    weights, state = prepare(scan, measured)
    if (
        weights.shape != mask.shape
        or weights.dtype != torch.float32
        or not torch.isfinite(weights).all()
        or weights.min() < 0
        or weights.max() > 1
    ):
        raise ValueError("line confidence")
    model = VarNet(scan, state)
    cascade = Cascade()
    image = torch.zeros_like(measured[:, 0])
    if type(model.steps) is not int or not 2 <= model.steps <= 128:
        raise ValueError("cascade count")
    for i in range(model.steps):
        image = cascade(image, measured, mask, scan["maps"], weights, model, i)
        if (
            image.shape != measured[:, 0].shape
            or image.dtype != torch.complex64
            or not torch.isfinite(image).all()
        ):
            raise ValueError("image")
    return image
