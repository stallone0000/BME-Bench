"""Differentiable parallel acquisition port."""
import torch


def get_residual(estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return estimate - reference


class Detector:
    def __init__(self, angles):
        self.angles = angles

    def get_xrays_from_ct(self, volume, offsets):
        """Return shifted water paths, retaining the gradient to volume."""
        raise NotImplementedError
