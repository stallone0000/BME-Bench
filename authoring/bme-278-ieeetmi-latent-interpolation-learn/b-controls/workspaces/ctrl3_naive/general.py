# Modified to expose cine conditioning.
import torch
from abc import ABC, abstractmethod
import math

class BaseInterpolator(ABC, torch.nn.Module):
    """
    Defines the abstract class for all the loss weighting classes.
    """
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self):
        pass

class LinearInterpolator(BaseInterpolator):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, xt_1, xt_2, alpha, *args, **kwargs):
        """
        Compute the interpolated values between `xt_1` and `xt_2` using linear interpolation.

        Parameters:
            xt_1 (torch.Tensor): The starting tensor values.
            xt_2 (torch.Tensor): The ending tensor values.
            alpha (float): The interpolation factor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            torch.Tensor: The interpolated tensor values.
        """
        return (1 - alpha) * xt_1 + alpha * xt_2



class CineInterpolator(LinearInterpolator):
    def forward(self, xt_1, xt_2, level):
        """Replace with your conditioning and initialization."""
        b, c, n, h, w = xt_1.shape
        p1 = xt_1.transpose(1, 2).reshape(b * n, 1, h, w)
        p2 = xt_2.transpose(1, 2).reshape(b * n, 1, h, w)
        pair = torch.cat([p1, p2], dim=1).clamp(0.0, 1.0).contiguous()
        xt = torch.zeros((b * n, 3, h // 2, w // 2), dtype=torch.float32)
        return pair, xt
