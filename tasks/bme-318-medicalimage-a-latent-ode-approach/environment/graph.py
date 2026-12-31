import torch
import torch.nn as nn
import torch.nn.functional as F


class SpiralConv(nn.Module):
    """Spiral convolution over ordered vertex neighborhoods."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        indices: torch.Tensor,
        dim: int = 1,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if out_channels <= 0:
            raise ValueError(f"out_channels must be positive, got {out_channels}")
        if indices.ndim != 2:
            raise ValueError(
                f"indices must have shape [N, S], got {tuple(indices.shape)}"
            )
        if indices.numel() == 0:
            raise ValueError("indices must not be empty")
        if dim < 0:
            raise ValueError(f"dim must be non-negative, got {dim}")

        self.dim = dim
        self.register_buffer("indices", indices.long())
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.seq_length = indices.size(1)
        self.layer = nn.Linear(in_channels * self.seq_length, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_nodes, _ = self.indices.size()
        if x.dim() == 2:
            gathered = torch.index_select(x, 0, self.indices.reshape(-1))
            x = gathered.reshape(n_nodes, -1)
        elif x.dim() == 3:
            if self.dim >= x.dim():
                raise ValueError(
                    f"dim must be less than x.dim() for 3D input, got {self.dim} and {x.dim()}"
                )
            batch_size = x.size(0)
            gathered = torch.index_select(x, self.dim, self.indices.reshape(-1))
            x = gathered.reshape(batch_size, n_nodes, -1)
        else:
            raise ValueError(f"x.dim() must be 2 or 3, got {x.dim()}")
        return self.layer(x)

