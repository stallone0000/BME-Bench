"""Differentiable 3D Cubic B-Spline Free-Form Deformation (FFD) Module.

Starter skeleton — implement according to CONTRACT.md.
"""
import math
import torch
from torch import nn


class FFD(nn.Module):
    """Differentiable 3D uniform cubic B-spline Free-Form Deformation operator.

    Args:
        n_voxel: sequence of 3 ints [Nx_vol, Ny_vol, Nz_vol]
        d_voxel: sequence of 3 floats [dx, dy, dz] in normalized world units
        grid_spacing: sequence of 3 positive numbers [sx, sy, sz] in voxel units
            (spacing between adjacent B-spline control points along each axis)
        n_channels: number of channels stored at each control point (default 3)
        return_jacobian: if True and n_channels == 3, forward returns (disp, K)
            where K = I + grad_x(disp) has shape [P, 3, 3] with K[p, i, j] = d D_i / d x_j.
        off_origin: sequence of 3 floats giving the volume center in world coordinates.
    """

    def __init__(
        self,
        n_voxel,
        d_voxel,
        grid_spacing,
        n_channels: int = 3,
        return_jacobian: bool = True,
        off_origin=(0.0, 0.0, 0.0),
    ):
        super().__init__()
        self.n_voxel = [int(v) for v in n_voxel]
        self.d_voxel = [float(v) for v in d_voxel]
        self.grid_spacing = [float(v) for v in grid_spacing]
        self.n_channels = int(n_channels)
        self.return_jacobian = bool(return_jacobian)
        self.off_origin = [float(v) for v in off_origin]

        # Control lattice spans the full volume bounding box [origin_min, origin_max]
        # with 1 padding control point before the lower boundary and 2 after the upper boundary
        # so any query point inside the volume has a complete 4x4x4 cubic B-spline support.
        self.grid_dim = tuple(
            int(math.ceil(nv / sp)) + 3
            for nv, sp in zip(self.n_voxel, self.grid_spacing)
        )

    def forward(self, points: torch.Tensor, ctrl_grid: torch.Tensor):
        """Evaluate cubic B-spline displacement (and optional analytical Jacobian).

        Args:
            points: Tensor of shape [P, 3] in normalized world coordinates.
            ctrl_grid: Tensor of shape [Gx, Gy, Gz, C] matching self.grid_dim and self.n_channels.

        Returns:
            If self.return_jacobian is True:
                (disp, K) where disp has shape [P, 3] and K has shape [P, 3, 3]
                with K[..., i, j] = delta_ij + d(disp_i) / d(x_j).
            Else:
                disp of shape [P, C].
        """
        raise NotImplementedError("Implement differentiable 3D cubic B-spline FFD in cbct4d/ffd.py.")
