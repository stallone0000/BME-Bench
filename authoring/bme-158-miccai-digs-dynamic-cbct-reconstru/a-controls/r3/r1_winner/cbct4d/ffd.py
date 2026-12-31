"""Differentiable 3D cubic B-spline free-form deformation."""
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

        self.origin_min = tuple(
            center - nv * dv / 2
            for center, nv, dv in zip(self.off_origin, self.n_voxel, self.d_voxel)
        )
        self.knot_spacing = tuple(sp * dv for sp, dv in zip(self.grid_spacing, self.d_voxel))

        # Control lattice spans the full volume bounding box [origin_min, origin_max]
        # with 1 padding control point before the lower boundary and 2 after the upper boundary
        # so any query point inside the volume has a complete 4x4x4 cubic B-spline support.
        self.grid_dim = tuple(
            int(math.ceil(nv / sp)) + 3
            for nv, sp in zip(self.n_voxel, self.grid_spacing)
        )
        self.register_buffer("_origin", torch.tensor(self.origin_min, dtype=torch.float64),
                             persistent=False)
        self.register_buffer("_spacing", torch.tensor(self.knot_spacing, dtype=torch.float64),
                             persistent=False)
        self.register_buffer("_upper", torch.tensor(self.grid_dim, dtype=torch.float64) - 2 - 1e-5,
                             persistent=False)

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
        dtype = torch.promote_types(torch.promote_types(points.dtype, ctrl_grid.dtype), torch.float32)
        points = points.to(dtype=dtype)
        ctrl_grid = ctrl_grid.to(dtype=dtype)
        origin = self._origin.to(points)
        spacing = self._spacing.to(points)
        upper = self._upper.to(points)
        coordinate = (points - origin) / spacing + 1
        coordinate_bounded = torch.where(coordinate <= upper, coordinate.clamp_min(1), upper)
        cell = coordinate_bounded.floor()
        u = coordinate_bounded - cell
        v = 1 - u
        square = u.square()
        weights = torch.stack(
            (v.pow(3), 4 + square * (3 * u - 6), 1 + 3 * u * (1 + u - square), square * u),
            dim=-1,
        ) / 6
        x, y, z = (cell.to(torch.long) - 1).unbind(dim=1)
        support = torch.arange(4, device=points.device)
        gy, gz = self.grid_dim[1:]
        ix = (x[:, None] + support) * (gy * gz)
        iy = (y[:, None] + support) * gz
        iz = z[:, None] + support
        index = (ix[:, :, None, None] + iy[:, None, :, None] + iz[:, None, None, :])
        controls = ctrl_grid.reshape(-1, self.n_channels)[index.flatten(1)]
        bx, by, bz = weights.unbind(dim=1)
        wx = bx[:, :, None, None]
        wy = by[:, None, :, None]
        wz = bz[:, None, None, :]
        basis = (wx * wy * wz).flatten(1)
        if not self.return_jacobian or self.n_channels != 3:
            return (basis[:, None, :] @ controls).squeeze(1)

        inside = (coordinate >= 1) & (coordinate <= upper)
        derivatives = torch.stack(
            (-0.5 * v.square(), 1.5 * square - 2 * u,
             0.5 + u - 1.5 * square, 0.5 * square),
            dim=-1,
        ) * (inside / spacing).unsqueeze(-1)
        dx, dy, dz = derivatives.unbind(dim=1)
        operators = torch.stack((
            basis,
            (dx[:, :, None, None] * wy * wz).flatten(1),
            (wx * dy[:, None, :, None] * wz).flatten(1),
            (wx * wy * dz[:, None, None, :]).flatten(1),
        ), dim=-1)
        values = controls.transpose(1, 2) @ operators
        identity = torch.eye(3, device=points.device, dtype=points.dtype)
        return values[:, :, 0], values[:, :, 1:] + identity
