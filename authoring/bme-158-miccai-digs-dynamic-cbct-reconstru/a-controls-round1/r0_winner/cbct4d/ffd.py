"""Differentiable 3D cubic B-spline free-form deformation."""
import math
import torch
from torch import nn


class _GatherControls(torch.autograd.Function):
    """Gather spline neighbors with a repeatable CUDA gradient for shared controls."""

    @staticmethod
    def forward(ctx, controls, indices):
        ctx.save_for_backward(indices)
        ctx.num_controls = controls.shape[1]
        return controls.index_select(1, indices)

    @staticmethod
    def backward(ctx, grad):
        indices, = ctx.saved_tensors
        order = indices.argsort(stable=True)
        sorted_indices = indices[order]
        boundaries = torch.arange(ctx.num_controls + 1, device=indices.device)
        counts = torch.searchsorted(sorted_indices, boundaries).diff()
        ordered = grad.index_select(1, order).transpose(0, 1).contiguous()
        reduced = torch.segment_reduce(ordered, "sum", lengths=counts, axis=0, unsafe=True)
        return reduced.transpose(0, 1), None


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
        self._origin_min = tuple(
            center - 0.5 * size * pitch
            for center, size, pitch in zip(self.off_origin, self.n_voxel, self.d_voxel)
        )
        self._spacing = tuple(
            step * pitch for step, pitch in zip(self.grid_spacing, self.d_voxel)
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
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape [P, 3]")
        if ctrl_grid.shape != (*self.grid_dim, self.n_channels):
            raise ValueError("ctrl_grid shape does not match the configured lattice")
        disp, jac = self._evaluate(points, ctrl_grid[None])
        if jac is None:
            return disp[0].contiguous()
        return disp[0].contiguous(), jac[0].contiguous()

    def _evaluate(self, points, grids):
        """Evaluate several lattices at the same reference points."""
        # Compute lattice coordinates in at least FP32 so the upper margin
        # survives rounding even when points are supplied in half precision.
        dtype = torch.promote_types(points.dtype, grids.dtype)
        dtype = torch.promote_types(dtype, torch.float32)
        points = points.to(dtype)
        spacing = points.new_tensor(self._spacing)
        upper = points.new_tensor(self.grid_dim) - 2
        upper = torch.minimum(upper - 1e-5, torch.nextafter(upper, torch.zeros_like(upper)))
        p = (points - points.new_tensor(self._origin_min)) / spacing + 1
        active = (p >= 1) & (p <= upper)
        p = torch.clamp(p, min=points.new_tensor(1), max=upper)
        cell = p.floor()
        u = p - cell
        v = 1 - u
        basis = torch.stack(
            (v**3, 4 + 3 * u.square() * (u - 2), 4 + 3 * v.square() * (v - 2), u**3),
            dim=-1,
        ) / 6

        gx, gy, gz = self.grid_dim
        support = cell.long().unsqueeze(-1) - 1 + torch.arange(4, device=points.device)
        ix, iy, iz = support.unbind(dim=1)
        indices = ((ix[:, :, None, None] * gy + iy[:, None, :, None]) * gz
                   + iz[:, None, None, :])
        flat = grids.reshape(len(grids), gx * gy * gz, self.n_channels)
        indices = indices.flatten()
        if flat.is_cuda and flat.requires_grad and not torch.are_deterministic_algorithms_enabled():
            neighbors = _GatherControls.apply(flat, indices)
        else:
            neighbors = flat.index_select(1, indices)
        controls = neighbors.to(dtype).reshape(len(grids), len(points), 64, self.n_channels)
        controls = controls.permute(1, 2, 0, 3).reshape(len(points), 64, len(grids) * self.n_channels)

        bx, by, bz = basis.unbind(dim=1)

        def tensor_product(x, y, z):
            return (x[:, :, None, None] * y[:, None, :, None] * z[:, None, None, :]).flatten(1)

        weights = tensor_product(bx, by, bz)
        if not self.return_jacobian or self.n_channels != 3:
            values = torch.bmm(weights[:, None, :], controls)
            return values.reshape(len(points), len(grids), self.n_channels).transpose(0, 1), None

        derivative = torch.stack(
            (-0.5 * v.square(), 0.5 * u * (3 * u - 4),
             0.5 * v * (4 - 3 * v), 0.5 * u.square()),
            dim=-1,
        ) * (active / spacing).unsqueeze(-1)
        dx, dy, dz = derivative.unbind(dim=1)
        weights = torch.stack(
            (weights, tensor_product(dx, by, bz), tensor_product(bx, dy, bz),
             tensor_product(bx, by, dz)),
            dim=1,
        )
        values = torch.bmm(weights, controls)
        values = values.reshape(len(points), 4, len(grids), 3).permute(2, 0, 3, 1)
        return values[..., 0], values[..., 1:] + torch.eye(
            3, device=points.device, dtype=dtype
        )
