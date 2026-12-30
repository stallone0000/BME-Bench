"""Clean independent FFD implementation for Role B wrong controls (Controls 2, 3, 4)."""
import math
import torch
from torch import nn


class Spline(nn.Module):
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

        self.grid_dim = tuple(
            int(math.ceil(nv / sp)) + 3
            for nv, sp in zip(self.n_voxel, self.grid_spacing)
        )
        origin_min = [
            o - 0.5 * nv * dv
            for o, nv, dv in zip(self.off_origin, self.n_voxel, self.d_voxel)
        ]
        h = [sp * dv for sp, dv in zip(self.grid_spacing, self.d_voxel)]
        self.register_buffer("origin_min", torch.tensor(origin_min, dtype=torch.float32))
        self.register_buffer("spacing_h", torch.tensor(h, dtype=torch.float32))
        self.register_buffer(
            "upper_bound",
            torch.tensor([float(g) - 2.0 - 1e-5 for g in self.grid_dim], dtype=torch.float32),
        )

    @staticmethod
    def _bspline_weights(u: torch.Tensor):
        u2 = u * u
        u3 = u2 * u
        om = 1.0 - u
        b0 = (om * om * om) / 6.0
        b1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0
        b2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0
        b3 = u3 / 6.0
        return torch.stack([b0, b1, b2, b3], dim=-1)  # [P, 3, 4]

    @staticmethod
    def _bspline_dweights(u: torch.Tensor):
        u2 = u * u
        om = 1.0 - u
        db0 = -0.5 * om * om
        db1 = 1.5 * u2 - 2.0 * u
        db2 = -1.5 * u2 + u + 0.5
        db3 = 0.5 * u2
        return torch.stack([db0, db1, db2, db3], dim=-1)  # [P, 3, 4]

    def forward(self, points: torch.Tensor, ctrl_grid: torch.Tensor):
        device = points.device
        dtype = points.dtype
        origin_min = self.origin_min.to(device=device, dtype=dtype)
        h = self.spacing_h.to(device=device, dtype=dtype)
        ub = self.upper_bound.to(device=device, dtype=dtype)
        lb = torch.ones_like(ub)

        raw_p = (points - origin_min) / h + 1.0
        in_bounds = (raw_p >= lb) & (raw_p <= ub)
        p = torch.clamp(raw_p, lb, ub)
        base = torch.floor(p).long()
        u = p - base.to(dtype)

        w = self._bspline_weights(u)  # [P, 3, 4]
        offsets = torch.tensor([-1, 0, 1, 2], device=device, dtype=torch.long)
        idx = base.unsqueeze(-1) + offsets  # [P, 3, 4]
        ix, iy, iz = idx[:, 0, :], idx[:, 1, :], idx[:, 2, :]

        # Gather 4x4x4 neighborhood: [P, 4, 4, 4, C]
        gx, gy, gz, C = ctrl_grid.shape
        flat_ctrl = ctrl_grid.reshape(gx * gy * gz, C)
        lin = (
            ix[:, :, None, None] * (gy * gz)
            + iy[:, None, :, None] * gz
            + iz[:, None, None, :]
        ).reshape(-1)
        vals = flat_ctrl[lin].view(points.shape[0], 4, 4, 4, C)

        wx, wy, wz = w[:, 0, :], w[:, 1, :], w[:, 2, :]
        # Separable contraction along z, y, x
        vz = torch.einsum("pxyzc,pz->pxyc", vals, wz)
        vyz = torch.einsum("pxyc,py->pxc", vz, wy)
        disp = torch.einsum("pxc,px->pc", vyz, wx)

        if not (self.return_jacobian and self.n_channels == 3):
            return disp

        dw = self._bspline_dweights(u) / h.view(1, 3, 1)  # [P, 3, 4]
        dw = dw * in_bounds.to(dtype).unsqueeze(-1)
        dwx, dwy, dwz = dw[:, 0, :], dw[:, 1, :], dw[:, 2, :]

        du_dx = torch.einsum("pxc,px->pc", vyz, dwx)
        v_dy_z = torch.einsum("pxyc,py->pxc", vz, dwy)
        du_dy = torch.einsum("pxc,px->pc", v_dy_z, wx)
        v_dz = torch.einsum("pxyzc,pz->pxyc", vals, dwz)
        v_y_dz = torch.einsum("pxyc,py->pxc", v_dz, wy)
        du_dz = torch.einsum("pxc,px->pc", v_y_dz, wx)

        J = torch.stack([du_dx, du_dy, du_dz], dim=-1)  # [P, 3, 3]
        K = J + torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
        return disp, K
