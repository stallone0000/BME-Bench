"""Clean exact differentiable 3D Cubic B-Spline FFD for Role B wrong controls."""
import math
import torch
from torch import nn


class FFD(nn.Module):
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
            self.off_origin[a] - 0.5 * self.n_voxel[a] * self.d_voxel[a]
            for a in range(3)
        ]
        h = [self.grid_spacing[a] * self.d_voxel[a] for a in range(3)]
        self.register_buffer("origin_min", torch.tensor(origin_min, dtype=torch.float32))
        self.register_buffer("h", torch.tensor(h, dtype=torch.float32))
        self.register_buffer(
            "p_max",
            torch.tensor([float(g) - 2.0 - 1e-5 for g in self.grid_dim], dtype=torch.float32),
        )
        self.register_buffer("offsets", torch.arange(4, dtype=torch.long))

    @staticmethod
    def _basis(u: torch.Tensor):
        u2 = u * u
        u3 = u2 * u
        om = 1.0 - u
        B = torch.stack(
            [
                (om * om * om) / 6.0,
                (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
                (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
                u3 / 6.0,
            ],
            dim=-1,
        )
        dB = torch.stack(
            [
                -0.5 * om * om,
                1.5 * u2 - 2.0 * u,
                -1.5 * u2 + u + 0.5,
                0.5 * u2,
            ],
            dim=-1,
        )
        return B, dB

    def forward(self, points: torch.Tensor, ctrl_grid: torch.Tensor):
        device = points.device
        dtype = points.dtype
        origin_min = self.origin_min.to(device=device, dtype=dtype)
        h = self.h.to(device=device, dtype=dtype)
        p_max = self.p_max.to(device=device, dtype=dtype)
        offs = self.offsets.to(device=device)

        p_raw = (points - origin_min) / h + 1.0
        clamped_mask = (p_raw < 1.0) | (p_raw > p_max)
        # Preserve autograd wrt points while zeroing derivative outside clamp bounds
        p = torch.clamp(p_raw, min=torch.ones_like(p_max), max=p_max)
        p_floor = torch.floor(p)
        u = p - p_floor
        base = p_floor.long() - 1  # [P, 3]

        B, dB = self._basis(u)  # [P, 3, 4]
        dB_dx = dB / h[None, :, None]
        dB_dx = torch.where(clamped_mask.unsqueeze(-1), torch.zeros_like(dB_dx), dB_dx)

        ix = base[:, 0:1] + offs[None, :]  # [P, 4]
        iy = base[:, 1:2] + offs[None, :]
        iz = base[:, 2:3] + offs[None, :]

        # Gather 4x4x4 neighborhood: [P, 4, 4, 4, C]
        c_loc = ctrl_grid[
            ix[:, :, None, None],
            iy[:, None, :, None],
            iz[:, None, None, :],
            :,
        ]

        bx, by, bz = B[:, 0, :], B[:, 1, :], B[:, 2, :]
        w3 = bx[:, :, None, None] * by[:, None, :, None] * bz[:, None, None, :]
        disp = torch.einsum("pijk,pijkc->pc", w3, c_loc)

        if not (self.return_jacobian and self.n_channels == 3):
            return disp

        dbx, dby, dbz = dB_dx[:, 0, :], dB_dx[:, 1, :], dB_dx[:, 2, :]
        wx = dbx[:, :, None, None] * by[:, None, :, None] * bz[:, None, None, :]
        wy = bx[:, :, None, None] * dby[:, None, :, None] * bz[:, None, None, :]
        wz = bx[:, :, None, None] * by[:, None, :, None] * dbz[:, None, None, :]

        du_dx = torch.einsum("pijk,pijkc->pc", wx, c_loc)
        du_dy = torch.einsum("pijk,pijkc->pc", wy, c_loc)
        du_dz = torch.einsum("pijk,pijkc->pc", wz, c_loc)

        J = torch.stack([du_dx, du_dy, du_dz], dim=-1)  # [P, 3, 3]
        eye = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
        return disp, eye + J
