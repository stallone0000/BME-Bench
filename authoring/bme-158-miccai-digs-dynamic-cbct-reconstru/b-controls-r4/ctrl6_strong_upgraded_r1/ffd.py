"""Differentiable 3D Cubic B-Spline Free-Form Deformation (FFD) Module."""

import math
import torch
from torch import nn


# A process-local scratch stream retains no subject data. Reuse also bounds
# the number of vendor BLAS workspaces in a long-lived reconstruction worker.
_fit_stream = None


def fit_stream():
    global _fit_stream
    if _fit_stream is None:
        _fit_stream = torch.cuda.Stream()
    return _fit_stream


class FFD(nn.Module):
    """Differentiable 3D uniform cubic B-spline Free-Form Deformation operator."""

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
            int(math.ceil(nv / sp)) + 3 for nv, sp in zip(self.n_voxel, self.grid_spacing)
        )

        origin_min = [
            off - 0.5 * nv * dv for off, nv, dv in zip(self.off_origin, self.n_voxel, self.d_voxel)
        ]
        inv_h = [1.0 / (sp * dv) for sp, dv in zip(self.grid_spacing, self.d_voxel)]
        p_max = [float(g) - 2.0 - 1e-5 for g in self.grid_dim]

        self.register_buffer("origin_min", torch.tensor(origin_min, dtype=torch.float32))
        self.register_buffer("inv_h", torch.tensor(inv_h, dtype=torch.float32))
        self.register_buffer("p_min", torch.ones(3, dtype=torch.float32))
        self.register_buffer("p_max", torch.tensor(p_max, dtype=torch.float32))

        offs = torch.stack(
            torch.meshgrid(
                torch.arange(4, dtype=torch.long),
                torch.arange(4, dtype=torch.long),
                torch.arange(4, dtype=torch.long),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(64, 3)
        self.register_buffer("offs", offs)

    @staticmethod
    def _basis_and_deriv(u: torch.Tensor):
        u2 = u * u
        u3 = u2 * u
        omu = 1.0 - u
        B = torch.stack(
            [
                (omu * omu * omu) / 6.0,
                (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
                (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
                u3 / 6.0,
            ],
            dim=-1,
        )
        dB = torch.stack(
            [
                -0.5 * omu * omu,
                1.5 * u2 - 2.0 * u,
                -1.5 * u2 + u + 0.5,
                0.5 * u2,
            ],
            dim=-1,
        )
        return B, dB

    def precompute_weights(self, points: torch.Tensor):
        """Precompute 64-neighbor lattice indices and B-spline value/derivative weights."""
        Gx, Gy, Gz = self.grid_dim
        origin_min = self.origin_min.to(device=points.device, dtype=points.dtype)
        inv_h = self.inv_h.to(device=points.device, dtype=points.dtype)
        p_min = self.p_min.to(device=points.device, dtype=points.dtype)
        p_max = self.p_max.to(device=points.device, dtype=points.dtype)
        offs = self.offs.to(device=points.device)

        p_raw = (points - origin_min) * inv_h + 1.0
        in_bounds = ((p_raw >= p_min) & (p_raw <= p_max)).to(points.dtype)
        p = torch.clamp(p_raw, min=p_min, max=p_max)

        idx0 = torch.floor(p).long()
        u = p - idx0.to(points.dtype)
        B, dB = self._basis_and_deriv(u)

        base = idx0 - 1
        ix = base[:, 0:1] + offs[None, :, 0]
        iy = base[:, 1:2] + offs[None, :, 1]
        iz = base[:, 2:3] + offs[None, :, 2]
        flat_idx = (ix * Gy + iy) * Gz + iz  # [P, 64]

        bx = B[:, 0, :][:, offs[:, 0]]
        by = B[:, 1, :][:, offs[:, 1]]
        bz = B[:, 2, :][:, offs[:, 2]]
        w = bx * by * bz  # [P, 64]

        dbx = dB[:, 0, :][:, offs[:, 0]] * (inv_h[0] * in_bounds[:, 0:1])
        dby = dB[:, 1, :][:, offs[:, 1]] * (inv_h[1] * in_bounds[:, 1:2])
        dbz = dB[:, 2, :][:, offs[:, 2]] * (inv_h[2] * in_bounds[:, 2:3])
        w_d = torch.stack([dbx * by * bz, bx * dby * bz, bx * by * dbz], dim=1)  # [P, 3, 64]
        return flat_idx, w, w_d

    def forward_basis(
        self,
        points: torch.Tensor,
        ctrl_grid_ranks: torch.Tensor,
        return_jacobian=None,
        cached=None,
    ):
        """Evaluate all R spatial basis fields (and spatial Jacobians) in one gather."""
        ret_jac = self.return_jacobian if return_jacobian is None else bool(return_jacobian)
        Gx, Gy, Gz, C, R = ctrl_grid_ranks.shape
        if (Gx, Gy, Gz) != self.grid_dim:
            raise ValueError(f"Expected grid spatial shape {self.grid_dim}, got {(Gx, Gy, Gz)}")
        flat_idx, w, w_d = self.precompute_weights(points) if cached is None else cached
        vals = ctrl_grid_ranks.reshape(-1, C * R)[flat_idx]  # [P, 64, C*R]
        U = torch.bmm(w.unsqueeze(1), vals).squeeze(1).reshape(-1, C, R)
        if not ret_jac:
            return U
        if C != 3:
            raise ValueError("Jacobian computation requires n_channels == 3")
        # [P, 3(j), 64] @ [P, 64, 3(i)*R] -> [P, 3(i), 3(j), R]
        JU = torch.bmm(w_d, vals).reshape(-1, 3, 3, R).permute(0, 2, 1, 3).contiguous()
        return U, JU

    def forward(self, points: torch.Tensor, ctrl_grid: torch.Tensor):
        if ctrl_grid.ndim != 4:
            raise ValueError(
                f"Expected ctrl_grid of shape [Gx, Gy, Gz, C], got {tuple(ctrl_grid.shape)}"
            )
        if tuple(ctrl_grid.shape[:3]) != self.grid_dim:
            raise ValueError(f"Expected grid_dim {self.grid_dim}, got {tuple(ctrl_grid.shape[:3])}")
        if ctrl_grid.shape[3] != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {ctrl_grid.shape[3]}")

        res = self.forward_basis(
            points, ctrl_grid.unsqueeze(-1), return_jacobian=self.return_jacobian
        )
        if not self.return_jacobian:
            return res.squeeze(-1)
        U, JU = res
        disp = U.squeeze(-1)
        eye = torch.eye(3, device=points.device, dtype=points.dtype).unsqueeze(0)
        K = eye + JU.squeeze(-1)
        return disp, K
