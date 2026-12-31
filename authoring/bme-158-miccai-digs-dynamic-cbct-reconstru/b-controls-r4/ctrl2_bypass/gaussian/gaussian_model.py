import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from cbct4d.ffd import FFD
from cbct4d.utils.gaussian_utils import (
    inverse_sigmoid,
    get_expon_lr_func,
    build_rotation,
    inverse_softplus,
    strip_symmetric,
    build_scaling_rotation,
)

EPS = 1e-5


def _knn_sq_dist(points_np: np.ndarray, k: int = 3) -> np.ndarray:
    if points_np.shape[0] <= 1:
        return np.full((points_np.shape[0],), 0.05**2, dtype=np.float32)
    tree = cKDTree(points_np)
    k_eff = min(k + 1, points_np.shape[0])
    dists, _ = tree.query(points_np, k=k_eff)
    if dists.ndim == 1:
        return (dists**2).astype(np.float32)
    return np.mean(dists[:, 1:] ** 2, axis=1).astype(np.float32)


class TemporalBSpline(nn.Module):
    """Uniform 1D cubic B-spline temporal basis over t in [0, 1]."""

    def __init__(self, nt: int, grid_spacing_in_time_points: float):
        super().__init__()
        self.nc = max(4, int((nt - 1) / grid_spacing_in_time_points) + 4)
        self.dt = float(grid_spacing_in_time_points) / max(float(nt - 1), 1.0)
        helper = (1.0 / 6.0) * torch.tensor(
            [
                [1.0, 4.0, 1.0, 0.0],
                [-3.0, 0.0, 3.0, 0.0],
                [3.0, -6.0, 3.0, 0.0],
                [-1.0, 3.0, -3.0, 1.0],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("helper_matrix", helper)

    def forward(self, t, grid: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(t):
            t_tensor = torch.tensor(t, dtype=grid.dtype, device=grid.device).reshape(-1, 1)
        else:
            t_tensor = t.to(device=grid.device, dtype=grid.dtype).reshape(-1, 1)
        # Map [0, 1] -> [1, nc - 2 - eps] safely so idx-1..idx+2 stays in [0, nc-1]
        m = torch.clamp(t_tensor * (self.nc - 3.0) + 1.0, 1.0, float(self.nc) - 2.0001)
        idx = torch.floor(m).long()
        f = m - idx.to(grid.dtype)
        cols = torch.cat([idx - 1, idx, idx + 1, idx + 2], dim=-1)  # [T, 4]
        M = self.helper_matrix.to(device=grid.device, dtype=grid.dtype)
        h = torch.einsum("ij,tjr->tir", M, grid[cols])
        return h[:, 0] + f * h[:, 1] + (f**2) * h[:, 2] + (f**3) * h[:, 3]


class GaussianModel:
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(
            scaling, scaling_modifier, rotation, jacobian=None, returnEigen=False
        ):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            if jacobian is not None:
                L = jacobian @ L
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            if returnEigen:
                with torch.no_grad():
                    eigV = torch.linalg.eigvalsh(actual_covariance).clamp_min(1e-10).sqrt()
                return symm, eigV
            return symm

        if self.scale_bound is not None:
            scale_min_bound, scale_max_bound = self.scale_bound
            assert scale_min_bound < scale_max_bound, "scale_min must be smaller than scale_max."
            self.scaling_activation = (
                lambda x: torch.sigmoid(x) * (scale_max_bound - scale_min_bound)
                + scale_min_bound
            )
            self.scaling_inverse_activation = lambda x: inverse_sigmoid(
                torch.clamp(
                    (x - scale_min_bound) / (scale_max_bound - scale_min_bound),
                    1e-5,
                    1.0 - 1e-5,
                )
            )
        else:
            self.scaling_activation = torch.exp
            self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation
        self.density_activation = torch.nn.Softplus(beta=20.0)
        self.density_inverse_activation = lambda x: inverse_softplus(x, beta=20.0)
        self.rotation_activation = torch.nn.functional.normalize
        self.t_basis_activation = lambda x: x

    def __init__(self, scale_bound=None):
        self._xyz = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._density = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.deformation_optimizer = None
        self.spatial_lr_scale = 1.0
        self.scale_bound = scale_bound
        self.unified = True
        self.bspline = True
        self.nt = 1
        self.DeformNetwork = None
        self.timeNet = None
        self._v_grid = torch.empty(0)
        self._t_grid = torch.empty(0)
        self._train_timestamps = None
        self.setup_functions()

    def setup_v_grid(self, scanner_cfg, v_grid_spacing, num_rank=3, unified=True, bspline=True):
        self.unified = unified
        self.bspline = bspline
        device = self._xyz.device if self._xyz.numel() > 0 else torch.device("cuda")
        if bspline:
            n_channels = 3 if unified else 10
            return_jacobian = bool(unified)
            self.DeformNetwork = FFD(
                scanner_cfg["nVoxel"],
                scanner_cfg["dVoxel"],
                v_grid_spacing,
                n_channels=n_channels,
                return_jacobian=return_jacobian,
                off_origin=scanner_cfg.get("offOrigin", [0.0, 0.0, 0.0]),
            ).to(device)
            gx, gy, gz = self.DeformNetwork.grid_dim
            self._v_grid = nn.Parameter(
                torch.zeros((gx, gy, gz, n_channels, num_rank), device=device, dtype=torch.float32)
            )
        else:
            self._v_grid = nn.Parameter(
                torch.zeros((self._xyz.shape[0], 10, num_rank), device=device, dtype=torch.float32)
            )

    def setup_t_grid(self, nt, t_grid_spacing, num_rank=3, train_timestamps=None):
        device = self._xyz.device if self._xyz.numel() > 0 else torch.device("cuda")
        self.timeNet = TemporalBSpline(nt, t_grid_spacing).to(device)
        self._t_grid = nn.Parameter(
            torch.zeros((self.timeNet.nc, num_rank), device=device, dtype=torch.float32)
        )
        self.nt = int(nt)
        if train_timestamps is not None:
            self._train_timestamps = torch.as_tensor(
                train_timestamps, dtype=torch.float32, device=device
            ).reshape(-1)
        else:
            self._train_timestamps = torch.linspace(0.0, 1.0, self.nt, device=device)

    def temporal_weights(self, t, zero_mean: bool = True) -> torch.Tensor:
        w = self.t_basis_activation(self.timeNet(t, self._t_grid))
        if zero_mean and self._train_timestamps is not None:
            w_tr = self.t_basis_activation(self.timeNet(self._train_timestamps, self._t_grid))
            w = w - w_tr.mean(dim=0, keepdim=True)
        return w

    def deformation(self, xyz: torch.Tensor, t_or_idx):
        """Evaluate deformed Gaussian centers (and analytical Jacobians when unified=True).

        Args:
            xyz: [P, 3] reference coordinates in normalized world space.
            t_or_idx: physical timestamp float in [0, 1], OR integer view index.
        """
        if isinstance(t_or_idx, (int, np.integer)):
            if self._train_timestamps is not None and 0 <= int(t_or_idx) < len(self._train_timestamps):
                t = float(self._train_timestamps[int(t_or_idx)].item())
            else:
                t = float(t_or_idx) / max(float(self.nt - 1), 1.0)
        else:
            t = float(t_or_idx)

        w = self.temporal_weights(t, zero_mean=True)[0]  # [R]
        if self.bspline:
            grid = torch.einsum("xyzcr,r->xyzc", self._v_grid, w).contiguous()
            if self.unified:
                displacement, jacobian = self.DeformNetwork(xyz.contiguous(), grid)
                return xyz + displacement, jacobian
            return self.DeformNetwork(xyz.contiguous(), grid)
        return torch.einsum("pcr,r->pc", self._v_grid, w).contiguous()

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation, dim=-1)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_v_grid(self):
        return self._v_grid

    @property
    def get_density(self):
        return self.density_activation(self._density)

    def get_covariance(self, scaling_modifier=1.0, jacobian=None, returnEigen=False):
        return self.covariance_activation(
            self.get_scaling, scaling_modifier, self.get_rotation, jacobian, returnEigen
        )

    def create_from_pcd(self, xyz, density, spatial_lr_scale: float = 1.0, device="cuda"):
        self.spatial_lr_scale = spatial_lr_scale
        xyz_np = np.asarray(xyz, dtype=np.float32)
        dens_np = np.asarray(density, dtype=np.float32).reshape(-1, 1)

        fused_point_cloud = torch.tensor(xyz_np, dtype=torch.float32, device=device)
        fused_density = self.density_inverse_activation(
            torch.tensor(dens_np, dtype=torch.float32, device=device).clamp_min(1e-5)
        )
        dist_sq = _knn_sq_dist(xyz_np, k=3)
        dist = torch.sqrt(torch.clamp_min(torch.tensor(dist_sq, device=device), 0.005**2))
        if self.scale_bound is not None:
            dist = torch.clamp(dist, self.scale_bound[0] + EPS, self.scale_bound[1] - EPS)

        scales = self.scaling_inverse_activation(dist)[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device=device, dtype=torch.float32)
        rots[:, 0] = 1.0

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._density = nn.Parameter(fused_density.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0],), device=device)

    def training_setup(self, training_args):
        device = self._xyz.device
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device=device)
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device=device)

        l = [
            {"params": [self._xyz], "lr": training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {"params": [self._density], "lr": training_args.density_lr_init * self.spatial_lr_scale, "name": "density"},
            {"params": [self._scaling], "lr": training_args.scaling_lr_init * self.spatial_lr_scale, "name": "scaling"},
            {"params": [self._rotation], "lr": training_args.rotation_lr_init * self.spatial_lr_scale, "name": "rotation"},
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.deformation_optimizer = torch.optim.Adam(
            [
                {"params": [self._v_grid], "lr": training_args.v_grid_lr_init * self.spatial_lr_scale, "name": "v_grid"},
                {"params": [self._t_grid], "lr": training_args.t_grid_lr_init * self.spatial_lr_scale, "name": "t_grid"},
            ],
            lr=0.0,
            eps=1e-15,
        )
        self.xyz_scheduler_args = get_expon_lr_func(
            training_args.position_lr_init * self.spatial_lr_scale,
            training_args.position_lr_final * self.spatial_lr_scale,
            max_steps=training_args.position_lr_max_steps,
        )
        self.density_scheduler_args = get_expon_lr_func(
            training_args.density_lr_init * self.spatial_lr_scale,
            training_args.density_lr_final * self.spatial_lr_scale,
            max_steps=training_args.density_lr_max_steps,
        )
        self.scaling_scheduler_args = get_expon_lr_func(
            training_args.scaling_lr_init * self.spatial_lr_scale,
            training_args.scaling_lr_final * self.spatial_lr_scale,
            max_steps=training_args.scaling_lr_max_steps,
        )
        self.rotation_scheduler_args = get_expon_lr_func(
            training_args.rotation_lr_init * self.spatial_lr_scale,
            training_args.rotation_lr_final * self.spatial_lr_scale,
            max_steps=training_args.rotation_lr_max_steps,
        )
        self.v_grid_scheduler_args = get_expon_lr_func(
            training_args.v_grid_lr_init * self.spatial_lr_scale,
            training_args.v_grid_lr_final * self.spatial_lr_scale,
            max_steps=training_args.v_grid_lr_max_steps,
        )
        self.t_grid_scheduler_args = get_expon_lr_func(
            training_args.t_grid_lr_init * self.spatial_lr_scale,
            training_args.t_grid_lr_final * self.spatial_lr_scale,
            max_steps=training_args.t_grid_lr_max_steps,
        )

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                param_group["lr"] = self.xyz_scheduler_args(iteration)
            elif param_group["name"] == "density":
                param_group["lr"] = self.density_scheduler_args(iteration)
            elif param_group["name"] == "scaling":
                param_group["lr"] = self.scaling_scheduler_args(iteration)
            elif param_group["name"] == "rotation":
                param_group["lr"] = self.rotation_scheduler_args(iteration)
        for param_group in self.deformation_optimizer.param_groups:
            if param_group["name"] == "v_grid":
                param_group["lr"] = self.v_grid_scheduler_args(iteration)
            elif param_group["name"] == "t_grid":
                param_group["lr"] = self.t_grid_scheduler_args(iteration)

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        if viewspace_point_tensor.grad is None:
            return
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1
