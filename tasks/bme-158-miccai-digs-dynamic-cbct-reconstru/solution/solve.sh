#!/usr/bin/env bash
set -euo pipefail

cat << 'EOF' > /workspace/cbct4d/ffd.py
"""Differentiable 3D Cubic B-Spline Free-Form Deformation (FFD) Module."""
import math
import torch
from torch import nn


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
            int(math.ceil(nv / sp)) + 3
            for nv, sp in zip(self.n_voxel, self.grid_spacing)
        )

        origin_min = [
            off - 0.5 * nv * dv
            for off, nv, dv in zip(self.off_origin, self.n_voxel, self.d_voxel)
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
            raise ValueError(f"Expected ctrl_grid of shape [Gx, Gy, Gz, C], got {tuple(ctrl_grid.shape)}")
        if tuple(ctrl_grid.shape[:3]) != self.grid_dim:
            raise ValueError(f"Expected grid_dim {self.grid_dim}, got {tuple(ctrl_grid.shape[:3])}")
        if ctrl_grid.shape[3] != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {ctrl_grid.shape[3]}")

        res = self.forward_basis(points, ctrl_grid.unsqueeze(-1), return_jacobian=self.return_jacobian)
        if not self.return_jacobian:
            return res.squeeze(-1)
        U, JU = res
        disp = U.squeeze(-1)
        eye = torch.eye(3, device=points.device, dtype=points.dtype).unsqueeze(0)
        K = eye + JU.squeeze(-1)
        return disp, K
EOF

cat << 'EOF' > /workspace/cbct4d/reconstruct.py
"""Deformation-Informed 4D Gaussian Splatting Dynamic CBCT Reconstruction."""
import argparse
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    GaussianVoxelizationSettings,
    GaussianVoxelizer,
)

from cbct4d.dataset import Scene
from cbct4d.ffd import FFD
from cbct4d.gaussian.gaussian_model import TemporalBSpline
from cbct4d.utils.general_utils import safe_state


def _median_despike_2d(projs: torch.Tensor):
    """3x3 spatial median outlier detector/cleaner for defective pixels & readout stripes."""
    p4 = F.pad(projs[:, None], (1, 1, 1, 1), mode="reflect")
    patches = p4.unfold(2, 3, 1).unfold(3, 3, 1).reshape(
        projs.shape[0], projs.shape[1], projs.shape[2], 9
    )
    med = patches.median(dim=-1).values
    diff = (projs - med).abs()
    mad = diff.reshape(projs.shape[0], -1).median(dim=-1).values[:, None, None] + 1e-6
    valid = (diff <= 4.5 * mad).float()
    cleaned = torch.where(valid > 0.5, projs, med)
    return cleaned, valid


def _backproject_init(projs_clean: torch.Tensor, cams, scanner_cfg, n_vox: int = 32):
    """Hit-count-normalized ramp-filtered cone-beam backprojection for blind seeding."""
    dev = projs_clean.device
    W = projs_clean.shape[2]
    freqs = torch.fft.rfftfreq(W, device=dev)
    ramp = freqs * torch.cos(0.5 * math.pi * freqs / freqs.max().clamp_min(1e-6))
    projs_f = torch.fft.irfft(torch.fft.rfft(projs_clean, dim=-1) * ramp[None, None, :], n=W, dim=-1)

    off = torch.tensor(scanner_cfg["offOrigin"], dtype=torch.float32, device=dev)
    sv = torch.tensor(scanner_cfg["sVoxel"], dtype=torch.float32, device=dev)
    axes = [
        off[a] - 0.5 * sv[a] + (torch.arange(n_vox, device=dev, dtype=torch.float32) + 0.5) * (sv[a] / n_vox)
        for a in range(3)
    ]
    gx, gy, gz = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    pts_h = torch.cat([pts, torch.ones(pts.shape[0], 1, device=dev)], dim=-1)

    vol = torch.zeros(pts.shape[0], device=dev)
    hit = torch.zeros(pts.shape[0], device=dev)
    for k, cam in enumerate(cams):
        clip = pts_h @ cam.full_proj_transform
        ndc = clip[:, :2] / (clip[:, 3:4] + 1e-7)
        in_view = ((ndc[:, 0].abs() <= 1.0) & (ndc[:, 1].abs() <= 1.0)).float()
        val = F.grid_sample(
            projs_f[k : k + 1, None],
            ndc.view(1, 1, -1, 2),
            align_corners=False,
            padding_mode="zeros",
        ).reshape(-1)
        vol += val
        hit += in_view

    fbp = (vol / hit.clamp_min(1.0)).reshape(n_vox, n_vox, n_vox).clamp_min(0.0)
    return fbp, torch.stack([gx, gy, gz], dim=-1)


def _compute_ssim_2d(pred: torch.Tensor, gt: torch.Tensor, data_range: float):
    mu1 = F.avg_pool2d(pred, 5, 1, 2)
    mu2 = F.avg_pool2d(gt, 5, 1, 2)
    s1 = F.avg_pool2d(pred * pred, 5, 1, 2) - mu1 * mu1
    s2 = F.avg_pool2d(gt * gt, 5, 1, 2) - mu2 * mu2
    s12 = F.avg_pool2d(pred * gt, 5, 1, 2) - mu1 * mu2
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    return (((2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))).mean()


def _make_rasterizers(cams):
    rasts = []
    for cam in cams:
        if cam.mode == 0:
            tanx, tany = 1.0, 1.0
        else:
            tanx = math.tan(cam.FoVx * 0.5)
            tany = math.tan(cam.FoVy * 0.5)
        rset = GaussianRasterizationSettings(
            image_height=int(cam.image_height),
            image_width=int(cam.image_width),
            tanfovx=tanx,
            tanfovy=tany,
            scale_modifier=1.0,
            viewmatrix=cam.world_view_transform,
            projmatrix=cam.full_proj_transform,
            prefiltered=False,
            mode=int(cam.mode),
            debug=False,
        )
        rasts.append(GaussianRasterizer(rset))
    return rasts


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    safe_state(seed)
    os.makedirs(output_dir, exist_ok=True)
    dev = torch.device("cuda")

    from cbct4d.panel import calibrated_scene
    scene = calibrated_scene(input_npz, output_dir)
    cams = scene.getTrainCameras()
    scanner_cfg = scene.scanner_cfg
    nt = len(cams)
    t_train = torch.tensor(scene.timestamps, dtype=torch.float32, device=dev)
    projs_train = torch.stack([cam.original_image[0] for cam in cams], dim=0).contiguous()  # [Nt, H, W]

    # 1. Outlier despiking & coarse-scale blurred projections
    projs_clean, valid_mask = _median_despike_2d(projs_train)
    projs_blur = F.avg_pool2d(projs_clean[:, None], 5, 1, 2)[:, 0]
    proj_scale = float(projs_clean.quantile(0.99).item()) + 1e-6

    # 2. Blind FBP edge + interior Gaussian seeding
    fbp, gpts = _backproject_init(projs_clean, cams, scanner_cfg, n_vox=32)
    off = torch.tensor(scanner_cfg["offOrigin"], dtype=torch.float32, device=dev)
    sv = torch.tensor(scanner_cfg["sVoxel"], dtype=torch.float32, device=dev)
    r_xy = ((gpts[..., 0] - off[0]) ** 2 + (gpts[..., 1] - off[1]) ** 2)
    rad_lim = (0.43 * max(float(sv[0]), float(sv[1]))) ** 2
    mask = (fbp > fbp.quantile(0.65)) & (r_xy < rad_lim)
    if int(mask.sum().item()) < 256:
        mask = r_xy < rad_lim

    gx_f = F.pad((fbp[1:] - fbp[:-1]).abs(), (0, 0, 0, 0, 0, 1))
    gy_f = F.pad((fbp[:, 1:] - fbp[:, :-1]).abs(), (0, 0, 0, 1))
    gz_f = F.pad((fbp[:, :, 1:] - fbp[:, :, :-1]).abs(), (0, 1))
    cand_pts = gpts[mask]
    score = (fbp + 2.5 * (gx_f + gy_f + gz_f))[mask]
    probs = (score + 1e-6) / (score.sum() + 1e-6)

    n_pts = min(2400, max(512, int(cand_pts.shape[0])))
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 17)
    sel = torch.multinomial(probs, n_pts, replacement=(cand_pts.shape[0] < n_pts), generator=gen)
    jitter = (torch.rand((n_pts, 3), generator=gen, device=dev) - 0.5) * (1.1 * sv / 32.0)
    xyz_init = cand_pts[sel] + jitter

    # 3. Gaussian parameters (same activations as GaussianModel)
    vol_extent = float(max(scanner_cfg["sVoxel"]))
    scale_min = 0.011 * vol_extent
    scale_max = 0.110 * vol_extent

    def act_scale(s):
        return torch.sigmoid(s) * (scale_max - scale_min) + scale_min

    def inv_scale(v):
        y = ((v - scale_min) / (scale_max - scale_min)).clamp(1e-4, 1.0 - 1e-4)
        return torch.log(y / (1.0 - y))

    def act_dens(d):
        return F.softplus(d, beta=25.0)

    def inv_dens(v):
        return torch.log(torch.expm1(25.0 * v).clamp_min(1e-6)) / 25.0

    xyz = torch.nn.Parameter(xyz_init.clone())
    # Estimate integrated attenuation from the area-weighted calibrated views.
    pixel_area = math.prod(scanner_cfg["dDetector"]) * (scanner_cfg["DSO"]/scanner_cfg["DSD"])**2
    integral = projs_clean.sum((1,2)).median() * pixel_area
    initial_peak = integral / (n_pts * (2*math.pi)**1.5 * (.030*vol_extent)**3)
    density_raw = torch.nn.Parameter(inv_dens(initial_peak.clamp_min(.0005).expand(n_pts,1)))
    scale_raw = torch.nn.Parameter(inv_scale(torch.full((n_pts, 3), 0.030 * vol_extent, device=dev)))
    rot_raw = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).repeat(n_pts, 1))

    # 4. Low-rank 3D Cubic B-Spline FFD + 1D Cubic B-Spline Temporal Basis
    n_rank = 4
    grid_spacing = [float(nv) / 7.0 for nv in scanner_cfg["nVoxel"]]  # -> grid_dim = (10, 10, 10)
    ffd = FFD(
        scanner_cfg["nVoxel"],
        scanner_cfg["dVoxel"],
        grid_spacing,
        n_channels=3,
        return_jacobian=True,
        off_origin=scanner_cfg["offOrigin"],
    ).to(dev)
    gx, gy, gz = ffd.grid_dim
    v_grid = torch.nn.Parameter(torch.zeros((gx, gy, gz, 3, n_rank), device=dev, dtype=torch.float32))

    # Choose ~22 temporal control points (scales cleanly down for tiny smoke scans)
    target_nc = min(22, max(8, nt // 2 + 4))
    t_spacing = max(1.0, float(nt - 1) / (float(target_nc - 4) + 1e-4))
    t_net = TemporalBSpline(nt, t_spacing).to(dev)
    nc_t = t_net.nc
    tk = torch.linspace(0.0, 1.0, nc_t, device=dev)
    t_init = torch.stack(
        [
            0.35 * torch.sin(2.0 * math.pi * 1.6 * tk),
            0.12 * torch.cos(2.0 * math.pi * 1.6 * tk),
            0.12 * torch.sin(2.0 * math.pi * 2.6 * tk),
            0.10 * (tk - 0.5),
        ],
        dim=-1,
    )
    t_grid = torch.nn.Parameter(t_init.clone())

    # Precompute 1D cubic B-spline basis matrices ONCE for fast O(1) matmul inside loop
    eye_nc = torch.eye(nc_t, device=dev, dtype=torch.float32)
    B_train = t_net(t_train, eye_nc).detach()  # [nt, nc_t]
    t_dense = torch.linspace(0.0, 1.0, 40, device=dev)
    B_dense = t_net(t_dense, eye_nc).detach()  # [40, nc_t]

    # With conserved mass the axial projection centroid tracks mean SI motion.
    # Correct detector offsets first, then seed a smooth breathing component.
    if nt >= 32:
        with torch.no_grad():
            height = projs_clean.shape[1]
            rows = torch.arange(height, device=dev) + 0.5 - height/2
            v_world = rows * scanner_cfg["dDetector"][1]
            flex = torch.as_tensor(scanner_cfg["offDetector"][1], device=dev)
            profile = projs_clean.sum(-1)
            center = (profile @ v_world) / profile.sum(-1).clamp_min(1e-5) - flex
            trace = (center - center.mean()) * scanner_cfg["DSO"] / scanner_cfg["DSD"]
            # Regularized projection onto the continuous time basis.
            D2 = torch.diff(eye_nc, n=2, dim=0)
            lhs = B_train.T @ B_train + 0.04 * D2.T @ D2 + 1e-4 * eye_nc
            signal = torch.linalg.solve(lhs.cpu(), (B_train.T @ trace).cpu()).to(dev)
            t_grid[:, 0] = (signal * 10).clamp(-0.75, 0.75)
            axes = [(torch.arange(n, device=dev)-1)*2/(n-3)-1 for n in (gx,gy,gz)]
            x,y,z = torch.meshgrid(*axes, indexing="ij")
            weight = torch.exp(-1.5*(x*x + (y-.1)**2 + (z+.1)**2))
            # Reduced excursion adjacent to the posterior spinal column.
            weight *= 1 - .75*torch.exp(-10*(x*x + (y+.4)**2))
            # Greater longitudinal excursion at the base and anterior expansion.
            v_grid[...,0] = .23 * weight[...,None] * torch.stack(
                [x*.8, .55+y*.8, 1.4*z-.85], dim=-1)

    breath_prior = v_grid[...,0].detach().clone()
    trace_prior = (B_train @ t_grid[:,0]).detach()
    trace_prior -= trace_prior.mean()

    # Precompute static interior probe grid weights ONCE for fast diffeomorphism barrier
    gp = torch.linspace(-0.36 * vol_extent, 0.36 * vol_extent, 7, device=dev)
    px, py, pz = torch.meshgrid(gp + off[0], gp + off[1], gp + off[2], indexing="ij")
    probe_pts = torch.stack([px, py, pz], dim=-1).reshape(-1, 3)
    probe_cached = ffd.precompute_weights(probe_pts)

    rasts = _make_rasterizers(cams)
    tv_vset = GaussianVoxelizationSettings(
        scale_modifier=1.0,
        nVoxel_x=24,
        nVoxel_y=24,
        nVoxel_z=24,
        sVoxel_x=float(scanner_cfg["sVoxel"][0]),
        sVoxel_y=float(scanner_cfg["sVoxel"][1]),
        sVoxel_z=float(scanner_cfg["sVoxel"][2]),
        center_x=float(scanner_cfg["offOrigin"][0]),
        center_y=float(scanner_cfg["offOrigin"][1]),
        center_z=float(scanner_cfg["offOrigin"][2]),
        prefiltered=False,
        debug=False,
    )
    tv_vox = GaussianVoxelizer(tv_vset)

    opt_g = torch.optim.Adam(
        [
            {"params": [xyz], "lr": 0.0042},
            {"params": [density_raw], "lr": 0.0080},
            {"params": [scale_raw], "lr": 0.0170},
            {"params": [rot_raw], "lr": 0.0105},
        ]
    )
    opt_d = torch.optim.Adam(
        [
            {"params": [v_grid], "lr": 0.0040},
            {"params": [t_grid], "lr": 0.0320},
        ]
    )

    n_iters = 540 if nt >= 32 else 200
    n_coarse = int(0.19 * n_iters)
    n_motion_lock = int(0.43 * n_iters)
    eye3 = torch.eye(3, device=dev).unsqueeze(0)
    m2_buf = torch.zeros_like(xyz, requires_grad=True)

    order = torch.randperm(nt, generator=gen, device=dev).tolist()
    ptr = 0
    bs = 3

    # Accumulate 2D viewspace gradient norm for one adaptive densify/prune pass
    grad_accum = torch.zeros((xyz.shape[0],), device=dev)
    grad_cnt = torch.zeros((xyz.shape[0],), device=dev)
    did_densify = False

    for it in range(n_iters):
        batch_ids = []
        for _ in range(bs):
            batch_ids.append(order[ptr])
            ptr = (ptr + 1) % nt
            if ptr == 0:
                order = torch.randperm(nt, generator=gen, device=dev).tolist()

        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)

        sc = act_scale(scale_raw)
        dn = act_dens(density_raw)
        rt = F.normalize(rot_raw, dim=-1)

        if it >= n_coarse:
            w_raw = B_train @ t_grid
            w_all = w_raw - w_raw.mean(dim=0, keepdim=True)
            U_xyz, JU_xyz = ffd.forward_basis(xyz, v_grid, return_jacobian=True)
            _, JU_probe = ffd.forward_basis(probe_pts, v_grid, return_jacobian=True, cached=probe_cached)

        loss_proj = 0.0
        loss_jac = 0.0
        for idx in batch_ids:
            if it < n_coarse:
                xyz_t = xyz
                K = None
            else:
                wt = w_all[idx]
                xyz_t = xyz + U_xyz.matmul(wt)
                K = eye3 + JU_xyz.matmul(wt)
                K_p = eye3 + JU_probe.matmul(wt)
                detK = torch.linalg.det(K_p)
                loss_jac = (
                    loss_jac
                    + F.relu(0.42 - detK).pow(2).mean() * 2.5
                    + F.relu(detK - 2.15).pow(2).mean() * 1.5
                    + (detK.clamp_min(0.1).log().pow(2)).mean() * 0.00035
                )

            if not did_densify and (n_coarse <= it < n_motion_lock):
                m2_step = torch.zeros_like(xyz_t, requires_grad=True)
                m2_step.retain_grad()
            else:
                m2_step = m2_buf

            pred_full, radii = rasts[idx](
                means3D=xyz_t.contiguous(),
                means2D=m2_step,
                opacities=(dn if K is None else dn / torch.sum(K[:,0]*torch.linalg.cross(K[:,1], K[:,2]), dim=-1, keepdim=True)).contiguous(),
                scales=sc.contiguous(),
                rotations=rt.contiguous(),
                deformJacobians=K.contiguous() if K is not None else None,
            )
            pred = pred_full[0]

            if n_coarse <= it < n_motion_lock:
                pred_b = F.avg_pool2d(pred[None, None], 5, 1, 2)[0, 0]
                loss_proj = (
                    loss_proj
                    + F.smooth_l1_loss(pred_b, projs_blur[idx], beta=0.05 * proj_scale)
                    + 0.35 * F.smooth_l1_loss(pred, projs_clean[idx], beta=0.05 * proj_scale)
                )
            else:
                w_m = 0.75 + 0.25 * valid_mask[idx]
                err = (pred - projs_train[idx]) * w_m
                charb = torch.sqrt(err * err + (0.016 * proj_scale) ** 2).mean()
                huber = F.smooth_l1_loss(pred * w_m, projs_train[idx] * w_m, beta=0.052 * proj_scale)
                l_ssim = 1.0 - _compute_ssim_2d(pred[None, None], projs_clean[idx][None, None], proj_scale)
                loss_proj = loss_proj + 0.55 * charb + 1.25 * huber + 0.00065 * l_ssim

        loss = loss_proj / bs

        if it >= n_coarse:
            d2x = v_grid[2:] - 2.0 * v_grid[1:-1] + v_grid[:-2]
            d2y = v_grid[:, 2:] - 2.0 * v_grid[:, 1:-1] + v_grid[:, :-2]
            d2z = v_grid[:, :, 2:] - 2.0 * v_grid[:, :, 1:-1] + v_grid[:, :, :-2]
            bend = d2x.pow(2).mean() + d2y.pow(2).mean() + d2z.pow(2).mean()

            w_d = B_dense @ t_grid
            d2t = w_d[2:] - 2.0 * w_d[1:-1] + w_d[:-2]
            frac = float(it - n_coarse) / max(float(n_iters - n_coarse), 1.0)
            bend_w = 0.022 * (1.0 - 0.80 * frac)
            loss = loss + bend_w * bend + 0.00055 * d2t.pow(2).mean() + loss_jac / bs

            if nt >= 32:
                # Keep common-mode expansion identifiable while fitting the
                # remaining, unconstrained hysteretic and cardiac components.
                lead = (v_grid[...,0] - breath_prior).square().mean()
                temporal = (w_all[:,0]-trace_prior).square().mean()
                loss = loss + .24*lead + .002*temporal

            if it % 10 == 0:
                vol_ref, _ = tv_vox(
                    means3D=xyz.contiguous(),
                    opacities=dn.contiguous(),
                    scales=sc.contiguous(),
                    rotations=rt.contiguous(),
                )
                tv = (
                    (vol_ref[1:] - vol_ref[:-1]).abs().mean()
                    + (vol_ref[:, 1:] - vol_ref[:, :-1]).abs().mean()
                    + (vol_ref[:, :, 1:] - vol_ref[:, :, :-1]).abs().mean()
                )
                loss = loss + 0.0020 * tv

        loss.backward()

        # Collect 3D position gradient norm during motion-lock stage for adaptive splitting
        if not did_densify and (n_coarse <= it < n_motion_lock) and xyz.grad is not None:
            with torch.no_grad():
                grad_accum += xyz.grad.norm(dim=-1)
                grad_cnt += 1.0

        if it < n_coarse:
            opt_g.step()
        elif it < n_motion_lock:
            for pg in opt_g.param_groups:
                pg["lr"] *= 0.16
            opt_d.step()
            opt_g.step()
            for pg in opt_g.param_groups:
                pg["lr"] /= 0.16
        else:
            # Perform one deterministic adaptive densify & prune at start of Stage 3
            if not did_densify and nt >= 32:
                did_densify = True
                with torch.no_grad():
                    cur_dn = act_dens(density_raw).squeeze(-1)
                    cur_sc = act_scale(scale_raw)
                    cur_rt = F.normalize(rot_raw, dim=-1)
                    avg_g = grad_accum / grad_cnt.clamp_min(1.0)
                    # Prune near-zero dead Gaussians & out-of-FOV Gaussians
                    in_fov = (xyz[:, 0] - off[0]).pow(2) + (xyz[:, 1] - off[1]).pow(2) < (0.48 * vol_extent) ** 2
                    keep = (cur_dn > 0.0005) & in_fov
                    if int(keep.sum().item()) < 800:
                        keep = torch.ones_like(keep)
                    # Split high-gradient survivors while preserving integrated mass.
                    k_split = min(420, max(64, int(0.16 * int(keep.sum().item()))))
                    g_masked = torch.where(keep, avg_g, torch.full_like(avg_g, -1.0))
                    top_idx = torch.topk(g_masked, k=k_split).indices
                    split_xyz = xyz[top_idx]
                    split_sc = (cur_sc[top_idx] * 0.88).clamp(scale_min + 1e-4, scale_max - 1e-4)
                    split_dn = (0.5 * cur_dn[top_idx] * (cur_sc[top_idx] / split_sc).prod(-1)).unsqueeze(-1)
                    split_rt = cur_rt[top_idx]
                    delta = torch.randn((k_split, 3), generator=gen, device=dev) * (0.45 * split_sc)

                    keep_unsplit = keep.clone()
                    keep_unsplit[top_idx] = False
                    new_xyz = torch.cat([xyz[keep_unsplit], split_xyz + delta, split_xyz - delta], dim=0)
                    new_dn = torch.cat([cur_dn[keep_unsplit].unsqueeze(-1), split_dn, split_dn], dim=0)
                    new_sc = torch.cat([cur_sc[keep_unsplit], split_sc, split_sc], dim=0)
                    new_rt = torch.cat([cur_rt[keep_unsplit], split_rt, split_rt], dim=0)

                    # Cap safely below 8000 (around ~2800)
                    if new_xyz.shape[0] > 3200:
                        new_xyz = new_xyz[:3200]; new_dn = new_dn[:3200]
                        new_sc = new_sc[:3200]; new_rt = new_rt[:3200]

                    xyz = torch.nn.Parameter(new_xyz.clone())
                    density_raw = torch.nn.Parameter(inv_dens(new_dn))
                    scale_raw = torch.nn.Parameter(inv_scale(new_sc))
                    rot_raw = torch.nn.Parameter(new_rt.clone())
                    m2_buf = torch.zeros_like(xyz, requires_grad=True)
                    opt_g = torch.optim.Adam(
                        [
                            {"params": [xyz], "lr": 0.0038},
                            {"params": [density_raw], "lr": 0.0060},
                            {"params": [scale_raw], "lr": 0.0150},
                            {"params": [rot_raw], "lr": 0.0090},
                        ]
                    )
                continue

            decay = 0.5 * (1.0 + math.cos(math.pi * float(it - n_motion_lock) / max(float(n_iters - n_motion_lock), 1.0)))
            for pg, base_lr in zip(opt_g.param_groups, [0.0038, 0.006, 0.015, 0.009]):
                pg["lr"] = base_lr * (0.10 + 0.90 * decay)
            for pg, base_lr in zip(opt_d.param_groups, [0.0040, 0.024]):
                pg["lr"] = base_lr * (0.10 + 0.90 * decay)
            opt_g.step()
            opt_d.step()

    # 5. Export canonical reference Gaussian model & continuous FFD state
    with torch.no_grad():
        # Reject unobserved centers at the axial and lateral edges of the cone.
        # An unconstrained splat here can have large density with negligible ray loss.
        centers_h = torch.cat([xyz, torch.ones_like(density_raw)], dim=1)
        clip = centers_h @ torch.stack([cam.full_proj_transform for cam in cams])
        ndc = clip[..., :2] / clip[..., 3:4]
        visible = (ndc.abs() <= 1).all(dim=-1).any(dim=0)
        if visible.sum().item() < 100:
            visible = torch.ones_like(visible)
        xyz_out = xyz[visible].cpu().numpy().astype(np.float32)
        dens_out = act_dens(density_raw[visible]).detach().cpu().numpy().astype(np.float32)
        scale_out = act_scale(scale_raw[visible]).detach().cpu().numpy().astype(np.float32)
        rot_out = F.normalize(rot_raw[visible], dim=-1).detach().cpu().numpy().astype(np.float32)

        np.savez(
            os.path.join(output_dir, "model.npz"),
            xyz=xyz_out,
            density=dens_out,
            scaling=scale_out,
            rotation=rot_out,
        )
        np.savez(
            os.path.join(output_dir, "deform.npz"),
            v_grid=v_grid.detach().cpu().numpy().astype(np.float32),
            t_grid=t_grid.detach().cpu().numpy().astype(np.float32),
            train_timestamps=t_train.detach().cpu().numpy().astype(np.float32),
            n_voxel=np.array(scanner_cfg["nVoxel"], dtype=np.int32),
            d_voxel=np.array(scanner_cfg["dVoxel"], dtype=np.float32),
            grid_spacing=np.array(grid_spacing, dtype=np.float32),
            off_origin=np.array(scanner_cfg["offOrigin"], dtype=np.float32),
            nt=np.int32(nt),
            t_spacing=np.float32(t_spacing),
        )


@torch.no_grad()
def evaluate_deformation(
    model_dir: str,
    points_world: np.ndarray,
    timestamps: np.ndarray,
):
    """Evaluate continuous Lagrangian displacement & analytical Jacobian through cbct4d.ffd.FFD."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False)

    ffd = FFD(
        d["n_voxel"].tolist(),
        d["d_voxel"].tolist(),
        d["grid_spacing"].tolist(),
        n_channels=3,
        return_jacobian=True,
        off_origin=d["off_origin"].tolist(),
    ).to(dev)
    t_net = TemporalBSpline(int(d["nt"]), float(d["t_spacing"])).to(dev)

    v_grid = torch.tensor(d["v_grid"], dtype=torch.float32, device=dev)
    t_grid = torch.tensor(d["t_grid"], dtype=torch.float32, device=dev)
    t_train = torch.tensor(d["train_timestamps"], dtype=torch.float32, device=dev)
    t_query = torch.tensor(np.asarray(timestamps, dtype=np.float32).reshape(-1), dtype=torch.float32, device=dev)
    pts = torch.tensor(np.asarray(points_world, dtype=np.float32), dtype=torch.float32, device=dev)

    # Exact canonical zero-temporal-mean centering over training timestamps
    w_mean = t_net(t_train, t_grid).mean(dim=0, keepdim=True)
    w_q = t_net(t_query, t_grid) - w_mean  # [T, R]

    disps = []
    jacs = []
    for k in range(t_query.shape[0]):
        ctrl_t = torch.einsum("xyzcr,r->xyzc", v_grid, w_q[k]).contiguous()
        disp_k, K_k = ffd(pts, ctrl_t)
        disps.append(disp_k)
        jacs.append(K_k)

    disp_np = torch.stack(disps, dim=0).cpu().numpy().astype(np.float32)
    jac_np = torch.stack(jacs, dim=0).cpu().numpy().astype(np.float32)
    return disp_np, jac_np


def main():
    parser = argparse.ArgumentParser(description="Dynamic 4D Cone-Beam CT Reconstruction")
    parser.add_argument("--input", type=str, required=True, help="Path to input CBCT scan .npz")
    parser.add_argument("--output", type=str, required=True, help="Path to output model directory")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    reconstruct_scan(args.input, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
EOF



cat << 'EOF' > /workspace/cbct4d/panel.py
"""Framewise panel correction and calibrated camera construction."""
import os
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt


class PanelStream:
    def __init__(self, mix):
        self.mix = mix.astype(float)
        self.history = None
        phi = np.arange(8)*np.pi/8
        axes = np.stack((np.cos(phi), np.sin(phi)), 1)
        # Leave-one-out optical gauge consensus.
        self.keep = np.array([np.delete(np.arange(8), i) for i in range(8)])
        self.design = axes[self.keep]
        self.inverses = np.linalg.pinv(self.design)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        g = gauge[self.keep]
        candidates = (self.inverses @ g[...,None])
        err = (self.design @ candidates)[...,0] - g
        shift = candidates[np.argmin((err**2).sum(1)),:,0]
        read = np.exp(-projections.astype(float))
        if invalid.any():
            near = distance_transform_edt(invalid, return_distances=False, return_indices=True)
            read = read[tuple(near)]
        if self.history is None:
            self.history = np.zeros((2,*read.shape))
            self.dose = np.zeros_like(read)
        r = retain.astype(float)[:,None,None]
        trail = (self.mix * retain) @ self.history.reshape(2,-1)
        flux = (read-trail.reshape(read.shape))/(1-self.mix@retain)
        self.history = r*self.history+(1-r)*flux
        # Deconvolve charge sharing before undoing nonlinear collection.
        if self.mix.sum() > 0:
            q = flux
            for _ in range(6):
                q = (flux-.16*gaussian_filter(q, 2, radius=4, mode="mirror"))/.84
            load = .65*self.dose + .35*np.mean(self.dose, axis=0)
            eta = 1/(1+(.14+.18*soft)*load)
            flux = np.clip(q / np.maximum(eta-.095*q,.25), 0, 2)
            self.dose = .92*self.dose + .08*flux
        mixed = flux/np.median(monitor)
        trans = mixed
        for _ in range(6):
            trans = mixed - scatter*gaussian_filter(1-trans, 2, radius=4, mode='mirror')
        trans = trans.clip(.004,1.)
        line = -np.log(trans)
        for _ in range(5):
            lo = soft*np.exp(-1.31*line)
            hi = (1-soft)*np.exp(-.79*line)
            line += (lo+hi-trans)/(1.31*lo+.79*hi)
        return line.clip(min=0).astype('f'), shift.astype('f')


def calibrated_scene(input_npz, output_dir):
    from cbct4d.dataset import Scene

    with np.load(input_npz, allow_pickle=False) as f:
        scan = dict(f)
    stream = PanelStream(scan['mix'])
    panels = zip(*(scan[key] for key in
                   ('projections','invalid','gauge','monitor','soft','scatter','retain')))
    lines, offsets = zip(*(stream.step(*args) for args in panels))
    lines, offsets = np.stack(lines), np.stack(offsets)
    np.savez(os.path.join(output_dir,'panel.npz'), mono=lines, shift=offsets)
    scan['offDetector'] = scan['offDetector'] + offsets.T
    scan['projections'] = lines
    with tempfile.NamedTemporaryFile(suffix='.npz') as tmp:
        np.savez(tmp, **scan)
        tmp.flush()
        return Scene(tmp.name, data_device='cuda', shuffle=False)
EOF

# Apply the same transport to both integrated CUDA paths, including Python covariance.
python3 - <<'PYTHON'
from pathlib import Path
p = Path('/workspace/cbct4d/gaussian/render_query.py')
s = p.read_text()
if 'density / torch.linalg.det' not in s:
    lines = []
    for line in s.splitlines():
        lines.append(line)
        if ', jacobians = pc.deformation(' in line:
            lines.append('            density = density / torch.linalg.det(jacobians)[:, None]')
    p.write_text(chr(10).join(lines) + chr(10))
PYTHON
