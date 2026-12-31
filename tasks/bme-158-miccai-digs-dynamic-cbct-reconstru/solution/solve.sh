#!/usr/bin/env bash
set -euo pipefail

cat << 'EOF' > /workspace/cbct4d/ffd.py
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
EOF

cat << 'EOF' > /workspace/cbct4d/reconstruct.py
"""Dynamic CBCT with single-view feature tracking and joint material transport."""

import argparse
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

from cbct4d.ffd import FFD
from cbct4d.gaussian.gaussian_model import TemporalBSpline
from cbct4d.utils.general_utils import safe_state


def _backproject_init(projs_clean: torch.Tensor, cams, scanner_cfg, n_vox: int = 32):
    """Hit-count-normalized ramp-filtered cone-beam backprojection for blind seeding."""
    dev = projs_clean.device
    W = projs_clean.shape[2]
    freqs = torch.fft.rfftfreq(W, device=dev)
    ramp = freqs * torch.cos(0.5 * math.pi * freqs / freqs.max().clamp_min(1e-6))
    projs_f = torch.fft.irfft(
        torch.fft.rfft(projs_clean, dim=-1) * ramp[None, None, :], n=W, dim=-1
    )

    off = torch.tensor(scanner_cfg["offOrigin"], dtype=torch.float32, device=dev)
    sv = torch.tensor(scanner_cfg["sVoxel"], dtype=torch.float32, device=dev)
    axes = [
        off[a]
        - 0.5 * sv[a]
        + (torch.arange(n_vox, device=dev, dtype=torch.float32) + 0.5) * (sv[a] / n_vox)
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


def fit_tracks(path, scene, basis, ffd):
    """Bundle adjustment of moving features in a single rotating projection stream."""
    cfg = scene.scanner_cfg
    dev = basis.device
    nt, nc = basis.shape
    with np.load(path) as data:
        if "tag_uv" not in data or (data["tag_valid"].sum(0) >= 6).sum() < 3:
            return (basis.new_zeros((*ffd.grid_dim, 3, 3)), basis.new_zeros(nc, 3))
        mask = data["tag_valid"]
        keep = mask.sum(0) >= 6
        valid = mask[:, keep]
        angle = data["angles"].astype(float)
        offset = np.asarray(cfg["offDetector"]).T * [1, -1]
        # The orthogonal localizer has its own centered, rigid panel.
        angle[::3] += np.pi / 2
        offset[::3] = 0.0
        uv = (data["tag_uv"][:, keep] * scene.scene_scale + offset[:, None]) / cfg["DSD"]

    # At each exposure a localization constrains two planes through the source.
    radial = np.stack((np.cos(angle), np.sin(angle), np.zeros(nt)), axis=1)
    frame = np.stack([np.cross([0, 0, 1], radial), np.tile([0.0, 0.0, -1.0], (nt, 1))], 1)
    A = frame[:, None] + uv[..., None] * radial[:, None, None]
    b = uv * cfg["DSO"]
    weight = valid.astype(float)
    for _ in range(4):
        gram = np.einsum("tnij,tnik,tn->njk", A, A, weight)
        rhs = np.einsum("tnij,tni,tn->nj", A, b, weight)
        anchor = np.linalg.solve(gram + np.eye(3) * 1e-6, rhs[..., None])[..., 0]
        error = b - np.einsum("tnij,nj->tni", A, anchor)
        weight = valid / np.sqrt(1 + (error**2).sum(-1) / 0.04**2)

    # Axial parallax is independent of gantry azimuth. Robust low-rank
    # completion supplies temporal seeds even when one fan edge is truncated.
    vertical = error[..., 1]
    filled = np.zeros_like(vertical)
    for _ in range(7):
        filled += weight * np.clip(vertical - filled, -0.045, 0.045)
        U, s, V = np.linalg.svd(filled, full_matrices=False)
        filled = (U[:, :3] * s[:3]) @ V[:3]
    B = basis.cpu().numpy().astype(float)
    D = np.diff(np.eye(nc), n=2, axis=0)
    temporal = np.linalg.solve(
        B.T @ B + 0.025 * D.T @ D + 1e-5 * np.eye(nc), B.T @ U[:, :3] * np.sqrt(nt)
    )

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    ids, weights, _ = ffd.precompute_weights(tensor(anchor))
    design = basis.new_zeros(len(anchor), math.prod(ffd.grid_dim)).scatter_(1, ids, weights)
    target, rays, good = tensor(error), tensor(A), tensor(valid)
    field = basis.new_zeros((*ffd.grid_dim, 3, 3), requires_grad=True)
    # Start with motion observable in many tracks. Give weak factors time
    # to separate from gantry parallax before letting them carry full weight.
    temporal *= np.sqrt(np.maximum(s[:3] / max(s[0], 1e-6), 0.05))
    clock = tensor(temporal).requires_grad_()
    active = tensor([1.0, 0.0, 0.0])
    static = torch.zeros_like(tensor(anchor), requires_grad=True)
    lr = tensor(0.004)
    opt = torch.optim.Adam(
        [{"params": [field, static], "lr": lr}, {"params": [clock], "lr": tensor(0.045)}],
        fused=True,
        capturable=True,
    )

    def step():
        opt.zero_grad(set_to_none=True)
        factors = design @ field.view(-1, 9)
        u = ((basis @ (clock * active)) @ factors.view(-1, 3).T).view(nt, -1, 3)
        residual = (rays * (static + u).unsqueeze(2)).sum(-1) - target
        data = (good * (residual.square().sum(-1) + 0.005**2).sqrt()).mean()
        bend = sum(field.diff(n=2, dim=i).square().mean() for i in range(3))
        loss = (
            data
            + 0.0005 * clock.square().mean()
            + 0.46 * bend
            + 0.09 * field.square().mean()
            + 0.00005 * clock.diff(n=2, dim=0).square().mean()
        )
        loss.backward()
        opt.step()

    from cbct4d.ffd import fit_stream

    stream = fit_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    # Re-evaluate spline support as the canonical point estimates change.
    # Captured kernels reference the same design buffer at all three scales.
    for i in range(480):
        if i == 42:
            active.fill_(1.0)
        if i in (295, 399):
            for group in opt.param_groups:
                group["lr"].mul_(0.3)
            with torch.no_grad():
                idx, w, _ = ffd.precompute_weights(tensor(anchor) + static)
                design.zero_().scatter_(1, idx, w)
        graph.replay()
    return field.detach(), clock.detach()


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
    projs_train = torch.stack(
        [cam.original_image[0] for cam in cams], dim=0
    ).contiguous()  # [Nt, H, W]

    # Initialize on a regular grid ranked by measured backprojection.
    fbp, grid = _backproject_init(projs_train, cams, scanner_cfg, n_vox=25)
    select = fbp.flatten().topk(6200).indices
    xyz = torch.nn.Parameter(grid.reshape(-1, 3)[select].clone())
    n_pts = len(xyz)
    sigma = 0.053
    pixel_area = (
        math.prod(scanner_cfg["dDetector"]) * (scanner_cfg["DSO"] / scanner_cfg["DSD"]) ** 2
    )
    integral = projs_train.sum((1, 2)).median() * pixel_area
    score = fbp.flatten()[select]
    weights = score + score.mean() * 0.25
    peak = weights * integral / (weights.sum().clamp_min(1e-9) * (2 * math.pi) ** 1.5 * sigma**3)
    density_raw = torch.nn.Parameter(peak[:, None].clamp_min(0.0001).log())
    scale_raw = torch.nn.Parameter(xyz.new_full(xyz.shape, math.log(sigma)))
    rot_raw = torch.nn.Parameter(xyz.new_tensor([1.0, 0.0, 0.0, 0.0]).repeat(n_pts, 1))

    grid_spacing = [nv / 8 for nv in scanner_cfg["nVoxel"]]
    ffd = FFD(
        scanner_cfg["nVoxel"],
        scanner_cfg["dVoxel"],
        grid_spacing,
        off_origin=scanner_cfg["offOrigin"],
    ).to(dev)
    t_spacing = max(1.0, (nt - 1) / 26.01)
    t_net = TemporalBSpline(nt, t_spacing).to(dev)
    eye = torch.eye(t_net.nc, device=dev)
    basis = t_net(t_train, eye)
    basis = basis - basis.mean(0)
    # Keep the feature-only solution as a noisy observation. Joint image fitting
    # can adjust either factor while penalizing departure from measured motion.
    field, clock = fit_tracks(input_npz, scene, basis, ffd)
    v_grid = torch.nn.Parameter(field.clone())
    t_grid = torch.nn.Parameter(clock.clone())
    rasts = _make_rasterizers(cams)
    params = [xyz, density_raw, scale_raw, rot_raw, v_grid, t_grid]
    rates = [0.0032, 0.068, 0.016, 0.020, 0.00038, 0.003]
    opt = torch.optim.Adam([dict(params=[p], lr=lr) for p, lr in zip(params, rates)], fused=True)
    rng = np.random.default_rng(seed)
    norm = projs_train.amax((1, 2)).median().clamp_min(1e-6)
    steps, batch = 175, 3
    order = np.concatenate([rng.permutation(nt) for _ in range(1 + steps * batch // nt)])
    identity = torch.eye(3, device=dev)
    screen = torch.zeros_like(xyz)

    # Capture only the fixed-size, differentiable material transform.
    # Each view still uses the native renderer and its backward pass.
    def transport(xyz, density_raw, scale_raw, rot_raw, v_grid, t_grid, ids):
        disp, derivative = ffd.forward_basis(xyz, v_grid)
        dn = density_raw.exp()
        time = basis @ t_grid
        coeff = time[ids]
        moved = xyz + (coeff @ disp.flatten(0, 1).T).view(batch, -1, 3)
        K = identity + (coeff @ derivative.flatten(0, 2).T).view(batch, -1, 3, 3)
        det = (K[:, :, 0] * torch.linalg.cross(K[:, :, 1], K[:, :, 2])).sum(-1, keepdim=True)
        opacity = dn / det.clamp_min(0.1)
        reg = (
            1.2 * (v_grid - field).square().mean()
            + 0.001 * (time - basis @ clock).square().mean()
            + 0.00012 * (det - 1).square().mean()
            + 0.1 * F.relu(0.5 - det).square().mean()
        )
        return moved, opacity, scale_raw.exp(), F.normalize(rot_raw, dim=-1), K, reg

    batches = torch.as_tensor(order[: steps * batch], device=dev).reshape(steps, batch)
    # Isolate graph-capture leaves from the optimizer and its eager warmup.
    inputs = tuple(p.detach().clone().requires_grad_() for p in params)
    move = torch.cuda.make_graphed_callables(transport, (*inputs, batches[0].clone()))
    for it in range(steps):
        ids = order[it * batch : (it + 1) * batch].tolist()
        factor = 0.05 + 0.95 * math.cos(it / steps * math.pi / 2) ** 2
        for group, lr in zip(opt.param_groups, rates):
            group["lr"] = lr * factor
        opt.zero_grad(set_to_none=True)
        moved, opacity, sc, rt, K, reg = move(*params, batches[it])
        outputs = []
        for j, i in enumerate(ids):
            outputs.append(
                rasts[i](
                    means3D=moved[j],
                    means2D=screen,
                    opacities=opacity[j],
                    scales=sc,
                    rotations=rt,
                    deformJacobians=K[j],
                )[0][0]
            )
        residual = (torch.stack(outputs) - projs_train[batches[it]]) / norm
        loss = (
            0.026 * (residual.square() + 0.012**2).sqrt().mean() + 0.65 * residual.square().mean()
        )
        (loss + reg).backward()
        opt.step()

    with torch.no_grad():
        xyz_out = xyz.cpu().numpy()
        dens_out = density_raw.exp().cpu().numpy()
        scale_out = scale_raw.exp().cpu().numpy()
        rot_out = F.normalize(rot_raw, dim=-1).cpu().numpy()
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
            grid_spacing=np.array(grid_spacing, dtype=np.float64),
            off_origin=np.array(scanner_cfg["offOrigin"], dtype=np.float32),
            nt=np.int32(nt),
            t_spacing=np.float64(t_spacing),
        )


@torch.no_grad()
def evaluate_deformation(
    model_dir: str,
    points_world: np.ndarray,
    timestamps: np.ndarray,
):
    """Evaluate continuous Lagrangian displacement & analytical Jacobian through cbct4d.ffd.FFD."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False) as state:
        d = dict(state)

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
    t_query = torch.tensor(
        np.asarray(timestamps, dtype=np.float32).reshape(-1), dtype=torch.float32, device=dev
    )
    pts = torch.tensor(np.asarray(points_world, dtype=np.float32), dtype=torch.float32, device=dev)

    # Exact canonical zero-temporal-mean centering over training timestamps
    w_mean = t_net(t_train, t_grid).mean(dim=0, keepdim=True)
    w_q = t_net(t_query, t_grid) - w_mean  # [T, R]

    # The world derivative is linear in coefficients. Interpolate each
    # spatial factor once, then combine at arbitrary continuous times.
    eye = torch.eye(3, device=dev)
    fields = [ffd(pts, ctrl.contiguous()) for ctrl in v_grid.unbind(-1)]
    u, jac = (torch.stack(items) for items in zip(*fields))
    disp = torch.einsum("tr,rpi->tpi", w_q, u)
    K = eye + torch.einsum("tr,rpij->tpij", w_q, jac - eye)
    return disp.cpu().numpy(), K.cpu().numpy()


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
from scipy.ndimage import gaussian_filter, convolve


class PanelStream:
    def __init__(self, mix):
        self.mix = mix.astype(float)
        self.history = None
        phi = np.arange(8) * np.pi / 8
        axes = np.stack((np.cos(phi), np.sin(phi)), 1)
        # Leave-one-out optical gauge consensus.
        self.keep = np.array([np.delete(np.arange(8), i) for i in range(8)])
        self.axes = axes
        self.design = axes[self.keep]
        self.inverses = np.linalg.pinv(self.design)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        g = gauge[self.keep]
        candidates = self.inverses @ g[..., None]
        err = (self.design @ candidates)[..., 0] - g
        shift = candidates[np.argmin((err**2).sum(1)), :, 0]
        if np.max(np.abs(self.axes @ shift - gauge)) < 0.85:
            shift = self.axes.T @ gauge / 4
        read = np.exp(-projections.astype(float))
        if self.history is None:
            self.history = np.zeros((2, *read.shape))
            self.dose = np.zeros_like(read)
        r = retain.astype(float)[:, None, None]
        trail = (self.mix * retain) @ self.history.reshape(2, -1)
        flux = (read - trail.reshape(read.shape)) / (1 - self.mix @ retain)
        # Recover missing shared charge with an iterative discrete harmonic
        # extension, before updating the lag stores.
        if invalid.any():
            kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float) / 4
            for _ in range(8):
                flux[invalid] = convolve(flux, kernel, mode="mirror")[invalid]
        self.history = r * self.history + (1 - r) * flux
        # Deconvolve charge sharing before undoing nonlinear collection.
        if self.mix.sum() > 0:
            q = flux
            for _ in range(6):
                q = (flux - 0.16 * gaussian_filter(q, 2, radius=4, mode="mirror")) / 0.84
            load = 0.65 * self.dose + 0.35 * np.mean(self.dose, axis=0)
            eta = 1 / (1 + (0.14 + 0.18 * soft) * load)
            flux = np.clip(q / np.maximum(eta - 0.095 * q, 0.25), 0, 2)
            self.dose = 0.92 * self.dose + 0.08 * flux
        good = np.abs(monitor - np.median(monitor)) <= 0.012
        mixed = flux / np.mean(monitor[good])
        trans = mixed
        for _ in range(6):
            trans = mixed - scatter * gaussian_filter(1 - trans, 2, radius=4, mode="mirror")
        trans = trans.clip(0.004, 1.3)
        line = -np.log(trans)
        for _ in range(5):
            lo = soft * np.exp(-1.31 * line)
            hi = (1 - soft) * np.exp(-0.79 * line)
            line += (lo + hi - trans) / (1.31 * lo + 0.79 * hi)
        # Stabilize quantum noise before denoising overlapping cosine patches.
        # The highest mixed difference rejects locally linear trends.
        if self.mix.sum() > 0:
            from scipy.ndimage import uniform_filter
            from scipy.fft import dct

            root = np.exp(-0.5 * line)
            lap = convolve(root, np.outer([1, -2, 1], [1, -2, 1]) / 6, mode="mirror")
            noise = max(1e-6, np.median(abs(lap)) / 0.6745)
            n = 4
            basis = dct(np.eye(n), axis=0, norm="ortho")
            transform = np.kron(basis, basis)
            patches = np.lib.stride_tricks.sliding_window_view(
                np.pad(root, n - 1, mode="reflect"), (n, n)
            )
            coeff = patches.reshape(-1, n * n) @ transform.T
            # Continuous attenuation of small AC coefficients.
            ac = coeff[:, 1:]
            scaled = (ac / (1.95 * noise)) ** 2
            ac *= 1 - 1 / (1 + scaled * scaled)
            filtered = (coeff @ transform).reshape(patches.shape)
            h, w = root.shape
            clean = sum(
                filtered[i : i + h, j : j + w, n - 1 - i, n - 1 - j]
                for i in range(n)
                for j in range(n)
            ) / (n * n)
            line = -2 * np.log(clean.clip(0.02, 1))
            line[uniform_filter(line, size=3) < noise] = 0
        return line.clip(min=0).astype("f"), shift.clip(-16, 16).astype("f")


def calibrated_scene(input_npz, output_dir):
    from cbct4d.dataset import Scene

    with np.load(input_npz, allow_pickle=False) as f:
        scan = dict(f)
    stream = PanelStream(scan["mix"])
    panels = zip(
        *(
            scan[key]
            for key in ("projections", "invalid", "gauge", "monitor", "soft", "scatter", "retain")
        )
    )
    lines, offsets = zip(*(stream.step(*args) for args in panels))
    lines, offsets = np.stack(lines), np.stack(offsets)
    np.savez(os.path.join(output_dir, "panel.npz"), mono=lines, shift=offsets)
    scan["offDetector"] = scan["offDetector"] + offsets.T
    scan["projections"] = lines
    with tempfile.NamedTemporaryFile(suffix=".npz") as tmp:
        np.savez(tmp, **scan)
        tmp.flush()
        return Scene(tmp.name, data_device="cuda", shuffle=False)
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
