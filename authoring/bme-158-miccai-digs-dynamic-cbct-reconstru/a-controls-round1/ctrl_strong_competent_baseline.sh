#!/usr/bin/env bash
set -euo pipefail
# Strong Competent Baseline (Bug-Free, Full-Spec Paper-Default Rank-3 L2 4DGS):
# - Exact cbct4d.ffd.FFD + exact analytical Jacobian
# - Exact physical timestamps t_train + canonical zero-temporal-mean gauge
# - Real CUDA GaussianRasterizer WITH deformJacobians=K
# - Hit-count-normalized ramp-FBP initialization
# - Rank-3 spatial-temporal cubic B-spline FFD (9x9x9 spatial, 16 temporal knots)
# - Standard L2 projection loss (paper default!) + spatial bending + temporal reg + diffeomorphic Jacobian barrier
# - Standard 2-stage coarse->fine Adam schedule
bash /solution/solve.sh >/dev/null
cat << 'EOF' > /workspace/cbct4d/reconstruct.py
import argparse
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

from cbct4d.dataset import Scene
from cbct4d.ffd import FFD
from cbct4d.gaussian.gaussian_model import TemporalBSpline
from cbct4d.utils.general_utils import safe_state
from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)


def _backproject_init(projs, cams, scanner_cfg, n_vox=32):
    dev = projs.device
    W = projs.shape[2]
    freqs = torch.fft.rfftfreq(W, device=dev)
    ramp = freqs * torch.cos(0.5 * math.pi * freqs / freqs.max().clamp_min(1e-6))
    projs_f = torch.fft.irfft(torch.fft.rfft(projs, dim=-1) * ramp[None, None, :], n=W, dim=-1)
    off = torch.tensor(scanner_cfg["offOrigin"], dtype=torch.float32, device=dev)
    sv = torch.tensor(scanner_cfg["sVoxel"], dtype=torch.float32, device=dev)
    axes = [off[a] - 0.5 * sv[a] + (torch.arange(n_vox, device=dev, dtype=torch.float32) + 0.5) * (sv[a] / n_vox) for a in range(3)]
    gx, gy, gz = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    pts_h = torch.cat([pts, torch.ones(pts.shape[0], 1, device=dev)], dim=-1)
    vol = torch.zeros(pts.shape[0], device=dev)
    hit = torch.zeros(pts.shape[0], device=dev)
    for k, cam in enumerate(cams):
        clip = pts_h @ cam.full_proj_transform
        ndc = clip[:, :2] / (clip[:, 3:4] + 1e-7)
        in_v = ((ndc[:, 0].abs() <= 1.0) & (ndc[:, 1].abs() <= 1.0)).float()
        vol += F.grid_sample(projs_f[k:k+1, None], ndc.view(1, 1, -1, 2), align_corners=False, padding_mode="zeros").reshape(-1)
        hit += in_v
    return (vol / hit.clamp_min(1.0)).reshape(n_vox, n_vox, n_vox).clamp_min(0.0), torch.stack([gx, gy, gz], dim=-1)


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    safe_state(seed)
    os.makedirs(output_dir, exist_ok=True)
    dev = torch.device("cuda")
    scene = Scene(input_npz, data_device="cuda", shuffle=False)
    cams = scene.getTrainCameras()
    cfg = scene.scanner_cfg
    nt = len(cams)
    t_train = torch.tensor(scene.timestamps, dtype=torch.float32, device=dev)
    projs_train = torch.stack([c.original_image[0] for c in cams], dim=0).contiguous()

    fbp, gpts = _backproject_init(projs_train, cams, cfg, n_vox=32)
    off = torch.tensor(cfg["offOrigin"], dtype=torch.float32, device=dev)
    sv = torch.tensor(cfg["sVoxel"], dtype=torch.float32, device=dev)
    rad_lim = (0.43 * max(float(sv[0]), float(sv[1]))) ** 2
    mask = (fbp > fbp.quantile(0.65)) & (((gpts[..., 0] - off[0]) ** 2 + (gpts[..., 1] - off[1]) ** 2) < rad_lim)
    cand = gpts[mask]
    n_pts = min(2200, max(512, int(cand.shape[0])))
    gen = torch.Generator(device=dev).manual_seed(seed + 17)
    sel = torch.randperm(cand.shape[0], generator=gen, device=dev)[:n_pts]
    xyz_init = cand[sel] + (torch.rand((n_pts, 3), generator=gen, device=dev) - 0.5) * (1.2 * sv / 32.0)

    vol_ext = float(max(cfg["sVoxel"]))
    smin, smax = 0.011 * vol_ext, 0.110 * vol_ext
    act_s = lambda s: torch.sigmoid(s) * (smax - smin) + smin
    inv_s = lambda v: torch.log(((v - smin) / (smax - smin)).clamp(1e-4, 1 - 1e-4) / (1 - ((v - smin) / (smax - smin)).clamp(1e-4, 1 - 1e-4)))
    act_d = lambda d: F.softplus(d, beta=25.0)
    inv_d = lambda v: torch.log(torch.expm1(25.0 * v).clamp_min(1e-6)) / 25.0

    xyz = torch.nn.Parameter(xyz_init.clone())
    density_raw = torch.nn.Parameter(inv_d(torch.full((n_pts, 1), 0.008, device=dev)))
    scale_raw = torch.nn.Parameter(inv_s(torch.full((n_pts, 3), 0.036 * vol_ext, device=dev)))
    rot_raw = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).repeat(n_pts, 1))

    n_rank = 3
    grid_spacing = [float(nv) / 6.0 for nv in cfg["nVoxel"]]  # 9x9x9 grid
    ffd = FFD(cfg["nVoxel"], cfg["dVoxel"], grid_spacing, 3, True, cfg["offOrigin"]).to(dev)
    gx, gy, gz = ffd.grid_dim
    v_grid = torch.nn.Parameter(torch.zeros((gx, gy, gz, 3, n_rank), device=dev))

    target_nc = min(16, max(8, nt // 3 + 4))
    t_spacing = max(1.0, float(nt - 1) / max(float(target_nc - 4), 1.0))
    t_net = TemporalBSpline(nt, t_spacing).to(dev)
    tk = torch.linspace(0.0, 1.0, t_net.nc, device=dev)
    t_grid = torch.nn.Parameter(torch.stack([
        0.35 * torch.sin(2 * math.pi * 1.5 * tk),
        0.35 * torch.cos(2 * math.pi * 1.5 * tk),
        0.25 * torch.sin(2 * math.pi * 3.0 * tk),
    ], dim=-1))

    gp = torch.linspace(-0.36 * vol_ext, 0.36 * vol_ext, 7, device=dev)
    px, py, pz = torch.meshgrid(gp + off[0], gp + off[1], gp + off[2], indexing="ij")
    probe_pts = torch.stack([px, py, pz], dim=-1).reshape(-1, 3)
    probe_cached = ffd.precompute_weights(probe_pts)

    rasts = [
        GaussianRasterizer(GaussianRasterizationSettings(
            image_height=int(c.image_height), image_width=int(c.image_width),
            tanfovx=math.tan(c.FoVx * 0.5), tanfovy=math.tan(c.FoVy * 0.5), scale_modifier=1.0,
            viewmatrix=c.world_view_transform, projmatrix=c.full_proj_transform,
            prefiltered=False, mode=int(c.mode), debug=False,
        ))
        for c in cams
    ]
    opt_g = torch.optim.Adam([
        {"params": [xyz], "lr": 0.004}, {"params": [density_raw], "lr": 0.028},
        {"params": [scale_raw], "lr": 0.016}, {"params": [rot_raw], "lr": 0.010},
    ])
    opt_d = torch.optim.Adam([
        {"params": [v_grid], "lr": 0.004}, {"params": [t_grid], "lr": 0.018},
    ])

    n_iters = 520 if nt >= 32 else 200
    n_coarse = int(0.20 * n_iters)
    eye3 = torch.eye(3, device=dev).unsqueeze(0)
    m2 = torch.zeros_like(xyz, requires_grad=True)
    order = torch.randperm(nt, generator=gen, device=dev).tolist()
    ptr = 0

    for it in range(n_iters):
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)
        sc, dn, rt = act_s(scale_raw), act_d(density_raw), F.normalize(rot_raw, dim=-1)
        if it >= n_coarse:
            w_raw = t_net(t_train, t_grid)
            w_all = w_raw - w_raw.mean(dim=0, keepdim=True)
            U_xyz, JU_xyz = ffd.forward_basis(xyz, v_grid, return_jacobian=True)
            _, JU_probe = ffd.forward_basis(probe_pts, v_grid, return_jacobian=True, cached=probe_cached)

        loss_p, loss_j = 0.0, 0.0
        for _ in range(2):
            idx = order[ptr]; ptr = (ptr + 1) % nt
            if it < n_coarse:
                xyz_t, K = xyz, None
            else:
                wt = w_all[idx]
                xyz_t = xyz + U_xyz.matmul(wt)
                K = eye3 + JU_xyz.matmul(wt)
                detK = torch.linalg.det(eye3 + JU_probe.matmul(wt))
                loss_j = loss_j + F.relu(0.38 - detK).pow(2).mean() * 1.5
            pred, _ = rasts[idx](
                means3D=xyz_t.contiguous(), means2D=m2, opacities=dn.contiguous(),
                scales=sc.contiguous(), rotations=rt.contiguous(),
                deformJacobians=K.contiguous() if K is not None else None,
            )
            loss_p = loss_p + F.mse_loss(pred[0], projs_train[idx])

        loss = loss_p / 2.0
        if it >= n_coarse:
            d2x = v_grid[2:] - 2 * v_grid[1:-1] + v_grid[:-2]
            d2y = v_grid[:, 2:] - 2 * v_grid[:, 1:-1] + v_grid[:, :-2]
            d2z = v_grid[:, :, 2:] - 2 * v_grid[:, :, 1:-1] + v_grid[:, :, :-2]
            bend = d2x.pow(2).mean() + d2y.pow(2).mean() + d2z.pow(2).mean()
            d2t = w_all[2:] - 2 * w_all[1:-1] + w_all[:-2]
            loss = loss + 0.003 * bend + 0.0005 * d2t.pow(2).mean() + loss_j / 2.0

        loss.backward()
        if it < n_coarse:
            opt_g.step()
        else:
            decay = 0.5 * (1.0 + math.cos(math.pi * float(it - n_coarse) / max(float(n_iters - n_coarse), 1.0)))
            for pg, blr in zip(opt_g.param_groups, [0.0035, 0.022, 0.013, 0.008]):
                pg["lr"] = blr * (0.10 + 0.90 * decay)
            for pg, blr in zip(opt_d.param_groups, [0.004, 0.018]):
                pg["lr"] = blr * (0.10 + 0.90 * decay)
            opt_g.step()
            opt_d.step()

    with torch.no_grad():
        np.savez(
            os.path.join(output_dir, "model.npz"),
            xyz=xyz.detach().cpu().numpy().astype(np.float32),
            density=act_d(density_raw).detach().cpu().numpy().astype(np.float32),
            scaling=act_s(scale_raw).detach().cpu().numpy().astype(np.float32),
            rotation=F.normalize(rot_raw, dim=-1).detach().cpu().numpy().astype(np.float32),
        )
        np.savez(
            os.path.join(output_dir, "deform.npz"),
            v_grid=v_grid.detach().cpu().numpy().astype(np.float32),
            t_grid=t_grid.detach().cpu().numpy().astype(np.float32),
            train_timestamps=t_train.detach().cpu().numpy().astype(np.float32),
            n_voxel=np.array(cfg["nVoxel"], dtype=np.int32),
            d_voxel=np.array(cfg["dVoxel"], dtype=np.float32),
            grid_spacing=np.array(grid_spacing, dtype=np.float32),
            off_origin=np.array(cfg["offOrigin"], dtype=np.float32),
            nt=np.int32(nt),
            t_spacing=np.float32(t_spacing),
        )


@torch.no_grad()
def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False)
    ffd = FFD(d["n_voxel"].tolist(), d["d_voxel"].tolist(), d["grid_spacing"].tolist(), 3, True, d["off_origin"].tolist()).to(dev)
    t_net = TemporalBSpline(int(d["nt"]), float(d["t_spacing"])).to(dev)
    v_grid = torch.tensor(d["v_grid"], dtype=torch.float32, device=dev)
    t_grid = torch.tensor(d["t_grid"], dtype=torch.float32, device=dev)
    t_train = torch.tensor(d["train_timestamps"], dtype=torch.float32, device=dev)
    t_q = torch.tensor(np.asarray(timestamps, dtype=np.float32).reshape(-1), dtype=torch.float32, device=dev)
    pts = torch.tensor(np.asarray(points_world, dtype=np.float32), dtype=torch.float32, device=dev)
    w_q = t_net(t_q, t_grid) - t_net(t_train, t_grid).mean(dim=0, keepdim=True)
    disps, jacs = [], []
    for k in range(t_q.shape[0]):
        dk, Kk = ffd(pts, torch.einsum("xyzcr,r->xyzc", v_grid, w_q[k]).contiguous())
        disps.append(dk); jacs.append(Kk)
    return torch.stack(disps, dim=0).cpu().numpy().astype(np.float32), torch.stack(jacs, dim=0).cpu().numpy().astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    reconstruct_scan(a.input, a.output, a.seed)


if __name__ == "__main__":
    main()
EOF
echo "[ctrl_strong_competent_baseline] Installed strong bug-free rank-3 L2 baseline."
