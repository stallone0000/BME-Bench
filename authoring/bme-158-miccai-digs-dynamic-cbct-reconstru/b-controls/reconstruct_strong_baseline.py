"""Control 4: Strong Competent Baseline — Full 4D Dynamic Gaussian Splatting + FFD + TemporalBSpline.

Represents a genuinely competent, bug-free 4D dynamic CBCT solver a skilled engineer or strong
agent builds in 30-50 turns:
  - Exact 64-pt differentiable cubic B-spline FFD on CUDA
  - Cone-beam ramp-filtered backprojection seeding (~2200 Gaussians)
  - Coarse-to-fine joint optimization using GaussianRasterizer + deformJacobians
  - Continuous 1D cubic B-spline temporal trajectory with canonical zero-temporal-mean gauge
  - Standard single-mode (rank=1) respiratory motion model + standard L2 projection loss +
    standard spatial/temporal smoothness regularization (NO multi-mode rank-3/4 decomposition,
    NO outlier despiking / robust Huber-Charbonnier loss, NO diffeomorphic Jacobian barrier).
"""
import argparse
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

from cbct4d.dataset import Scene
from cbct4d.ffd import FFD
from cbct4d.gaussian import GaussianModel, render
from cbct4d.gaussian.gaussian_model import TemporalBSpline


def _fbp_seed(cams, scanner_cfg, n_vox=28):
    dev = cams[0].original_image.device
    projs = torch.stack([c.original_image[0] for c in cams], dim=0)
    W = projs.shape[2]
    freqs = torch.fft.rfftfreq(W, device=dev)
    ramp = freqs * torch.cos(0.5 * math.pi * freqs / freqs.max().clamp_min(1e-6))
    pf = torch.fft.irfft(torch.fft.rfft(projs, dim=-1) * ramp[None, None, :], n=W, dim=-1)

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
        in_v = ((ndc[:, 0].abs() <= 1.0) & (ndc[:, 1].abs() <= 1.0)).float()
        val = F.grid_sample(pf[k : k + 1, None], ndc.view(1, 1, -1, 2), align_corners=False, padding_mode="zeros").reshape(-1)
        vol += val
        hit += in_v
    fbp = (vol / hit.clamp_min(1.0)).reshape(n_vox, n_vox, n_vox).clamp_min(0.0)
    return fbp, torch.stack([gx, gy, gz], dim=-1)


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    device = torch.device("cuda")

    scene = Scene(input_npz, data_device="cuda", shuffle=False)
    cams = scene.getTrainCameras()
    nt = len(cams)
    sv = torch.tensor(scene.scanner_cfg["sVoxel"], dtype=torch.float32, device=device)
    off = torch.tensor(scene.scanner_cfg["offOrigin"], dtype=torch.float32, device=device)

    fbp, gpts = _fbp_seed(cams, scene.scanner_cfg, n_vox=28)
    r_xy = (gpts[..., 0] - off[0]) ** 2 + (gpts[..., 1] - off[1]) ** 2
    mask = (fbp > fbp.quantile(0.62)) & (r_xy < (0.43 * float(sv[0])) ** 2)
    cand = gpts[mask]
    probs = (fbp[mask] + 1e-5) / (fbp[mask].sum() + 1e-5)
    n_pts = min(2200, max(512, int(cand.shape[0])))
    gen = torch.Generator(device=device).manual_seed(seed + 11)
    sel = torch.multinomial(probs, n_pts, replacement=(cand.shape[0] < n_pts), generator=gen)
    pts = (cand[sel] + (torch.rand((n_pts, 3), generator=gen, device=device) - 0.5) * (sv / 28.0)).cpu().numpy()

    gm = GaussianModel(scale_bound=(0.014, 0.14))
    dens = np.full((n_pts, 1), 0.008, dtype=np.float32)
    gm.create_from_pcd(pts, dens, device="cuda")

    # Single-mode (rank=1) 4D deformation with standard coarse knots
    v_spacing = [8.0, 8.0, 8.0]
    t_spacing = 5.0
    num_rank = 1
    gm.setup_v_grid(scene.scanner_cfg, v_spacing, num_rank=num_rank, unified=True, bspline=True)
    gm.setup_t_grid(nt, t_spacing, num_rank=num_rank, train_timestamps=scene.timestamps)
    with torch.no_grad():
        t_kn = torch.linspace(0.0, 1.0, gm._t_grid.shape[0], device=device)
        gm._t_grid[:, 0] = 0.35 * torch.sin(4.0 * math.pi * t_kn)

    opt_g = torch.optim.Adam(
        [
            {"params": [gm._xyz], "lr": 0.004},
            {"params": [gm._density], "lr": 0.030},
            {"params": [gm._scaling], "lr": 0.016},
            {"params": [gm._rotation], "lr": 0.010},
        ]
    )
    opt_d = torch.optim.Adam(
        [
            {"params": [gm._v_grid], "lr": 0.006},
            {"params": [gm._t_grid], "lr": 0.025},
        ]
    )

    rng = np.random.RandomState(seed)

    # Stage 1: Coarse static reconstruction (150 steps, batch 2)
    for _ in range(150):
        opt_g.zero_grad(set_to_none=True)
        loss = 0.0
        for _b in range(2):
            cam = cams[int(rng.randint(0, nt))]
            pkg = render(cam, gm, stage="coarse")
            loss = loss + 0.5 * (pkg["render"] - cam.original_image).pow(2).mean()
        loss.backward()
        opt_g.step()

    # Stage 2: Joint 4D single-mode L2 reconstruction (380 steps, batch 2)
    for it in range(380):
        decay = 0.5 * (1.0 + math.cos(math.pi * it / 380.0))
        for pg, blr in zip(opt_g.param_groups, [0.0035, 0.024, 0.014, 0.009]):
            pg["lr"] = blr * (0.15 + 0.85 * decay)
        for pg, blr in zip(opt_d.param_groups, [0.006, 0.025]):
            pg["lr"] = blr * (0.15 + 0.85 * decay)

        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)
        loss_data = 0.0
        for _b in range(2):
            cam = cams[int(rng.randint(0, nt))]
            pkg = render(cam, gm, stage="fine")
            loss_data = loss_data + 0.5 * (pkg["render"] - cam.original_image).pow(2).mean()

        vg = gm._v_grid
        reg_sp = (
            (vg[1:] - vg[:-1]).pow(2).mean()
            + (vg[:, 1:] - vg[:, :-1]).pow(2).mean()
            + (vg[:, :, 1:] - vg[:, :, :-1]).pow(2).mean()
        )
        reg_t = (gm._t_grid[2:] - 2.0 * gm._t_grid[1:-1] + gm._t_grid[:-2]).pow(2).mean()
        # Properly scaled light smoothness regularization (lets real 1D respiratory motion emerge!)
        loss = loss_data + 2e-6 * reg_sp + 5e-7 * reg_t
        loss.backward()
        opt_g.step()
        opt_d.step()

    with torch.no_grad():
        np.savez(
            os.path.join(output_dir, "model.npz"),
            xyz=gm.get_xyz.detach().cpu().numpy().astype(np.float32),
            density=gm.get_density.detach().cpu().numpy().astype(np.float32),
            scaling=gm.get_scaling.detach().cpu().numpy().astype(np.float32),
            rotation=gm.get_rotation.detach().cpu().numpy().astype(np.float32),
        )
        np.savez(
            os.path.join(output_dir, "deform.npz"),
            n_voxel=np.asarray(scene.scanner_cfg["nVoxel"], dtype=np.int32),
            d_voxel=np.asarray(scene.scanner_cfg["dVoxel"], dtype=np.float32),
            off_origin=np.asarray(scene.scanner_cfg["offOrigin"], dtype=np.float32),
            grid_spacing=np.asarray(v_spacing, dtype=np.float32),
            t_spacing=np.float32(t_spacing),
            nt=np.int32(nt),
            train_timestamps=np.asarray(scene.timestamps, dtype=np.float32),
            v_grid=gm._v_grid.detach().cpu().numpy().astype(np.float32),
            t_grid=gm._t_grid.detach().cpu().numpy().astype(np.float32),
        )


def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    device = torch.device("cuda")
    d = np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False)
    ffd = FFD(
        d["n_voxel"], d["d_voxel"], d["grid_spacing"], n_channels=3, return_jacobian=True, off_origin=d["off_origin"]
    ).to(device)
    tnet = TemporalBSpline(int(d["nt"]), float(d["t_spacing"])).to(device)
    v_grid = torch.tensor(d["v_grid"], dtype=torch.float32, device=device)
    t_grid = torch.tensor(d["t_grid"], dtype=torch.float32, device=device)
    ts_tr = torch.tensor(d["train_timestamps"], dtype=torch.float32, device=device)
    pts = torch.tensor(np.asarray(points_world, dtype=np.float32), device=device)
    ts = torch.tensor(np.asarray(timestamps, dtype=np.float32).reshape(-1), device=device)

    with torch.no_grad():
        w_tr = tnet(ts_tr, t_grid)
        w = tnet(ts, t_grid) - w_tr.mean(dim=0, keepdim=True)
        disps, jacs = [], []
        for i in range(w.shape[0]):
            grid_t = torch.einsum("xyzcr,r->xyzc", v_grid, w[i]).contiguous()
            u, K = ffd(pts, grid_t)
            disps.append(u.cpu().numpy())
            jacs.append(K.cpu().numpy())
    return np.stack(disps, axis=0).astype(np.float32), np.stack(jacs, axis=0).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    reconstruct_scan(a.input, a.output, a.seed)


if __name__ == "__main__":
    main()
