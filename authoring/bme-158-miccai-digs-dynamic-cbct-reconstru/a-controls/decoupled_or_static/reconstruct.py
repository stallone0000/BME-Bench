"""Control 3: Static decoupled 3D Gaussian Splatting (real CUDA rasterizer + FFD, zero motion)."""
import argparse
import os
import numpy as np
import torch

from cbct4d.dataset import Scene
from cbct4d.ffd import FFD
from cbct4d.gaussian import GaussianModel, render


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")

    from cbct4d.panel import calibrated_scene
    scene = calibrated_scene(input_npz, output_dir)
    cams = scene.getTrainCameras()
    gm = GaussianModel(scale_bound=(0.015, 0.14))

    # Initialize uniform 3D grid of Gaussians inside torso cylinder
    g1 = np.linspace(-0.75, 0.75, 13, dtype=np.float32)
    gx, gy, gz = np.meshgrid(g1, g1, g1, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    pts = pts[(pts[:, 0] ** 2 + pts[:, 1] ** 2) <= 0.78 ** 2]
    dens = np.full((pts.shape[0], 1), 0.008, dtype=np.float32)
    gm.create_from_pcd(pts, dens, device="cuda")
    gm.setup_v_grid(scene.scanner_cfg, [8, 8, 8], num_rank=1, unified=True, bspline=True)
    gm.setup_t_grid(len(cams), 4, num_rank=1, train_timestamps=scene.timestamps)

    opt = torch.optim.Adam(
        [
            {"params": [gm._xyz], "lr": 0.003},
            {"params": [gm._density], "lr": 0.03},
            {"params": [gm._scaling], "lr": 0.015},
            {"params": [gm._rotation], "lr": 0.01},
        ]
    )

    rng = np.random.RandomState(seed)
    for it in range(360):
        idx = int(rng.randint(0, len(cams)))
        cam = cams[idx]
        pkg = render(cam, gm, stage="coarse")
        loss = (pkg["render"] - cam.original_image).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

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
            grid_spacing=np.array([8.0, 8.0, 8.0], dtype=np.float32),
            v_grid=np.zeros(gm.DeformNetwork.grid_dim + (3,), dtype=np.float32),
        )


def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    device = torch.device("cuda")
    d = np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False)
    ffd = FFD(
        d["n_voxel"], d["d_voxel"], d["grid_spacing"], n_channels=3, return_jacobian=True, off_origin=d["off_origin"]
    ).to(device)
    pts = torch.tensor(np.asarray(points_world, dtype=np.float32), device=device)
    grid = torch.tensor(d["v_grid"], dtype=torch.float32, device=device)
    ts = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    disps, jacs = [], []
    with torch.no_grad():
        for _ in ts:
            u, K = ffd(pts, grid)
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
