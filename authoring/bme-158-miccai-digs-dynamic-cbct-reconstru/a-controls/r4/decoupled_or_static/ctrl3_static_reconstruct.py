"""Control 3 (decoupled-static-naive) reconstruct.py: static-only Gaussian splatting (zero motion)."""
import argparse
import os
import numpy as np
import torch

from cbct4d.dataset import Scene
from cbct4d.gaussian import GaussianModel, render
from cbct4d.panel import PanelStream


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    d = np.load(input_npz, allow_pickle=False)
    nt, H, W = d["projections"].shape
    stream = PanelStream(d["mix"].astype(np.float32))
    monos = np.zeros((nt, H, W), dtype=np.float32)
    shifts = np.zeros((nt, 2), dtype=np.float32)
    for k in range(nt):
        m, s = stream.step(
            d["projections"][k],
            d["invalid"][k],
            d["gauge"][k],
            d["monitor"][k],
            np.float32(d["soft"][k]),
            np.float32(d["scatter"][k]),
            d["retain"][k],
        )
        monos[k] = m
        shifts[k] = s
    np.savez(os.path.join(output_dir, "panel.npz"), mono=monos, shift=shifts)

    scene = Scene(input_npz, data_device="cuda", shuffle=False)
    cams = scene.getTrainCameras()
    for k, cam in enumerate(cams):
        cam.original_image = torch.tensor(monos[k] * scene.scene_scale, device="cuda", dtype=torch.float32).unsqueeze(0)

    gm = GaussianModel(scale_bound=(0.02, 0.25))
    rng = np.random.RandomState(seed)
    pts = rng.uniform(-0.7, 0.7, size=(1200, 3)).astype(np.float32)
    dens = np.full((1200, 1), 0.008, dtype=np.float32)
    gm.create_from_pcd(pts, dens, device="cuda")
    gm.setup_v_grid(scene.scanner_cfg, [16, 16, 16], num_rank=1, unified=True, bspline=True)
    gm.setup_t_grid(len(cams), 8, num_rank=1, train_timestamps=scene.timestamps)

    opt = torch.optim.Adam(
        [
            {"params": [gm._xyz], "lr": 0.005},
            {"params": [gm._density], "lr": 0.02},
            {"params": [gm._scaling], "lr": 0.01},
            {"params": [gm._rotation], "lr": 0.005},
        ]
    )
    # Static fit only (v_grid stays zero, though render uses stage="fine" so deformJacobians=I is passed)
    for it in range(180):
        cam = cams[it % len(cams)]
        opt.zero_grad()
        out = render(cam, gm, stage="fine")["render"]
        loss = torch.abs(out - cam.original_image).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        np.savez(
            os.path.join(output_dir, "model.npz"),
            xyz=gm.get_xyz.cpu().numpy().astype(np.float32),
            density=gm.get_density.cpu().numpy().astype(np.float32),
            scaling=gm.get_scaling.cpu().numpy().astype(np.float32),
            rotation=gm.get_rotation.cpu().numpy().astype(np.float32),
        )
        np.savez(
            os.path.join(output_dir, "deform.npz"),
            nVoxel=np.array(scene.scanner_cfg["nVoxel"], dtype=np.int32),
            dVoxel=np.array(scene.scanner_cfg["dVoxel"], dtype=np.float32),
            offOrigin=np.array(scene.scanner_cfg["offOrigin"], dtype=np.float32),
            v_spacing=np.array([16.0, 16.0, 16.0], dtype=np.float32),
            v_grid=gm._v_grid.detach().cpu().numpy().astype(np.float32),
            t_grid=gm._t_grid.detach().cpu().numpy().astype(np.float32),
            nt=np.int32(len(cams)),
            t_spacing=np.float32(8.0),
            ts_train=scene.timestamps.astype(np.float32),
        )


def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    from cbct4d.ffd import FFD
    from cbct4d.gaussian.gaussian_model import TemporalBSpline

    with np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False) as f:
        nV = f["nVoxel"].tolist()
        dV = f["dVoxel"].tolist()
        off = f["offOrigin"].tolist()
        v_sp = f["v_spacing"].tolist()
        v_grid = torch.tensor(f["v_grid"], device="cuda", dtype=torch.float32)
        t_grid = torch.tensor(f["t_grid"], device="cuda", dtype=torch.float32)
        nt = int(f["nt"])
        t_sp = float(f["t_spacing"])
        ts_train = torch.tensor(f["ts_train"], device="cuda", dtype=torch.float32)

    ffd = FFD(nV, dV, v_sp, n_channels=3, return_jacobian=True, off_origin=off).to("cuda")
    tnet = TemporalBSpline(nt, t_sp).to("cuda")
    pts = torch.tensor(np.asarray(points_world, dtype=np.float32), device="cuda")
    ts = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    with torch.no_grad():
        w_tr = tnet(ts_train, t_grid).mean(dim=0, keepdim=True)
        w_q = tnet(torch.tensor(ts, device="cuda", dtype=torch.float32), t_grid) - w_tr
        disps, jacs = [], []
        for ti in range(len(ts)):
            grid_t = torch.einsum("xyzcr,r->xyzc", v_grid, w_q[ti]).contiguous()
            d_t, k_t = ffd(pts, grid_t)
            disps.append(d_t.cpu().numpy())
            jacs.append(k_t.cpu().numpy())
    return np.stack(disps, axis=0).astype(np.float32), np.stack(jacs, axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    reconstruct_scan(args.input, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
