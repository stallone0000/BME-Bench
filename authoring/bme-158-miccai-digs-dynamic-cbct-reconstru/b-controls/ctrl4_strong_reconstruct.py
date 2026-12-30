"""Control 4 (strong-competent-baseline) reconstruct.py:
Full GPU 4D GaussianModel + FFD + CUDA GaussianRasterizer(deformJacobians) solver
using standard coarse-to-fine Adam with rank-1 single-mode FFD and L1 projection loss.
"""
import argparse
import os
import numpy as np
import torch

from cbct4d.dataset.dataset_readers import angle2pose
from cbct4d.dataset.cameras import Camera
from cbct4d.gaussian import GaussianModel, render
from cbct4d.panel import PanelStream


def _build_calibrated_cameras(d, monos, shifts):
    n_voxel = np.asarray(d["nVoxel"], dtype=np.int64)
    d_voxel = np.asarray(d["dVoxel"], dtype=np.float64)
    s_voxel = n_voxel * d_voxel
    n_det = np.asarray(d["nDetector"], dtype=np.int64)
    d_det = np.asarray(d["dDetector"], dtype=np.float64)
    s_det = n_det * d_det
    off_origin = np.asarray(d["offOrigin"], dtype=np.float64)
    off_det_nom = np.asarray(d["offDetector"], dtype=np.float64)  # [2, Nt]
    off_det_act = off_det_nom + shifts.astype(np.float64).T  # [2, Nt]

    scene_scale = 2.0 / float(np.max(s_voxel))
    scanner_cfg = {
        "DSD": float(d["DSD"]) * scene_scale,
        "DSO": float(d["DSO"]) * scene_scale,
        "nVoxel": n_voxel.tolist(),
        "dVoxel": (d_voxel * scene_scale).tolist(),
        "sVoxel": (s_voxel * scene_scale).tolist(),
        "nDetector": n_det.tolist(),
        "dDetector": (d_det * scene_scale).tolist(),
        "sDetector": (s_det * scene_scale).tolist(),
        "offOrigin": (off_origin * scene_scale).tolist(),
        "offDetector": (off_det_act * scene_scale).tolist(),
        "mode": "cone",
    }
    angles = np.asarray(d["angles"], dtype=np.float64)
    ts = np.asarray(d["timestamps"], dtype=np.float32)
    FovX = float(np.arctan2(scanner_cfg["sDetector"][0] / 2.0, scanner_cfg["DSD"]) * 2.0)
    FovY = float(np.arctan2(scanner_cfg["sDetector"][1] / 2.0, scanner_cfg["DSD"]) * 2.0)
    cams = []
    for k in range(len(angles)):
        c2w = angle2pose(scanner_cfg["DSO"], float(angles[k]))
        w2c = np.linalg.inv(c2w)
        R = w2c[:3, :3].T
        T = w2c[:3, 3]
        img = torch.tensor(monos[k] * scene_scale, dtype=torch.float32).unsqueeze(0)
        cams.append(
            Camera(
                colmap_id=k,
                scanner_cfg=scanner_cfg,
                R=R,
                T=T,
                angle=float(angles[k]),
                mode=1,
                FoVx=FovX,
                FoVy=FovY,
                image=img,
                image_name=f"{k:04d}",
                uid=k,
                t=float(ts[k]),
                data_device="cuda",
            )
        )
    return cams, scanner_cfg, scene_scale, ts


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

    cams, scanner_cfg, scene_scale, ts = _build_calibrated_cameras(d, monos, shifts)
    off_w = np.asarray(scanner_cfg["offOrigin"], dtype=np.float32)

    # Initialize 2400 Gaussians inside cylindrical thorax FOV
    rng = np.random.RandomState(seed)
    pts_list = []
    while len(pts_list) < 2400:
        cand = rng.uniform(-0.85, 0.85, size=(4000, 3)).astype(np.float32)
        keep = (cand[:, 0] ** 2 + cand[:, 1] ** 2) <= 0.78**2
        pts_list.extend((cand[keep] + off_w[None, :]).tolist())
    pts_init = np.array(pts_list[:2400], dtype=np.float32)
    dens_init = np.full((2400, 1), 0.004, dtype=np.float32)

    gm = GaussianModel(scale_bound=(0.015, 0.22))
    gm.create_from_pcd(pts_init, dens_init, device="cuda")

    # Competent rank-1 single-mode B-spline FFD
    v_spacing = [16.0, 16.0, 16.0]
    t_spacing = 4.0
    gm.setup_v_grid(scanner_cfg, v_spacing, num_rank=1, unified=True, bspline=True)
    gm.setup_t_grid(nt, t_spacing, num_rank=1, train_timestamps=ts)
    with torch.no_grad():
        gm._t_grid.copy_(0.05 * torch.sin(torch.linspace(0, 4 * np.pi, gm._t_grid.shape[0], device="cuda"))[:, None])

    opt_gs = torch.optim.Adam(
        [
            {"params": [gm._xyz], "lr": 0.004},
            {"params": [gm._density], "lr": 0.018},
            {"params": [gm._scaling], "lr": 0.012},
            {"params": [gm._rotation], "lr": 0.006},
        ]
    )
    opt_def = torch.optim.Adam(
        [
            {"params": [gm._v_grid], "lr": 0.006},
            {"params": [gm._t_grid], "lr": 0.012},
        ]
    )

    order = np.arange(nt)
    # Stage 1: Coarse static reconstruction (300 iters)
    for it in range(300):
        if it % nt == 0:
            rng.shuffle(order)
        cam = cams[int(order[it % nt])]
        opt_gs.zero_grad()
        pred = render(cam, gm, stage="coarse")["render"]
        loss = torch.abs(pred - cam.original_image).mean()
        loss.backward()
        opt_gs.step()

    # Stage 2: Fine dynamic reconstruction (500 iters) with rank-1 FFD + basic smoothness/diffeo reg
    for it in range(500):
        if it % nt == 0:
            rng.shuffle(order)
        cam = cams[int(order[it % nt])]
        opt_gs.zero_grad()
        opt_def.zero_grad()
        pred = render(cam, gm, stage="fine")["render"]
        data_loss = torch.abs(pred - cam.original_image).mean()

        # Simple smoothness + non-folding reg
        vg = gm._v_grid
        smooth = (
            (vg[1:] - vg[:-1]).pow(2).mean()
            + (vg[:, 1:] - vg[:, :-1]).pow(2).mean()
            + (vg[:, :, 1:] - vg[:, :, :-1]).pow(2).mean()
        )
        _, jac = gm.deformation(gm.get_xyz.detach(), cam.t)
        det = torch.linalg.det(jac)
        diffeo_pen = torch.relu(0.50 - det).pow(2).mean() + torch.relu(det - 1.90).pow(2).mean()
        loss = data_loss + 0.02 * smooth + 0.1 * diffeo_pen
        loss.backward()
        opt_gs.step()
        opt_def.step()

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
            nVoxel=np.array(scanner_cfg["nVoxel"], dtype=np.int32),
            dVoxel=np.array(scanner_cfg["dVoxel"], dtype=np.float32),
            offOrigin=np.array(scanner_cfg["offOrigin"], dtype=np.float32),
            v_spacing=np.array(v_spacing, dtype=np.float32),
            v_grid=gm._v_grid.detach().cpu().numpy().astype(np.float32),
            t_grid=gm._t_grid.detach().cpu().numpy().astype(np.float32),
            nt=np.int32(nt),
            t_spacing=np.float32(t_spacing),
            ts_train=ts.astype(np.float32),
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
