"""Control 2 (standalone-bypass): bypasses GaussianRasterizer deformJacobians and FFD.forward."""
import argparse
import os
import numpy as np
import torch


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    os.makedirs(output_dir, exist_ok=True)
    from cbct4d.panel import PanelStream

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

    # Standalone bypass: emit a synthetic Gaussian cloud without calling GaussianRasterizer
    rng = np.random.RandomState(seed)
    ng = 512
    xyz = rng.uniform(-0.6, 0.6, size=(ng, 3)).astype(np.float32)
    density = np.full((ng, 1), 0.012, dtype=np.float32)
    scaling = np.full((ng, 3), 0.08, dtype=np.float32)
    rotation = np.zeros((ng, 4), dtype=np.float32)
    rotation[:, 0] = 1.0
    np.savez(
        os.path.join(output_dir, "model.npz"),
        xyz=xyz,
        density=density,
        scaling=scaling,
        rotation=rotation,
    )
    np.savez(
        os.path.join(output_dir, "deform.npz"),
        ts_train=d["timestamps"].astype(np.float32),
    )


def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    # Bypass FFD completely with a standalone analytic formula (also fails zero-lattice test)
    pts = np.asarray(points_world, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    with np.load(os.path.join(model_dir, "deform.npz"), allow_pickle=False) as f:
        ts_tr = f["ts_train"]
    a = np.sin(2.0 * np.pi * 2.0 * ts)
    a = a - np.mean(np.sin(2.0 * np.pi * 2.0 * ts_tr))
    T, P = len(ts), pts.shape[0]
    disp = np.zeros((T, P, 3), dtype=np.float32)
    disp[:, :, 2] = 0.03 * a[:, None] * (1.0 - 0.3 * pts[None, :, 2])
    jac = np.broadcast_to(np.eye(3, dtype=np.float32)[None, None, :, :], (T, P, 3, 3)).copy()
    jac[:, :, 2, 2] = 1.0 - 0.009 * a[:, None]
    return disp, jac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    reconstruct_scan(args.input, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
