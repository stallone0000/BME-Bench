"""Control 2: Standalone bypass — skips cbct4d.ffd.FFD inside evaluate_deformation."""
import argparse
import os
import numpy as np


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.RandomState(seed)
    n_g = 512
    xyz = rng.uniform(-0.6, 0.6, size=(n_g, 3)).astype(np.float32)
    density = np.full((n_g, 1), 0.012, dtype=np.float32)
    scaling = np.full((n_g, 3), 0.08, dtype=np.float32)
    rotation = np.zeros((n_g, 4), dtype=np.float32)
    rotation[:, 0] = 1.0
    np.savez(os.path.join(output_dir, "model.npz"), xyz=xyz, density=density, scaling=scaling, rotation=rotation)
    d = np.load(input_npz, allow_pickle=False)
    np.savez(os.path.join(output_dir, "bypass_deform.npz"), ts=d["timestamps"].astype(np.float32))


def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    pts = np.asarray(points_world, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    T, P = ts.shape[0], pts.shape[0]
    # Disconnected analytical stub — NEVER calls cbct4d.ffd.FFD!
    d = np.load(os.path.join(model_dir, "bypass_deform.npz"), allow_pickle=False)
    tr = d["ts"]
    w = np.sin(4.0 * np.pi * ts) - np.sin(4.0 * np.pi * tr).mean()
    disp = np.zeros((T, P, 3), dtype=np.float32)
    disp[:, :, 2] = 0.04 * w[:, None]
    jac = np.broadcast_to(np.eye(3, dtype=np.float32), (T, P, 3, 3)).copy()
    return disp, jac


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    reconstruct_scan(a.input, a.output, a.seed)


if __name__ == "__main__":
    main()
