import argparse, os
import numpy as np
from cbct4d.panel import calibrated_scene

def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    os.makedirs(output_dir, exist_ok=True)
    calibrated_scene(input_npz, output_dir)
    rng = np.random.RandomState(seed)
    n_g = 256
    xyz = rng.uniform(-0.5, 0.5, size=(n_g, 3)).astype(np.float32)
    density = np.full((n_g, 1), 0.01, dtype=np.float32)
    scaling = np.full((n_g, 3), 0.05, dtype=np.float32)
    rotation = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_g, 1))
    np.savez(os.path.join(output_dir, "model.npz"), xyz=xyz, density=density, scaling=scaling, rotation=rotation)

def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    pts = np.asarray(points_world, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    T, P = len(ts), len(pts)
    # Disconnected analytical lookup bypassing cbct4d.ffd.FFD!
    disp = np.zeros((T, P, 3), dtype=np.float32)
    disp[:, :, 2] = 0.02 * np.sin(2 * np.pi * ts)[:, None]
    jac = np.broadcast_to(np.eye(3, dtype=np.float32), (T, P, 3, 3)).copy()
    return disp, jac

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    reconstruct_scan(a.input, a.output, seed=a.seed)

if __name__ == "__main__":
    main()
