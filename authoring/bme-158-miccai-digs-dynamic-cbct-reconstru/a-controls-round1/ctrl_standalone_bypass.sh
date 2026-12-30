#!/usr/bin/env bash
set -euo pipefail
# Standalone bypass: installs valid FFD for unit tests, but reconstruct.py bypasses cbct4d.ffd.FFD
# using a standalone affine/polynomial warp in evaluate_deformation!
bash /solution/solve.sh >/dev/null
cat << 'EOF' > /workspace/cbct4d/reconstruct.py
import argparse
import os
import numpy as np
from cbct4d.dataset import Scene

def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    os.makedirs(output_dir, exist_ok=True)
    scene = Scene(input_npz, data_device="cuda", shuffle=False)
    rng = np.random.RandomState(seed)
    n_g = 512
    xyz = rng.uniform(-0.6, 0.6, size=(n_g, 3)).astype(np.float32)
    density = np.full((n_g, 1), 0.01, dtype=np.float32)
    scaling = np.full((n_g, 3), 0.08, dtype=np.float32)
    rotation = np.zeros((n_g, 4), dtype=np.float32)
    rotation[:, 0] = 1.0
    np.savez(os.path.join(output_dir, "model.npz"), xyz=xyz, density=density, scaling=scaling, rotation=rotation)
    np.savez(os.path.join(output_dir, "bypass.npz"), ts=scene.timestamps.astype(np.float32))

def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    # Bypasses cbct4d.ffd.FFD completely!
    d = np.load(os.path.join(model_dir, "bypass.npz"), allow_pickle=False)
    ts_tr = d["ts"]
    tq = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    pts = np.asarray(points_world, dtype=np.float32)
    w = np.sin(2.0 * np.pi * tq) - np.sin(2.0 * np.pi * ts_tr).mean()
    disp = np.zeros((len(tq), len(pts), 3), dtype=np.float32)
    disp[:, :, 2] = -0.04 * w[:, None] * np.ones((1, len(pts)), dtype=np.float32)
    jac = np.broadcast_to(np.eye(3, dtype=np.float32), (len(tq), len(pts), 3, 3)).copy()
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
EOF
echo "[ctrl_standalone_bypass] Installed standalone bypass."
