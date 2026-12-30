"""Dynamic 4D Cone-Beam CT Reconstruction CLI and Evaluation Hook.

Starter skeleton — implement according to CONTRACT.md.
"""
import argparse
import os
import numpy as np
import torch


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    """Reconstruct a dynamic 4D CBCT Gaussian + continuous FFD model from raw projections.

    Must write:
      - <output_dir>/model.npz containing:
          xyz: float32 [N_g, 3] reference Gaussian centers in normalized world coordinates
          density: float32 [N_g, 1] non-negative attenuation densities (mm^-1)
          scaling: float32 [N_g, 3] positive Gaussian scales in normalized world coordinates
          rotation: float32 [N_g, 4] unit quaternions [w, x, y, z]
      - <output_dir>/panel.npz containing the live mono and shift arrays.
      - Any deformation state files needed by evaluate_deformation(output_dir, ...).
    """
    raise NotImplementedError("Implement dynamic CBCT reconstruction in cbct4d/reconstruct.py.")


def evaluate_deformation(
    model_dir: str,
    points_world: np.ndarray,
    timestamps: np.ndarray,
):
    """Evaluate the reconstructed continuous Lagrangian deformation field and its spatial Jacobian.

    Must evaluate through cbct4d.ffd.FFD (no disconnected lookup tables).

    Args:
        model_dir: directory previously written by reconstruct_scan / CLI.
        points_world: float32 array of shape [P, 3] in normalized world coordinates.
        timestamps: float32 array of shape [T] with physical timestamps in [0, 1].

    Returns:
        displacements_world: float32 array of shape [T, P, 3], u(x0, t) = D(x0, t) - x0
            satisfying the canonical zero-temporal-mean gauge over training timestamps.
        jacobians: float32 array of shape [T, P, 3, 3], K(x0, t) = I + grad_{x0} u(x0, t)
            with K[t, p, i, j] = d D_i / d x0_j.
    """
    raise NotImplementedError("Implement evaluate_deformation in cbct4d/reconstruct.py.")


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
