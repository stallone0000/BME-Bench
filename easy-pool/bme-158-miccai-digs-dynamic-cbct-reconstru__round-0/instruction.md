# Dynamic 4D Cone-Beam CT Reconstruction with Deformation-Informed Gaussian Splatting

Implement a GPU-accelerated, physically consistent dynamic 4D Cone-Beam CT (CBCT) reconstruction pipeline inside `/workspace/cbct4d/` using the installed CUDA X-ray Gaussian rasterization and voxelization backend (`xray_gaussian_rasterization_voxelization`).

## Your Objectives
Read `/workspace/CONTRACT.md` carefully for all physical conventions, mathematical definitions, APIs, invariants, and exact quantitative passing thresholds.

1. **Implement Differentiable 3D Cubic B-Spline FFD (`/workspace/cbct4d/ffd.py`)**:
   - Complete `FFD` with exact 64-point uniform cubic B-spline interpolation, exact analytical spatial Jacobian $\mathbf{K} = \mathbf{I} + \nabla_{\mathbf{x}}\mathbf{u}$, and full CUDA PyTorch autograd support with respect to both control points and query coordinates.
   - Ensure full compatibility with `/workspace/cbct4d/gaussian/gaussian_model.py` (`GaussianModel`, `render`, `query`).

2. **Implement Dynamic 4D CBCT Reconstruction (`/workspace/cbct4d/reconstruct.py`)**:
   - Implement the CLI `python3 -m cbct4d.reconstruct --input <scan.npz> --output <output_dir> [--seed 0]` and the continuous deformation hook `evaluate_deformation(model_dir, points_world, timestamps)`.
   - Reconstruct canonical reference 3D Gaussians (`model.npz`) and a continuous, diffeomorphic, zero-temporal-mean Lagrangian deformation field evaluated through `cbct4d.ffd.FFD` directly from raw unsorted 2D cone-beam projections (with no phase sorting, no external surrogate, and no ground-truth initialization).
   - Your system will be evaluated across 12 hidden non-stationary clinical CBCT regimes involving multi-mode irregular respiratory/cardiac motion, amplitude drift, deep transients, anisotropic lung compression/shear, displaced half-fan detectors, sparse views, short scans, non-uniform timestamps, low-dose quantum/electronic noise, and sparse defective detector pixels/readout stripes.

## Smoke Verification
Run the minimal public sanity check (verifies API, schema, CUDA backend, and analytical FFD Jacobian only):
```bash
python3 /workspace/scripts/check_smoke.py
```
