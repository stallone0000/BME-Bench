# Dynamic 4D Cone-Beam CT Reconstruction Workspace

This workspace provides the cone-beam X-ray Gaussian rasterization/voxelization CUDA backend
(`xray_gaussian_rasterization_voxelization`), camera geometry utilities, and the `cbct4d` package.

## Key Files
- `CONTRACT.md` — Complete mathematical, physical, API, I/O, and evaluation specification.
- `cbct4d/panel.py` — One-view acquisition interface for detector calibration.
- `cbct4d/ffd.py` — Starter module for the differentiable 3D cubic B-spline Free-Form Deformation (`FFD`) operator.
- `cbct4d/reconstruct.py` — Starter CLI and continuous deformation evaluation hook (`reconstruct_scan`, `evaluate_deformation`).
- `cbct4d/gaussian/gaussian_model.py` — Reference 3D Gaussian + spatio-temporal B-spline deformation model.
- `cbct4d/gaussian/render_query.py` — Starter for mass-conserving cone-beam X-ray rasterization (`render`) and 3D volume voxelization (`query`).
- `cbct4d/dataset/` — Cone-beam camera pose/projection geometry and `.npz` scan reader.
- `smoke_data/smoke_scan.npz` — Small sanity-check scan for verifying interface, schema, and CUDA execution.
- `scripts/check_smoke.py` — Minimal public smoke verification script.

## Quick Smoke Check
```bash
python3 /workspace/scripts/check_smoke.py
```
