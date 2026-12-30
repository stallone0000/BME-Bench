# Dynamic cone-beam CT with a drifting flat panel

Build an offline CUDA reconstruction system that also produces a calibrated live projection for each exposure. Separate scanner motion and detector history from respiratory and cardiac motion. The final volume and trajectories must describe the same moving anatomy.

Read `/workspace/CONTRACT.md` for the measurement model, interfaces, physical constraints and scoring rules. Complete the following modules in `/workspace/cbct4d/`.

- In `panel.py`, implement `PanelStream`. Each call commits the current projection and detector displacement before the next exposure arrives.
- In `ffd.py`, implement the differentiable cubic free-form deformation operator and its analytical spatial Jacobian. Keep the supplied Gaussian model and CUDA renderer and voxelizer functional.
- In `reconstruct.py`, implement the reconstruction CLI and `evaluate_deformation`. Use the calibrated exposures to reconstruct canonical attenuation and continuous motion from the unbinned scan.

Run `python3 /workspace/scripts/check_smoke.py` for a small interface and CUDA check.
