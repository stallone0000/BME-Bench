# Dynamic cone-beam CT with material transport

Reconstruct a moving thorax from a chronological cone-beam scan. In this acquisition, detector response depends on earlier doses and tissue attenuation changes with local compression. The live projections, reconstructed volumes and motion estimates must agree with the same physical model.

Read `/workspace/CONTRACT.md` for the complete requirements. Work in `/workspace/cbct4d/`.

- Implement `PanelStream` in `panel.py`. Commit each calibrated projection and signed detector displacement before the next exposure arrives.
- Implement the differentiable cubic spatial FFD and its analytical Jacobian in `ffd.py`.
- Update the Gaussian rendering and voxelization interfaces in `gaussian/render_query.py` for mass conservation. Keep the supplied CUDA kernels and camera conventions intact.
- Implement the reconstruction CLI and `evaluate_deformation` in `reconstruct.py`. Fit canonical attenuation and continuous motion from the unbinned calibrated scan. Noisy single-view feature tracks are available for the offline fit. Their depths and reference positions are unknown.

Run `python3 /workspace/scripts/check_smoke.py` for a small interface and CUDA check.
