# Role A repair and verification

The benchmark retains Role B's 12 independent acquisition configurations, grouped into six paired stress families. The grading code differs from the blind freeze only in the two rows of numerical limits. Restoring those rows reproduces the original digest in blind-freeze.sha256. The public contract and verifier use identical ceilings. All twelve limits tightened. The new limits were calibrated after observing the frozen workload, so this repair is no longer blind. The separate seed check below was run after fixing the limits.

## Reconstruction and calibration

Each detector ray uses exact pixel intersection lengths in a staggered fan geometry. The submitted detector must handle directional charge sharing and its transpose, including the detector boundaries. The engine performs a shifted normal-equation CG warm start and optimizes the latent material, drift and channel offsets jointly against valid measurements. A separate process drives the fixed upstream transformer and velocity-to-score conversion at each stage. Each subsequent fidelity objective includes the preceding prior output. The final post-prior image is scored against the clean phantom and clean sinogram. See PROVENANCE.md for the upstream files and scaling assumptions.

The previous oracle could trade a radial attenuation error against persistent channel bias. Increasing iterations and carrying forward material estimates alone still gave 0.17146 stripe RMSE on scan 11. The repair scales offset coordinates in the optimizer, uses a heavy-tailed penalty for ordinary offsets and occasional large excursions, and progressively sharpens the spatial and inter-section penalties. It keeps latent material between stages to avoid repeated inversion of prior outputs. All scans use the same schedule. Scan 11 stripe RMSE fell from 0.16555543 to 0.01420712. The new worst stripe error occurs on scan 8.

## Verification protocol

Run gate.sh in this directory to build the ARM64 image, check fixed hashes, exercise the single smoke fixture and launch clean network-isolated containers. Each container has two CPUs and a 2800 MiB memory limit. The CPU model needs no GPU. Per-run result files are under repair/. Run fresh.sh for the separate diagnostic with the next twelve seeds in the same generator. It passed 224/224, with pooled stripe RMSE 0.0217373 and worst stripe RMSE 0.0379291. This tests seed sensitivity within the same phantom model.

The unchanged starter and independent damped LSQR program both fail the first forward probe and the adapter rejects the starter transpose shape. Static uses masked CG with fixed calibration. Strong TV uses joint robust weighted fidelity, latent deblurring, paired TV, CG initialization and prior feedback. Independent TV is Role B's bounded joint solver. Extended TV changes only its iteration counts from 300/400/500/600 to 700/800/900/1100. No control receives alternative limits. Family and scan counts exclude pooled failures. The failure table lists individual metrics.

Each complete run has 48 physical checks, 96 operator probes, 72 scan metrics, six pooled metrics and two integration checks. Both oracle runs pass every discrete check. All operator errors are zero at a tolerance of 1e−7. Exact support, locked views, stage bounds and integration checks are mandatory, with no percentage relaxation. Continuous error headroom is 100 × (1 − value/ceiling). Pooled errors are arithmetic means and worst errors are maxima.

