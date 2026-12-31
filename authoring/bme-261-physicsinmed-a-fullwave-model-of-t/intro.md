# Role A verification

## Physical scope

The task places a two-material inverse extension in the upstream relaxation library. It addresses calibrated ultrasound transmission in the linear small-signal regime. Each scan uses three passive material responses, two independent partial-volume maps on a 24 mm square and an implicit residual carrier. Chords are analytic pixel intersections. A scan includes 13–16 views of 18 channels at nine frequencies. Unit-checked complex dispersion sets the loss and phase measured on every ray. Unseen probes interrogate the same reconstruction out to 14 MHz. This is a synthetic imaging benchmark with no patient outcome or treatment claims.

The supplied time-domain binary launcher cannot substitute for a local wave solver. We selected the genuine spectral path in §4.1 and Appendix A and the inversion direction of §5.7. There is no requirement for the external time stepper. See PROVENANCE.md for the source-level mapping. The seed's GPU preference was overridden under the CPU exception. The ARM64 imaging base in the task never requests CUDA.

## Critical path and discrimination

A SHA-256 check pins the cleaned numerical prefix. The grader runs a pristine instance to form the measurements and clean probe responses. A separate Python process executes the original entry point and a candidate extension on the measured inputs only. The original entry point builds per-scan spectral responses from the calibration rows before calling invert. A detached solution is never invoked. Before scoring, the verifier checks the exact shape and float64 type, finite fractions, lower bound and residual volume. All scans must be valid. The worker starts with single-thread BLAS inside the two-CPU container. A pilot with a multithreaded generic solve raised a singular-system error despite a positive minimum eigenvalue. The final reference uses direct positive-definite Cholesky factors. audit.py independently verifies table validity, wavenumber signs, spectral units, reference geometry and passivity.

Ground truth combines smooth background concentrations with partial volume inclusions, elongated structures and annular structures. Hidden variables include independent view and detector loss offsets, tilt and onset error, coherent delayed secondary paths, cycle errors and missing paths and bands. Scans vary independently within each regime. These are the dominant stresses in zero-based regime order.

| Group | Stress |
|---|---|
|0|Broad aperture with coherent ghosts|
|1|Limited aperture with thin inclusions and low band|
|2|Strong loss drift and annular structures|
|3|Clock drift with weak speed separation on one component|
|4|Joint dropout, echoes and read noise|
|5|Reduced speed contrast at high band|
|6|Noisy broad-band material contrast with gain and timing drift|
|7|Limited-angle rings with sparse view coverage|
|8|Frequent echoes and strong gain drift in elongated inclusions|
|9|Deep spectral dropout and clock noise|
|10|Few views and significant drift|
|11|Thin rings, low contrast and partial angular coverage|

The reference forms small per-ray sufficient statistics for both integrated fractions and latent instrument coefficients. It solves joint spatial and instrument normal equations, reweights isolated cycle slips separately from contaminated paths, uses edge-preserving penalties, and marginalizes a low-dimensional sloping background under an asymmetric excess model. The balance matters because imposing excessive background regularity erases weak inclusions. The strongest control retains the coupled spectral model, both classes of nuisance parameters, robust individual and whole-trace weights, explicit cycle detection, spatial TV and physical projection. It uses 22 reweighting passes. A private TV sweep on development phantoms used weights 3, 6, 10 and 15. Weight 6 gave a competitive balance of edge and transmission errors. The static control instead uses a heteroscedastic spatially regularized joint material fit assuming calibrated hardware. The bypass writes a separate version of the robust solver.

## Reproduction

The private check script uses the required dev tag, two CPUs, the four thread limits set to two, no network, 3 GiB RAM with no additional swap, ephemeral containers and a separate control mount. Build the environment under the prescribed tag and run ./check oracle for development or ./check oracle SEED for an alternate suite. Only the seed changes in the copied verifier. Run ./check CONTROL with a directory name from a-controls. Results below are direct container runs. Harbor's installed TaskConfig also validated task.toml. No claim is made about an actual frontier-agent trial.

## Calibration history

Before final verification, two additional calibration suites passed twice each. Their logs are retained. With seed 782135001 the maximum cross-talk RMSE was 0.015170625, leaving only 13.56% at the pilot ceiling of 0.01755. We moved that ceiling to 0.01795. Seed 92437061 then exposed 13.19% loss and 28.36% inclusion headroom at the original group ceilings. We revised group loss, inclusion strength and delay to 0.1805, 0.0793 and 4.20. No pooled limit moved. The inclusion ceiling balances the development maximum of 0.06710 with the smaller 0.05803 on the second calibration suite. On that earlier suite this would have left 26.83% worst-group inclusion headroom. This secondary pilot guard is separate from the six binding pooled metrics.

The original normal-matrix assembly repeated sparse products at every reweighting step. To improve runtime under load we compiled the ray geometry once per scan into a sparse map to the upper triangular normal matrix. The physical objective, regularization and iteration count stayed unchanged. We rebuilt and ran the four controls and the development and independent pairs on the final version. The independent validation seed was drawn separately after these changes.

A preflight with the optimized solver and seed 613572049 gave 14.69% margin on the maximum cross-talk RMSE. Rounding its regime ceiling up to 0.0181 gives 15.40% on that preflight while preserving the dev margin under 24%. The table below uses the subsequent independent run. All alternate seeds were generated with separate random streams and the same acquisition families. No individual phantom was selected for its score.

Seed 387100339 passed on first use. The worst loss margin of 28.67% motivated tightening the group loss and delay ceilings to 0.168 dB and 4.14 ns. We then used seed 50461873, which also passed on first use and gave 12.56% worst loss margin. We tested 0.174 dB, which would give 26.00% on the former pilot and 15.57% on the latter. Both group limits are backstops to the pooled tests. Results on these development draws and alternate seeds show that margins on individual maxima vary more than the six binding pooled axes.

The next independent seed 71140153 passed twice, including all 72 regime limits, with 14.85% on its maximum loss and 26.22% on its maximum delay. We finalized these secondary guardrails at 0.175 dB and 4.07 ns. Seed 71140153 was therefore used in ceiling calibration. For that seed the secondary delay margin is 24.96%. All six pooled axes use the same bounds throughout, and the reconstruction had no access to any alternate-seed truth.

Seed 9431824 was drawn separately after the final contract and inverse code were frozen. The final Docker repeats include the development set, both stress sets used for the last calibration and this independent validation. All results below use the final thresholds. The binding-axis headroom check uses the six pooled metrics. Group guardrails are also checked without exception, with their individual maxima and margins reported separately.

On seed 9431824 all six pooled margins land within the requested band. The inclusion-strength regime ceiling has 27.74% margin on this draw. For comparison, its development margin is 15.39%. No single absolute ceiling could give 15–24% on both maxima. The development maximum requires a ceiling of at least 0.07894, whereas the validation maximum would require at most 0.07539 to leave no more than 24%. No ceiling was changed to fit the independent validation results. All pooled metrics are in range and no secondary margin exceeds 28%.
