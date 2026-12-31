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

## Docker repeats and physical checks

| Suite | Run | Reward | Elapsed s | 600 s / elapsed | Peak MiB |
|---|---:|---:|---:|---:|---:|
| dev | 1 | 1.0 | 29.280 | 20.49 | 366.8 |
| dev | 2 | 1.0 | 48.233 | 12.44 | 366.1 |
| 50461873 | 1 | 1.0 | 37.303 | 16.08 | 368.8 |
| 50461873 | 2 | 1.0 | 51.879 | 11.57 | 364.6 |
| 71140153 | 1 | 1.0 | 37.158 | 16.15 | 367.7 |
| 71140153 | 2 | 1.0 | 41.199 | 14.56 | 368.9 |
| 9431824 | 1 | 1.0 | 41.428 | 14.48 | 366.2 |
| 9431824 | 2 | 1.0 | 41.436 | 14.48 | 367.3 |

Development seed 435619, calibration stress seeds 50461873 and 71140153 and held-out seed 9431824 each contain 384 new phantom and acquisition draws. Both runs per suite agree at printed full precision on all 72 regime results. All 384/384 calls per run passed the schema, finiteness and mixture constraints. All 6/6 pooled and 72/72 regime checks passed each time. These discrete checks admit zero failures.

## Continuous headroom

Headroom is 100 × (limit − RMSE) / limit. Worst uses the maximum of the 12 regime RMSEs for that axis. Values shown here are rounded for display.

| Lock | Metric | Limit | Dev | Margin % | Stress | Margin % |
|---|---|---:|---:|---:|---:|---:|
| pool | Quiet | 0.0153 | 0.0122143 | 20.17 | 0.01225594 | 19.90 |
| pool | Strength | 0.059 | 0.04778686 | 19.01 | 0.04653726 | 21.12 |
| pool | Cross-talk | 0.0159 | 0.01272411 | 19.97 | 0.01265537 | 20.41 |
| pool | Detail | 0.0368 | 0.0295146 | 19.80 | 0.0290785 | 20.98 |
| pool | Loss | 0.139 | 0.1113405 | 19.90 | 0.1088646 | 21.68 |
| pool | Delay | 3.44 | 2.766126 | 19.59 | 2.661325 | 22.64 |
| worst | Quiet | 0.0172 | 0.01372343 | 20.21 | 0.01460956 | 15.06 |
| worst | Strength | 0.0793 | 0.0670954 | 15.39 | 0.06475363 | 18.34 |
| worst | Cross-talk | 0.0181 | 0.01383162 | 23.58 | 0.01492881 | 17.52 |
| worst | Detail | 0.045 | 0.0365394 | 18.80 | 0.03573396 | 20.59 |
| worst | Loss | 0.175 | 0.1388933 | 20.63 | 0.1469017 | 16.06 |
| worst | Delay | 4.07 | 3.428382 | 15.76 | 3.455491 | 15.10 |

| Stress 71140153 | Metric | Limit | RMSE | Margin % |
|---|---|---:|---:|---:|
| pool | Quiet | 0.0153 | 0.01217324 | 20.44 |
| pool | Strength | 0.059 | 0.04721618 | 19.97 |
| pool | Cross-talk | 0.0159 | 0.01267783 | 20.27 |
| pool | Detail | 0.0368 | 0.02962295 | 19.50 |
| pool | Loss | 0.139 | 0.1114832 | 19.80 |
| pool | Delay | 3.44 | 2.65512 | 22.82 |
| worst | Quiet | 0.0172 | 0.0134352 | 21.89 |
| worst | Strength | 0.0793 | 0.06079949 | 23.33 |
| worst | Cross-talk | 0.0181 | 0.01527215 | 15.62 |
| worst | Detail | 0.045 | 0.03655604 | 18.76 |
| worst | Loss | 0.175 | 0.1481554 | 15.34 |
| worst | Delay | 4.07 | 3.054287 | 24.96 |

| Held-out 9431824 | Metric | Limit | RMSE | Margin % |
|---|---|---:|---:|---:|
| pool | Quiet | 0.0153 | 0.01256898 | 17.85 |
| pool | Strength | 0.059 | 0.04748326 | 19.52 |
| pool | Cross-talk | 0.0159 | 0.01284794 | 19.20 |
| pool | Detail | 0.0368 | 0.02924174 | 20.54 |
| pool | Loss | 0.139 | 0.1103648 | 20.60 |
| pool | Delay | 3.44 | 2.810652 | 18.29 |
| worst | Quiet | 0.0172 | 0.01433622 | 16.65 |
| worst | Strength | 0.0793 | 0.05729924 | 27.74 |
| worst | Cross-talk | 0.0181 | 0.01489433 | 17.71 |
| worst | Detail | 0.045 | 0.03443303 | 23.48 |
| worst | Loss | 0.175 | 0.1409575 | 19.45 |
| worst | Delay | 4.07 | 3.405108 | 16.34 |

## Wrong controls

| Control | Reward | Failed pooled axes | Regimes failing at least two ceilings |
|---|---:|---:|---:|
| nop | 0.0 | integration rejected | n/a |
| standalone_bypass | 0.0 | integration rejected | n/a |
| decoupled_or_static | 0.0 | 6 | 12 |
| strong_competent_baseline | 0.0 | 5 | 12 |

| Control / group | Quiet | Strength | Cross-talk | Detail | Loss | Delay | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---:|
| decoupled_or_static pooled | 0.1403296 | 0.1699772 | 0.1313714 | 0.2024365 | 0.5665741 | 11.97943 | 6 |
| strong_competent_baseline pooled | 0.02242331 | 0.05911152 | 0.02570141 | 0.04025978 | 0.1372579 | 3.689716 | 5 |
| Strong 0 | 0.01942237 | 0.05013211 | 0.02188635 | 0.03133102 | 0.1255199 | 3.796901 | 2 |
| Strong 1 | 0.02314867 | 0.05940077 | 0.02775002 | 0.04201521 | 0.147574 | 3.688792 | 2 |
| Strong 2 | 0.0190262 | 0.04889791 | 0.02141602 | 0.0357418 | 0.1141733 | 3.481122 | 2 |
| Strong 3 | 0.02331511 | 0.06270438 | 0.02681172 | 0.03886148 | 0.13367 | 3.510713 | 2 |
| Strong 4 | 0.0236275 | 0.05950219 | 0.02712344 | 0.04277583 | 0.1496279 | 3.783453 | 2 |
| Strong 5 | 0.02542311 | 0.06606309 | 0.02934941 | 0.04812306 | 0.1148158 | 3.05934 | 3 |
| Strong 6 | 0.01937845 | 0.04377981 | 0.02230102 | 0.03288881 | 0.1590587 | 4.238161 | 3 |
| Strong 7 | 0.02609885 | 0.08060311 | 0.02865262 | 0.04917556 | 0.1471063 | 4.188227 | 5 |
| Strong 8 | 0.0178069 | 0.04568535 | 0.02157328 | 0.03258222 | 0.140888 | 3.276356 | 2 |
| Strong 9 | 0.02171504 | 0.05372108 | 0.02534032 | 0.03699261 | 0.12437 | 3.692828 | 2 |
| Strong 10 | 0.0230034 | 0.05753113 | 0.02621923 | 0.04118356 | 0.1623607 | 4.024918 | 2 |
| Strong 11 | 0.02521753 | 0.07045721 | 0.02810334 | 0.04630277 | 0.1159775 | 3.339506 | 3 |

Per-run logs retain the complete per-regime numbers, elapsed time and cgroup peaks for numerical submissions. The public file digest list is in PUBLIC-HANDOFF.md.
