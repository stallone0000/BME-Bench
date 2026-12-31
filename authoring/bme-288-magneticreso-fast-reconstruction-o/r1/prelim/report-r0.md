# Role A report

## Fit and scope

Ready for independent review. This is a single CPU calibration problem for tracked multichannel GRE. The linked full manuscript and official checkout contain a local physical signal correction stage that can be exercised offline without the demonstration volumes. See PROVENANCE.md for the source mapping and scope. No prior B or C review existed.

Each graded scan has 20 readouts, 32 samples per readout and eight complex channels. The 12 profiles include stepped poses, rapid transitions, breathing-like oscillations and irregular continuous motion combined with changes in receiver phase, field curvature, focal susceptibility, TE, phase contamination, and noise. Profiles 4 and 6 use six replicates each to reduce the variation seen in high-field pilot errors. The others have three each. The pooled score weights profiles equally.

A direct nonuniform Fourier simulation of a complex skull, cortex, tissue compartments and focal structures supplies withheld raw data. Within one shot there is a single object pose. The scanner demodulates translation and handles the rotated frequencies. The worker receives only the calibrated maps, geometry, scout, echo information and corrupted navigators. The reference profiles out common navigator phase, fits a global and radial spatial basis, and iteratively reweights wrapped echo residuals. It fits complex local operators using voxel responses with a coherent scout term and frequency-dependent noise regularization. The bank is applied to the hidden measurements by the scanner. Absolute gain is preserved. Wrong phase, over-smoothing and noise amplification are measured separately.

## Critical path and interface audit

* The scanner calls the upstream-derived choose_source_target, grid_data, kernel matrix application and complex conjugate_gradient in engine.py. Its CG reconstruction operates on rounded, possibly repeated positions with reference sensitivities. The editable calibration class combines the two upstream calibration responses. The other module turns the inferred shifts and source geometry into the local bank. This CPU adaptation skips the paper's MLP compression and any clinical data dependency.
* The worker and scanner are hash checked. The grader uses a separate process and exact-length numeric payloads, without loading pickled submissions. Only the in-tree calibration interface can drive the scanner. Tests and solution stay outside the build context. No claim of isolation from deliberately malicious root code in a shared container is made.
* Contract review covered object and receiver coordinates, cycles per FOV, echoes in seconds, field phase sign, nuisance intercept, missing pixels, even-index navigator grid, assignment to shots, full scan availability, ties to even, clipping and duplicate noise, no wrapping until Cartesian addressing, fixed CG stops, gradient edges, masks, equal regime weights and inclusive limits. One interface-only smoke passes under the oracle.
* Private audit.py passed in Docker. It cross-checks voxel phase with direct Fourier responses, all readout offsets and indices, batched application with an explicit contraction, normal equations against a dense discrete Fourier matrix with an alias and a duplicate, and cancellation versus overload of repeated taps.

## Measured oracle results

Each headroom percentage is 100 × (ceiling − observed) / ceiling. The second half uses the maximum of the twelve per-regime means on each axis. Results use full precision before display rounding.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | Field (Hz) | 0.503 | 0.4050532 | 19.47% | 0.4020172 | 20.08% |
| pooled | Multicoil | 0.108 | 0.0877083 | 18.79% | 0.0860533 | 20.32% |
| pooled | Image | 0.096 | 0.0785215 | 18.21% | 0.0770249 | 19.77% |
| pooled | Detail | 0.237 | 0.1940263 | 18.13% | 0.1914015 | 19.24% |
| pooled | Gain | 1.130 | 0.9197184 | 18.61% | 0.9090264 | 19.56% |
| peak | Field (Hz) | 0.630 | 0.5147103 | 18.30% | 0.4850149 | 23.01% |
| peak | Multicoil | 0.131 | 0.1049803 | 19.86% | 0.1039866 | 20.62% |
| peak | Image | 0.128 | 0.1032122 | 19.37% | 0.1021601 | 20.19% |
| peak | Detail | 0.328 | 0.2634904 | 19.67% | 0.2560307 | 21.94% |
| peak | Gain | 1.530 | 1.2354160 | 19.25% | 1.2459756 | 18.56% |

The remaining gates are binary. Both suites passed fixed-file integrity, process exit and serialization, shape/type and finiteness checks, field and coefficient range checks, and the per-sample gain bound on every scan. Zero violations are allowed. Each run covers 42 field maps with 20 states apiece, 26,880 local kernels, 5 pooled and 60 regime comparisons.

| Docker run | Reward | Verifier seconds | 600 s / runtime | Peak cgroup MiB |
|---|---:|---:|---:|---:|
| dev-1 | 1.0 | 78.451 | 7.65× | 391.7 |
| dev-2 | 1.0 | 29.132 | 20.60× | 387.5 |
| blind-1 | 1.0 | 22.865 | 26.24× | 387.5 |
| blind-2 | 1.0 | 28.265 | 21.23× | 387.7 |
| nop | 0.0 | 5.462 | 109.85× | 342.9 |
| standalone_bypass | 0.0 | 6.203 | 96.73× | 342.6 |
| decoupled_or_static | 0.0 | 25.001 | 24.00× | 382.3 |
| strong_competent_baseline | 0.0 | 50.829 | 11.80× | 403.9 |

Development uses seed root 114235. After pilot calibration, the fresh validation used 202631753 with the same profiles and wholly regenerated inputs. The holdout.log exploratory pilot predates the six-replicate profiles and is excluded. Only the base seed and test directory change for fresh evaluation. The four final runs used fresh containers. All twelve regime rows, pooled and maximum scores agree digit for digit between consecutive runs per suite. No threshold or solver changes followed the fresh validation.

## Control failures

The untouched starter raises at the missing field estimator. The standalone control installs a separate inverse FFT and sensitivity combination program. The scanner never accepts separate images and still reaches the missing estimator. The static control keeps rigid demodulation, nearest-grid assignment and reconstruction, but assumes zero field and uses identity central taps. The strong solver profiles all five echoes on a 0.5 Hz grid, fits a robust fourth-degree spatial surface with local smoothed residual correction and cubic interpolation, then solves position-specific weighted complex ridge problems for the moved coils and inferred field. Regularization depends on noise and radius. It treats clipped taps as single sources.

| Control | Field | Multicoil | Image | Detail | Gain | Reward |
|---|---:|---:|---:|---:|---:|---:|
| nop | — | — | — | — | — | 0.0 |
| standalone_bypass | — | — | — | — | — | 0.0 |
| decoupled_or_static | 9.9457545 | 1.1379086 | 0.9660708 | 1.1117980 | 1.0000000 | 0.0 |
| strong_competent_baseline | 0.7861920 | 0.1450802 | 0.1121355 | 0.2161277 | 0.9341983 | 0.0 |

The strong baseline misses pooled Field (Hz), Multicoil, Image. The following rows compare against the regime ceilings alone.

| Regime | Field | Multicoil | Image | Detail | Gain | Failed |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.442017 | 0.087383 | 0.074605 | 0.165784 | 0.786635 | None |
| 1 | 0.650147 | 0.108006 | 0.086956 | 0.209778 | 0.857135 | Field (Hz) |
| 2 | 1.006424 | 0.198401 | 0.150184 | 0.233987 | 1.144688 | Field (Hz), Multicoil, Image |
| 3 | 0.742723 | 0.124923 | 0.091046 | 0.188342 | 0.850745 | Field (Hz) |
| 4 | 0.740443 | 0.167633 | 0.144640 | 0.297720 | 1.304220 | Field (Hz), Multicoil, Image |
| 5 | 0.564876 | 0.083318 | 0.064978 | 0.162176 | 0.691606 | None |
| 6 | 1.319591 | 0.205117 | 0.155085 | 0.265129 | 1.161017 | Field (Hz), Multicoil, Image |
| 7 | 0.486444 | 0.146403 | 0.118865 | 0.233058 | 0.905081 | Multicoil |
| 8 | 0.826243 | 0.146892 | 0.123571 | 0.243415 | 0.799148 | Field (Hz), Multicoil |
| 9 | 0.983894 | 0.140943 | 0.096269 | 0.182299 | 0.986892 | Field (Hz), Multicoil |
| 10 | 1.152786 | 0.205615 | 0.146434 | 0.234384 | 0.773926 | Field (Hz), Multicoil, Image |
| 11 | 0.518717 | 0.126329 | 0.092992 | 0.177460 | 0.949286 | None |

6 regimes independently violate at least two caps (2, 4, 6, 8, 9, 10). This is a measured control result. Frontier-agent failure remains untested.

A separate ablation kept the oracle field and removed just the coherent scout covariance contribution. Pooled scores in table order were 0.4050532, 0.1266709, 0.0989818, 0.2026492, 0.9132941 with reward 0.0.

## Reproduction

Use the private run script with argument build, then batch with arguments dev-1 dev-2 blind-1 blind-2, or use verify with any control name. All manual containers use the requested two-CPU and thread settings, no network, no GPU, a 3 GiB memory and swap limit, automatic removal and explicit cleanup on exit. The final image tag was bmebench-a-bme-288-magneticreso-fast-reconstruction-o:dev. Harbor 0.28.0 parsed task.toml using its own Task class. Measurements are from direct Docker invocations of the task scripts, not a hosted agent trial. The public manifest covers nine files and task.sha256 covers the full task tree.
