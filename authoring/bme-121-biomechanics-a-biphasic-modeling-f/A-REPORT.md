# Role A repair of arterial perfusion

## Source and scope

The current benchmark contains 16 specimens and six pooled checks. The earlier 12-wall audit predates binding kinetics. The independent Round 1 validation file is byte-identical to the failing suite, including seeds 811391 through 811406. Its SHA-256 is `2b683c6c03f14655cede044c5dfdec24b12ad77d2073391b017255966ebacd92`. All commands, targets, base errors, physical tolerances and submissions remain subject to independent reconstruction. See PROVENANCE.md for the paper and source mapping.

The supplied state layout, two-point cached profiles, energy derivatives, permeability and global residual assembler run inside the compiled bridge. At each validation hold the verifier reconstructs forces, pressure, saturation and solid area from the submitted solution. It updates mobile and bound inventories, checks every mass balance prefix and changes the next wall properties. Both stress components and internal pressure use paired coarse and refined locations. Returning a vector without solving the wall cannot pass.

## Transfer and calibration

The original limits failed even with exact latent inputs. The revised solver differentiates signed Darcy flow analytically, reuses accepted residuals, profiles clock and load errors, respects the reported kinetic class during assay fitting and restarts ambiguous rate contrasts. It uses a sharper smooth maximum across coupled trajectory errors, updates the tangent with observed nonlinear responses and accounts for clipping in the actual step. All predictions use the production mesh. No latent data or per-wall tables enter the solution.

The repair changes scoring explicitly. The old raw errors are still recorded. A common specimen scale divides five raw errors before aggregation. It is computed from the independent solver at the latent parameters by minimizing the largest weighted mean absolute discrepancy of the first-order responses. A single correction must fit all five fields. Radial stress retains its original normalization because it changes little under material compensation. This local linear model provides a reproducible reference for difficulty, without certifying a global nonlinear optimum. A single worst-case table now applies separately in every family. The raw ratios can exceed one, so a pass does not imply improvement over uncorrected transfer on every field.

The public contract specifies weights, finite differences and all ceilings. Private r3/scale.py builds the sparse linear program, r3/normalize.py reconstructs latent vectors from the frozen seed stream, and r3/scales.sh uses b-controls/solver.cpp at tolerance 1e−10. Only the scale depends on that calculation. Validation uses full nonlinear histories. Seeds 502893 and 926043 started two development stress sets. These exposed a swapped fast/slow assignment and a second washout minimum. A third stress set starting at 3710489 uncovered one mistaken registration mask that led to a failed equilibrium during assay refinement. The revised fit retries alternative masks if clock residuals exceed the readout noise. These three sets are development regressions. After freezing the final code, a new blind set starting at 6582301 changed all 16 walls, sensor draws and schedules. No specimen was filtered or replaced.

## Docker verification

From the authoring directory build the authorized environment with the prescribed dev tag. The command `bash r3/regenerate.sh` reproduced both tests/cases.json and tests/scales.json byte for byte. To generate independent walls use `bash r3/regenerate.sh SEED` with a new positive integer. Install both JSON files together in a disposable copy of tests. Using the old scales with a new suite invalidates grading. Run `bash r3/blind.sh` to regenerate the holdout. Run bash r3/run.sh NAME oracle dev or replace dev with blind. For controls use the control directory name in place of oracle. Each receipt includes the verifier JSON, binary reward, start and end timestamps, and whole-container cgroup memory.peak. Runs use two CPUs, a 3 GiB memory and swap ceiling, no network and zero GPU. Candidate RSS sampling is separate. The verifier allowance is 565 s within 600 s. These are direct Docker runs. Harbor re-verification belongs to Role B.

| Run | Reward | Cases passed / 22 | Histories / 16 | Limits passed / 30 | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev3 | 1.0 | 22 | 16 | 30 | 51.22 | 424.46 |
| dev4 | 1.0 | 22 | 16 | 30 | 68.54 | 424.48 |
| blind1 | 1.0 | 22 | 16 | 30 | 64.93 | 424.38 |
| blind2 | 1.0 | 22 | 16 | 30 | 47.23 | 425.06 |
| nop | 0.0 | 0 | 0 | 0 | 10.19 | 267.06 |
| standalone_bypass | 0.0 | 0 | 0 | 0 | 11.25 | 266.98 |
| decoupled_or_static | 0.0 | 5 | 16 | 21 | 157.08 | 422.82 |
| strong_competent_baseline | 0.0 | 10 | 16 | 19 | 127.63 | 422.74 |
| independent_r1 | 0.0 | 0 | 16 | 0 | 109.86 | 419.08 |
| r0_winner | 0.0 | 0 | 16 | 0 | 19.07 | 433.05 |
| exact_transfer | 1.0 | 22 | 16 | 30 | 42.52 | 424.86 |

The exact_transfer diagnostic uses privileged knowledge only to isolate transfer. It is excluded from the six wrong controls. The bypass uses approximate wall expansion and filtration. The decoupled fit estimates kinetics but transfers mechanics at independent loads. The strong control performs robust clock and assay identification followed by three coupled corrections minimizing equal-block squared residuals. The two archived controls replay the independent robust transfer and the Round 0 winner. Both archived submissions match the reviewed C++ and Python sources by SHA-256. The strong control misses geometry and flux together on six distinct histories covering all four kinetic families.

| Strong control specimen | Failed axes |
|---|---|
| 2 | geometry, flux |
| 3 | flux |
| 5 | geometry, flux, uptake |
| 6 | geometry, flux |
| 7 | geometry, flux |
| 9 | geometry, flux |
| 10 | flux |
| 11 | flux |
| 13 | pressure |
| 14 | geometry, flux |
| 15 | pressure |

## Continuous checks

Margins are 100 × (1 − value / limit) before display rounding. The two runs of each suite agree exactly on all scores, specimen checks and aggregates. Discrete gates require 16/16 valid identifications and completed histories plus 6/6 pooled checks. No fractional allowance applies to binary checks. Exact transfer is shown on the development suite.

| Check | Limit | Dev | Margin | Holdout | Margin | Exact | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| pooled/geometry | 0.810 | 0.6454708 | 20.312% | 0.6211349 | 23.317% | 0.6449013 | 20.383% |
| pooled/flux | 0.670 | 0.5430699 | 18.945% | 0.5402291 | 19.369% | 0.5425544 | 19.022% |
| pooled/uptake | 0.775 | 0.6146837 | 20.686% | 0.6113284 | 21.119% | 0.6130317 | 20.899% |
| pooled/pressure | 1.285 | 1.0355365 | 19.414% | 0.9985945 | 22.288% | 1.0353155 | 19.431% |
| pooled/radial | 1.220 | 0.9818218 | 19.523% | 0.9834181 | 19.392% | 0.9818849 | 19.518% |
| pooled/hoop | 1.140 | 0.9269872 | 18.685% | 0.9136681 | 19.854% | 0.9271435 | 18.672% |
| luminal_capture/geometry | 0.835 | 0.6673343 | 20.080% | 0.6651939 | 20.336% | 0.6665053 | 20.179% |
| luminal_capture/flux | 0.685 | 0.5455561 | 20.357% | 0.5468864 | 20.163% | 0.5447745 | 20.471% |
| luminal_capture/uptake | 0.795 | 0.6177006 | 22.302% | 0.6185824 | 22.191% | 0.6174710 | 22.331% |
| luminal_capture/pressure | 1.320 | 1.0504877 | 20.418% | 1.0476944 | 20.629% | 1.0505078 | 20.416% |
| luminal_capture/radial | 1.255 | 0.9924791 | 20.918% | 0.9997628 | 20.338% | 0.9924801 | 20.918% |
| luminal_capture/hoop | 1.175 | 0.9350988 | 20.417% | 0.9338905 | 20.520% | 0.9369122 | 20.263% |
| outer_capture/geometry | 0.835 | 0.6674097 | 20.071% | 0.6685437 | 19.935% | 0.6677282 | 20.033% |
| outer_capture/flux | 0.685 | 0.5496666 | 19.757% | 0.5454856 | 20.367% | 0.5460391 | 20.286% |
| outer_capture/uptake | 0.795 | 0.6192508 | 22.107% | 0.6237341 | 21.543% | 0.6178807 | 22.279% |
| outer_capture/pressure | 1.320 | 1.0508485 | 20.390% | 1.0497623 | 20.473% | 1.0500199 | 20.453% |
| outer_capture/radial | 1.255 | 1.0059863 | 19.842% | 0.9956773 | 20.663% | 1.0061157 | 19.831% |
| outer_capture/hoop | 1.175 | 0.9357054 | 20.365% | 0.9343923 | 20.477% | 0.9357378 | 20.363% |
| rapid_fixation/geometry | 0.835 | 0.6685521 | 19.934% | 0.6678058 | 20.023% | 0.6674798 | 20.062% |
| rapid_fixation/flux | 0.685 | 0.5481692 | 19.975% | 0.5458253 | 20.317% | 0.5469653 | 20.151% |
| rapid_fixation/uptake | 0.795 | 0.6309545 | 20.635% | 0.6214740 | 21.827% | 0.6172392 | 22.360% |
| rapid_fixation/pressure | 1.320 | 1.0486008 | 20.561% | 1.0488942 | 20.538% | 1.0486197 | 20.559% |
| rapid_fixation/radial | 1.255 | 0.9812475 | 21.813% | 0.9947196 | 20.739% | 0.9812585 | 21.812% |
| rapid_fixation/hoop | 1.175 | 0.9389730 | 20.087% | 0.9366898 | 20.282% | 0.9372513 | 20.234% |
| slow_washout/geometry | 0.835 | 0.6685134 | 19.939% | 0.6609418 | 20.845% | 0.6673528 | 20.078% |
| slow_washout/flux | 0.685 | 0.5451679 | 20.413% | 0.5475386 | 20.067% | 0.5439940 | 20.585% |
| slow_washout/uptake | 0.795 | 0.6183911 | 22.215% | 0.6297664 | 20.784% | 0.6181619 | 22.244% |
| slow_washout/pressure | 1.320 | 1.0476824 | 20.630% | 1.0488297 | 20.543% | 1.0479683 | 20.608% |
| slow_washout/radial | 1.255 | 0.9995515 | 20.354% | 1.0008758 | 20.249% | 0.9995368 | 20.356% |
| slow_washout/hoop | 1.175 | 0.9345351 | 20.465% | 0.9370840 | 20.248% | 0.9352349 | 20.406% |

## Original counterexamples

These raw errors retain the original D ratios before wall normalization. They show where calibration of the ceilings matters. The raw ratios are recorded alongside every scaled score in the receipts.

| Index | Scale | Geometry | Flux | Uptake | Pressure | Radial | Hoop |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1.138156 | 0.759587 | 0.618887 | 0.701689 | 1.031591 | 0.980448 | 1.064978 |
| 10 | 1.490258 | 0.989204 | 0.816914 | 0.917495 | 1.558272 | 0.956259 | 1.373009 |
| 12 | 1.247979 | 0.834291 | 0.680358 | 0.771739 | 1.303472 | 0.953894 | 1.147968 |

## Stress regressions after repair

| First seed | Cases passed | Reward | Minimum margin | Maximum margin |
|---|---:|---:|---:|---:|
| 502893 | 22 | 1.0 | 15.744% | 23.622% |
| 926043 | 22 | 1.0 | 19.016% | 23.182% |
| 3710489 | 22 | 1.0 | 19.082% | 22.331% |

The slowest paired oracle took 68.54 s, leaving 8.24× internal and 8.75× harness coverage. Maximum paired peak was 425.06 MiB.
