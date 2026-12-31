# Role A engineering report

## Design and scope

The tested system acquires one fully sampled reference and then 12 of 96 columns every 25 ms. Each image is a polar sector with depth samples spanning 150 mm. At 1540 m/s this is 2.338 ms of pulse travel per cine frame against a 2.4 ms allocation. This is an offline retrospective experiment. Execution times below measure the entire suite and make no claim of live scanner throughput.

The private generator constructs apical myocardial and chamber boundaries, papillary and valve echoes and spatially correlated quadrature speckle with log compression. It varies geometry, deformation, out-of-plane decorrelation represented by correlated innovations, probe shifts and moving attenuation. Each regime stratifies four subjects by ventricular width. Each suite has 864 sparse frames. Only the calibration and the columns committed by the preceding action are released through the scanner interface.

The fixed engine uses the extracted AgentState, recover, FIFO and particle aggregation code, with NumPy replacing the tensor backend. Pixelwise pairwise Gaussian entropy from the checkout drives the action score with the line variance reduction from the upstream selector. The fixed mask FIFO sets what can be observed on the next step. Measured zeros are protected by an explicit mask. The private gate checks the three engine hashes, exercises the actual callbacks and verifies both output and particle projection. A separate reconstruction script has no path into this loop.

The oracle fits displacement and gain fields to the available columns of each frame. A robust iterated solve updates a damped velocity prediction with smoothness varying by spatial frequency. The two displacement fields and gain have different bandwidths and prediction dynamics. Residual interpolation, antithetic perturbations and projection give four image histories. A constrained batch optimizer trades predicted structural coverage against posterior disagreement and spacing. The full calibration and deformable image prior replace the external trained diffusion network. See PROVENANCE.md for precise scope and source attribution.

An instrumented 18-frame cine (cross_check.py and cross_check.log) confirmed 18 calls each to recover, posterior sampling, pairwise particle comparison, pixel entropy, line variance, selection, belief aggregation and hard projection. The buffer shifted 19 times including calibration. Recomputing all six losses on this cine using separate reductions, explicit endpoint differences, a padded 2D convolution and direct vector norms agreed within 4e-17.

## Calibration history

An early calibration run showed drift in the unobserved brightness modes under moving shadow. Damping gain prediction separately reduced local bias on that regime from 0.01887 to 0.01508 before the final action revision. An exploratory held-out suite then gave 26.7% slack on the worst acquisition axis. The old weighting squared each line's already squared gradient norm. The final score is the relative angular gradient norm outside the covered region. This reduces sensitivity to individual bright interfaces. The oracle and strong control were both adjusted to use the same revised weights. The final development and held-out replays below use the revised metric, a newly built image and a new held-out seed. Prior logs are under exploratory/.

## Reproduction

Build environment/ with the authorized tag, then run batch.sh here. run.sh binds only the private harness and the solution, uses the given two-core Docker flags, disables networking and caps memory at 3 GiB. The evaluator additionally limits BLAS to one thread for these small solves. The fresh seed was drawn after fixing the solution and limits and recorded in fresh.key. It resamples every subject and noise stream independently under the same 12 profiles. These are internal mechanical checks for Role B, with no Harbor run or frontier-agent claim.

## Oracle runs

| Suite | Seed | Runs in seconds | Peak cgroup MiB | Reward | SHA-256 of actions, images and beliefs |
|---|---:|---:|---:|---|---|
| dev | 25031 | 10.84, 12.42 | 53.66 | 1.0 twice | 965f8dae2739803309ca1ba907ec261b14d2868614069c238e94d5de7255fac1 |
| fresh | 1602364932 | 12.58, 15.45 | 53.86 | 1.0 twice | 7cd74467c5484edeee16e00e2d17c59ef61089670ee380b473fa5f12c6d0eb9e |

All outputs and raw losses matched exactly across the two clean containers for each suite. The 600 s verifier timeout gives 38.8× the longest measured evaluator time. CPU only, zero VRAM. Times include phantom generation and scoring as logged in results/.

## Dual limits

Headroom is 100 × (limit − measured) / limit. Worst means the maximum four-subject score across all regimes, computed separately for each loss. No rounded values enter grading.

| Scope | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Image | 0.0245 | 0.01995638 | 18.55% | 0.02012048 | 17.88% |
| Pooled | Detail | 0.0149 | 0.01213793 | 18.54% | 0.01213769 | 18.54% |
| Pooled | Motion | 0.0211 | 0.01710656 | 18.93% | 0.01706137 | 19.14% |
| Pooled | Local bias | 0.0142 | 0.01153093 | 18.80% | 0.01181323 | 16.81% |
| Pooled | Missed detail | 0.46 | 0.37528566 | 18.42% | 0.37033441 | 19.49% |
| Pooled | Interval | 0.084 | 0.06852038 | 18.43% | 0.06919598 | 17.62% |
| Worst | Image | 0.0292 | 0.02370428 | 18.82% | 0.02373314 | 18.72% |
| Worst | Detail | 0.018 | 0.01475525 | 18.03% | 0.01466941 | 18.50% |
| Worst | Motion | 0.025 | 0.02024456 | 19.02% | 0.01974547 | 21.02% |
| Worst | Local bias | 0.0181 | 0.01384530 | 23.51% | 0.01444292 | 20.20% |
| Worst | Missed detail | 0.482 | 0.39222744 | 18.63% | 0.38322264 | 20.49% |
| Worst | Interval | 0.108 | 0.08762601 | 18.86% | 0.08748452 | 19.00% |

Discrete checks have no slack. Each oracle run satisfied all 864 calls, including the unused final proposals. Each batch had 12 valid distinct indices, no uncovered distance above seven, exact FIFO history, finite in-range float64 particles of shape (4,96,96,3), and zero mismatches on observed samples before and after projection.

## Controls on the development suite

| Control | Reward | Pooled failures | Regimes failing ≥2 axes |
|---|---:|---|---:|
| nop | 0.0 | NotImplementedError('Implement the temporal image posterior') | N/A |
| standalone_bypass | 0.0 | NotImplementedError('Implement the temporal image posterior') | N/A |
| decoupled_or_static | 0.0 | Image, Detail, Motion, Local bias, Missed detail, Interval | 12 |
| strong_competent_baseline | 0.0 | Image, Detail, Motion, Local bias, Interval | 12 |

The untouched scanner and the standalone shape-preserving interpolator never supply the required perception method. The decoupled control uses rolling equispaced beams with temporal and spatial cubic residual recovery. The strong control tracks motion and gain using a fourth-degree two-dimensional polynomial basis, robust reweighting, three axial scales, a velocity predictor, tapered residual splines and adaptive particle spread. It gets the same batch optimizer as the oracle. Its failures arise with valid images and actions.

| Control | Image | Detail | Motion | Local bias | Missed detail | Interval |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.06815369 | 0.04088489 | 0.08591104 | 0.04477909 | 0.61373394 | 0.41638106 |
| strong_competent_baseline | 0.03335198 | 0.02320315 | 0.02614697 | 0.01849932 | 0.37473395 | 0.12508513 |

| Regime | Strong control axes exceeding regime limits |
|---|---|
| Mixed contraction | Image, Detail, Motion, Local bias, Interval |
| Probe drift | Image, Detail, Interval |
| Hyperdynamic shortening | Image, Detail, Motion, Local bias, Interval |
| Decorrelating scatter | Image, Detail, Motion, Local bias, Interval |
| Moving shadow | Image, Detail, Local bias, Interval |
| Phase acceleration | Image, Detail, Interval |
| Leaflet excursion | Image, Detail, Local bias, Interval |
| Regional strain | Image, Detail, Motion, Local bias, Interval |
| Lateral step | Image, Detail, Motion, Interval |
| Twist | Image, Detail, Motion, Interval |
| Axial recoil | Image, Detail, Motion, Local bias, Interval |
| Oscillatory probe | Image, Detail, Motion, Local bias, Interval |

The full per-regime values, resource logs and exact trace hashes are retained under results/. The earlier exploratory calibration logs are separate from these final receipts. Only the interface smoke is in the workspace. The private gate is for known controls and reference implementations. It runs in-process and should not be treated as an isolation boundary for arbitrary submissions.
