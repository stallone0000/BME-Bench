# Round 0 engineering report

## Scope

The experiment measures small changes at a masked EEG reconstruction head. Each recording has its own seeded, frozen two-layer instrument. These are random calibration weights. There is no pretrained decoding claim or dependence on training data. The 200 Hz time and spectral paths, depthwise position operator, parallel spatial and temporal attention blocks and reconstruction projection form the actual differentiable sensor. The fitted signals are oriented current dipoles with transient drives in a homogeneous volume conductor. The unknown quantities include correlated neural activities, eye and muscle coefficients and persistent readout faults. A current dipole's three basis fields use individually normalized coordinates. The scoring target excludes both background and artifacts.

The code source and paper mapping are in PROVENANCE.md. The complete cleaned instrument was checked against the read-only upstream model on the same seeded 16-lead, 5 s tensor. State tensors matched, and maximum absolute differences in forward output and masked readout input gradient were both zero (parity.py, parity.log). The verifier loads protected prefixes by SHA-256, evaluates an independent full reverse pass, and receives fixed-size tensors from the submitted methods in a separate interpreter. Its reconstruction is scored against the true transfer matrix. Without both extension points even an accurate independent decoder cannot submit a result. The worker interface is an engineering integrity check, not a hardened security sandbox.

The contract pins the trigger clock, lead order, µV normalization, masks, padding, evaluation state, magnitude derivative at zero, complete-record access, line/output order, slope endpoints, residual ties and pre-rounding comparisons. It exposes no hidden fixture or solver procedure. Only smoke.py exercises the public interface. The single smoke passed with the solution installed.

## Reference and calibration

The solution evaluates blocked reverse derivatives through the two class extensions. It removes known nuisance fields, identifies contaminated readout coordinates and tests candidate orientation subspaces against the observed signal subspace. It revisits close sites by comparing explained power across all trials. A joint variable-projection fit updates tangents on orientation spheres, then estimates drives and nuisance coefficients. There is no use of hidden seeds or case identity in this solver.

In early experiments three-start regression matched the solution with about 24 concurrent events. Increasing simultaneous activity and common drive made support recovery materially harder. A nearby-site error on the original solution motivated the replacement test. At least eight live leads per second prevent pathological orientation conditioning. The final 12 records vary montage, rhythmic background, lead loss, transient field geometry, shared drive, ocular and muscle activity, source depth, line contamination and sensor count. They span 14–19 electrodes, 4–6 seconds, 35–42 simultaneous candidate activations, 8–11 faulty lines and 224 repeats each. Device calibration, waveforms, dipoles, corruption and noise are regenerated for every seed.

The scorer expresses errors in local noise units, using the inverse sensitivity on the healthy rank-one tangent. The private evaluator factors this covariance without constructing the full trial Jacobian. metric-audit.py cross-checked it with an explicit full-rank 28-column Jacobian and direct pseudoinverse. All five ratios agreed within 5.56e-17.

## Numerical gates

Headroom is 100 × (limit − value) / limit. The first line per metric is its recording mean and the second its maximum. Both locks are binding. Separate schema, tolerance and physical guardrails are absolute requirements.

| Quantity | Limit | Development | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Missing voltage mean | 1.22 | 1.010891 | 17.14% | 1.002349 | 17.84% |
| Missing voltage max | 1.29 | 1.035791 | 19.71% | 1.027547 | 20.35% |
| Within-patch slope mean | 1.22 | 1.015187 | 16.79% | 1.008894 | 17.30% |
| Within-patch slope max | 1.29 | 1.075497 | 16.63% | 1.055987 | 18.14% |
| Dipole components mean | 1.22 | 1.008107 | 17.37% | 0.999100 | 18.11% |
| Dipole components max | 1.29 | 1.029771 | 20.17% | 1.031764 | 20.02% |
| Nuisance contribution mean | 1.22 | 1.006877 | 17.47% | 1.011686 | 17.07% |
| Nuisance contribution max | 1.29 | 1.050103 | 18.60% | 1.045633 | 18.94% |
| Neural telemetry mean | 1.22 | 1.002404 | 17.84% | 1.003891 | 17.71% |
| Neural telemetry max | 1.29 | 1.028534 | 20.27% | 1.023010 | 20.70% |

## Exact checks and guardrails

The absolute requirements below are not tradeoff metrics. The final column pair shows worst values or totals over the suite. For numeric ceilings the percentage is the unused fraction. Exact discrete checks allow zero misses.

| Check | Requirement | Development | Independent |
|---|---:|---:|---:|
| Encoder relative error | ≤ 3e-05 | 8.0714e-07 (97.31%) | 8.4636e-07 (97.18%) |
| Response relative error | ≤ 3e-05 | 1.0911e-06 (96.36%) | 1.1488e-06 (96.17%) |
| Second / first singular value | ≤ 1e-06 | 8.5335e-16 (100.00%) | 7.9873e-16 (100.00%) |
| Absolute neural coefficient | ≤ 25 | 5.0615 (79.75%) | 5.2577 (78.97%) |
| Absolute nuisance coefficient | ≤ 40 | 9.9494 (75.13%) | 8.9442 (77.64%) |
| Absolute missing µV | ≤ 100 | 39.116 (60.88%) | 34.049 (65.95%) |
| Recovered active groups | 462 | 462/462 | 462/462 |
| Fault rows | 114 | 114/114 | 114/114 |
| Schema, rank and safety | 12 | 12/12 | 12/12 |

Separate raw waveform audit (invariants.py) gave worst relative missing-voltage errors of 0.751% and 0.757% on the two suites respectively. Correct active identities were checked here in addition to the scored count.

## Clean offline Docker runs

Built bmebench-a-bme-201-iclr-cbramod-a-criss-cross-brain-f:dev from the authorized arm64 image. run.sh mounts tests and solution read-only and executes the shell entry points in a new container per trial, with networking disabled, two CPUs, thread variables set to two and a 3 GiB cgroup cap. The oracle and verifier use CPU only. No GPU allocation, downloads or additional installations. Times are from the verifier's main routine including worker startup. Peak bytes come from memory.peak for the full container. The Harbor CLI was not used.

| Trial | Reward | Seconds | 600 s factor | Peak GiB |
|---|---:|---:|---:|---:|
| dev-1 | 1.0 | 25.357 | 23.7× | 1.195 |
| dev-2 | 1.0 | 30.884 | 19.4× | 1.191 |
| fresh-1 | 1.0 | 32.586 | 18.4× | 1.181 |
| fresh-2 | 1.0 | 24.875 | 24.1× | 1.188 |

Development seed 79427 and independent seed 1545404190. The second suite changes only the root seed via fresh.py mounted in place of verify.py. The independent seed was drawn after locking the implementation and thresholds. The two consecutive runs of each suite have exactly equal per-record diagnostics and pooled values. Raw evidence is in the corresponding .log files.

## Mechanical controls

All four controls were installed from a-controls/ and run under the same device, case generator and reward script. Each log is named for the control. The first two fail before numerical scoring.

| Submission | Reward | Regimes failing | Mean voltage | Mean slope | Mean source | Mean nuisance | Mean telemetry |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | interface | — | — | — | — | — |
| standalone_bypass | 0.0 | interface | — | — | — | — | — |
| decoupled_or_static | 0.0 | 12 | 184.019172 | 177.631866 | 189.597787 | 499.791408 | 344.056509 |
| strong_competent_baseline | 0.0 | 7 | 130.625487 | 108.760376 | 146.722297 | 71.897183 | 64.674792 |

* nop leaves the integration stubs untouched.
* standalone_bypass installs a functional independent inverse for pre-calibrated array exports, without integrating the instrument. The encoder method remains unimplemented.
* decoupled_or_static computes the true derivatives, solves a regularized minimum-norm inverse and truncates each block to rank one before selecting the strongest S. It omits joint fault recovery and orientation optimization.
* strong_competent_baseline uses the same calibrated derivatives, projects out nuisance activity, and jointly selects fault rows and oriented dipoles by simultaneous residual reduction. It runs interleaved, fault-first and source-first orders, cyclic replacement, joint damped orientation refinement with line search, amplitude bounds and nuisance refitting. The best residual wins. This control can solve several regimes to essentially the same precision as the oracle.

| Index | Stress | Voltage | Slope | Source | Nuisance | Telemetry | Hard checks | Result |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 0 | frontal dropout and blink | 1.01024 | 1.00934 | 1.01111 | 1.00863 | 1.00446 | pass | pass |
| 1 | late dropout | 82.79831 | 58.07430 | 107.85850 | 67.77287 | 51.63919 | pass | fail |
| 2 | left field loss | 1.00272 | 1.01261 | 0.99515 | 1.04885 | 1.01046 | pass | pass |
| 3 | alternating gaps | 1.01619 | 1.01845 | 1.01344 | 1.00268 | 0.99702 | pass | pass |
| 4 | drift with shared drive | 190.31466 | 165.51115 | 252.60827 | 102.85067 | 85.17892 | pass | fail |
| 5 | right loss and muscle | 1.01834 | 1.03845 | 1.02538 | 0.98109 | 0.99005 | pass | pass |
| 6 | blink with deeper sources | 199.92038 | 170.48379 | 293.45701 | 154.26880 | 123.59631 | pass | fail |
| 7 | muscle with seven nuisances | 104.89515 | 69.26281 | 113.39495 | 53.58232 | 53.48246 | pass | fail |
| 8 | drift and shallow sources | 46.02471 | 22.80803 | 48.41829 | 14.28925 | 15.09922 | pass | fail |
| 9 | short late dropout | 1.01913 | 1.01374 | 1.01197 | 1.00122 | 0.98830 | pass | pass |
| 10 | long left field loss | 563.28522 | 494.11176 | 521.65124 | 275.56500 | 252.98558 | fail | fail |
| 11 | alternating gaps with high correlation | 375.20078 | 319.78008 | 418.22225 | 189.39479 | 189.12554 | fail | fail |

The strongest control exceeds two or more numerical ceilings in 7/12 regimes, even before considering hard violations. This is mechanical discrimination evidence. No blind frontier-agent trial was run. The GPU flag in the seed was waived under the CPU exception based on measured runtime. The full copyright notice remains in the private test bundle. Public hashes are in PUBLIC-HANDOFF.md.
