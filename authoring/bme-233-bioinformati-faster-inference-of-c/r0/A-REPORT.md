# Role A engineering report

## Scope and execution

A two-population site frequency spectrum block evolves under continuous gene flow and changing diploid sizes. The original closure, drift, mutation and downsampling matrices are used in every run. The immutable package builds both migration directions from the cleaned source. The submitted migration module must produce transmission of existing variants and the first-order mutation spectrum with four demographic sensitivities each. The wrapper contracts full responses against sparse and dense partial likelihoods. The submitted lift module must also provide a rank-constrained transmission cache and tangent representation. The log response of the de novo background couples errors in the base transfer back into the four derivative scores. The common frames impose a storage tradeoff among five distinct ascertainment panels. See PROVENANCE.md for the exact paper and source map.

The finite-sample closure is signed. No positivity projection is valid here. The scientific invariants are absorption at both monomorphic states without mutation, the unfolded coordinate system, chronological propagation through all discontinuities, calibrated response in the submitted subspaces and finite first derivatives. No human data, clinical risk threshold or inference about real people is involved.

The task uses the approved ARM64 compbio image without a GPU reservation. The sparse builders and small dense actions need no JAX compilation or additional installs. Harbor 0.28.0 accepted task.toml via TaskConfig. Runs used Docker directly with networking disabled, a 3 GiB cgroup ceiling, two CPUs, the four specified thread settings, automatic removal, and the exact required dev tag. The public image and no hidden files are built from environment/. The private run and batch scripts reproduce the commands. The final dev image was removed.

## Reference and verifier

The oracle integrates a reduced segregating-state system with an affine column and four forward sensitivities in local epoch coordinates. The verifier builds a separate full-state problem with both absorbing states and an unscaled mutation inflow in generations. Both integrations use DOP853 at different tolerances. An independent constant-phase audit with three noncommuting exponentials and complex-step perturbations in audit.py found maximum scaled discrepancy 1.43e−11 or less. A directional difference also checked the joint projection gradient (evidence/audit.log).

Weighted tangent regression determines the coefficients given two frames. The reference starts from two adaptive alternating fits, differentiates through the panel-specific projectors and background correction, then uses row-dependent curvature scaling and a sequence of smooth maximum objectives. The grader checks the decoded regression independently by weighted orthogonal projections. It calculates all five scores from exact reference targets. It does not compare bases to an answer key. In development, simple mean-square compression admitted a strong alternating solver. Adding a moving rank-r representation, peak cell errors and background contrast broke that shortcut. A power-norm continuation variant of the analytic joint projection solver was also competitive. There is no claim that an independently developed equivalent optimizer will fail.

One worker evaluates the twelve histories in a fresh directory. Only the four package files participate. Hashes protect the two unchanged sources and reject either untouched stub. The worker captures the full uncompressed block on the normal evaluation path. The parent checks all arrays independently. The integration gate covers the unchanged-workspace bypass. This is not an OS security boundary against arbitrary malicious root code.

## Deterministic measurements

Development uses seed 202701. The independent stress generator in stress.py uses seed 8104519, reverse fixture order, swapped sample sizes, swapped directional and population schedules, fresh randomized epoch lengths and independently perturbed endpoint sizes and migration rates. It changes the observation law and probes, including an all-ones column and an edge cell. It shares the twelve regime families. Neither verification uses seed-dependent solution choices.

Headroom is 100 × (limit − measured) / limit. Each pooled ceiling is 0.560. Each individual history must meet 0.720 on all five channels. The worst column is the maximum over histories. Hard numerical validity has no graded slack.

| Suite and channel | Mean | Margin | Worst | Margin |
|---|---:|---:|---:|---:|
| dev Value | 0.458303 | 18.16% | 0.589612 | 18.11% |
| dev Size A | 0.456984 | 18.40% | 0.589051 | 18.19% |
| dev Size B | 0.456658 | 18.45% | 0.589906 | 18.07% |
| dev A→B | 0.454106 | 18.91% | 0.586401 | 18.56% |
| dev B→A | 0.454013 | 18.93% | 0.587124 | 18.46% |
| stress Value | 0.461386 | 17.61% | 0.592553 | 17.70% |
| stress Size A | 0.459851 | 17.88% | 0.591262 | 17.88% |
| stress Size B | 0.460058 | 17.85% | 0.591745 | 17.81% |
| stress A→B | 0.457319 | 18.34% | 0.590786 | 17.95% |
| stress B→A | 0.457584 | 18.29% | 0.589000 | 18.19% |

| Run | Verifier s | Timeout factor | Cgroup peak MiB | Max scaled dynamics error | Reward |
|---|---:|---:|---:|---:|---:|
| dev1 | 14.677 | 40.9× | 180.07 | 1.2e-10 | 1.0 |
| dev2 | 17.470 | 34.3× | 179.09 | 1.2e-10 | 1.0 |
| stress1 | 13.970 | 42.9× | 134.59 | 9.82e-11 | 1.0 |
| stress2 | 13.952 | 43.0× | 134.80 | 9.82e-11 | 1.0 |

Both consecutive pairs produced byte-identical result records. Each passed 12/12 histories plus the pooled gate, all nine array checks, the 2e−8 scaled evolution test, the 1e−8 frame and tangent checks, the 1e−8 minimum central singular value, and the 2e−8 weighted calibration test. The cache has 10dr + 5r² scalars for five d by d responses plus separate uncompressed branch rows. The shape fixture is the only public example.

## Controls

All controls run through a-controls/install.sh. The standalone entry point bundles its own copy of the math outside the package and computes all eight outputs on the smoke input. Static and strong controls get the same accurate dynamics as the reference. Static takes frames from the unweighted value matrix and fits all required tangent blocks. Strong uses two spectral starts, 60 alternating panel-weighted sweeps per start with dynamic channel balancing, the exact derivative of the joint residual, then 30 reweightings with up to 30 limited-memory quasi-Newton steps each. It tracks the best observed peak across inner steps. Its failure is quantitative. All scores below are in channel order value, size A, size B, A→B, B→A.

| Control | Pooled scores or gate | Failed individual histories | Reward |
|---|---|---:|---:|
| nop | untouched package | n/a | 0.0 |
| standalone_bypass | untouched package | n/a | 0.0 |
| decoupled_or_static | 8.470032 / 17.190635 / 16.720230 / 8.238082 / 8.472290 | 12 | 0.0 |
| strong_competent_baseline | 0.914546 / 0.952544 / 0.987398 / 0.601238 / 0.582263 | 12 | 0.0 |

| Regime | Strong control scores | Failed axes |
|---|---|---:|
| 1. Direction reversal | 0.985950 / 1.073322 / 0.943753 / 0.542057 / 0.684582 | 3 |
| 2. Brief A bottleneck | 0.902041 / 1.008575 / 0.924676 / 0.499410 / 0.538863 | 3 |
| 3. Parallel growth | 0.834290 / 0.691076 / 0.979236 / 0.428984 / 0.508653 | 2 |
| 4. Unequal samples and delayed exchange | 0.773808 / 0.855360 / 0.949072 / 0.902075 / 0.541456 | 4 |
| 5. Near-balanced isolation and contact | 0.753632 / 0.658238 / 0.794735 / 0.509803 / 0.524622 | 2 |
| 6. Old B contraction | 0.911855 / 0.959170 / 0.894167 / 0.699146 / 0.481122 | 3 |
| 7. Rebound in both sizes | 0.708307 / 1.051983 / 0.990974 / 0.606885 / 0.615850 | 2 |
| 8. High reverse flow | 1.326224 / 0.910476 / 1.333044 / 0.571031 / 0.575735 | 3 |
| 9. Short asymmetric A crash | 0.864110 / 0.882805 / 0.705635 / 0.385570 / 0.328413 | 2 |
| 10. Alternating exchange windows | 0.895909 / 0.972203 / 0.958450 / 0.589589 / 0.487391 | 3 |
| 11. Ancient joint bottleneck | 1.170056 / 1.219129 / 1.268742 / 0.953873 / 1.051426 | 5 |
| 12. Staggered founder events | 0.848377 / 1.148195 / 1.106287 / 0.526428 / 0.649047 | 3 |

Full precision arrays are retained in evidence/*.log. The controls and held-out checks are local engineering evidence. No blind frontier-agent trial was run. The next independent evaluation is Role B.
