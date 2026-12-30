# Round 1 independent verification

The public handoff's ten SHA-256 values matched. Inspection found no publication, account, machine, mirror or internal path identifiers in the public inputs. The authorized imaging ARM64 base inherits root. The public contract and zero GPU allocation specify CPU execution. The private checkout at commit `60d6c1b30d57148e6bc0c97fd1fab0f68cc0f079` confirms the camera lift, weighted Procrustes fit, Euler correction and pyramid warp lineage. The task uses synthetic data and reduced response fields. It exercises the registration stages without a learned image front end.

I moved the previous verifier aside unread and froze four new files before opening the reference or controls. The manifest is in `b-controls/r1-blind/freeze.sha256`. No public or solution files were changed.

## Workloads and scoring

Each regime uses three distinct CT surface meshes with 1,093, 1,321 and 1,579 vertices in rotating order. Seeds are 718407 + 113 times the zero-based regime index + patient index. Random roll, tool coverage, calibration drift, noisy descriptor blends, range spikes and separate truth and submission histories apply throughout. The first two loads excite the six bed responses. All first-hit triangles touching the support are excluded from observations for the final three epochs.

| Regime | Reliable descriptors before spikes | Spike fraction up to | Dropout probability | Distinguishing stress |
|---|---:|---:|---:|---|
| Roll | 599 | 12% | 9% | Arbitrary roll with narrow tool |
| Range | 525 | 20% | 12% | Alternating 1.4 and 0.7 scale endpoints |
| Instrument | 506 | 15% | 23% | Wide oblique occluder |
| Clipping | 540 | 14% | 10% | Alternating vertical offsets of 14 mm |
| Reversal | 521 | 13% | 14% | Near-opposite loads at norm 1.249 |
| Combined | 422 | 20% | 24% | Endpoint scale, offsets, strong reversals and heavy aliasing |

Two independent generations produced the same input digest in `audit.log`. Minimum reference dilation distance was 8.98635652 mm and minimum augmented singular value was 0.01901278. Every acquisition had at least 300 joint inliers and 5,013 positive depths. The audit checked barycentric reprojection, closed mesh counts, exposure and subsequent exclusion of bed modes.

The main container stages regular Python sources, verifies fixed files by digest and runs one unprivileged worker. Each frame is sent only after the preceding numeric reply has been replayed and committed. The wrapper checks both estimator calls and frame contents. A separate process checks the 1,630 returned numbers with the fixed operators, computes signed tetrahedral ratios, edge and normal bounds, depth and renderability, and scores the complete surface and clean image including occluded locations. No workspace predictions are read. Memory sampling sums cgroup anonymous, shared and kernel bytes every 40 ms and after replay. The 480 s watchdog covers the complete batch.

There are two execution checks, 90 frame checks and 150 accuracy checks across six metrics and 25 aggregation groups. All are mandatory. Unreached checks count as failures. Four extra private probes for input mutation, NaN, wrong shape and out-of-range coefficients each earned zero.

## Native Harbor 0.28.0 and manual controls

| Run | Pass | Fail | Reward | Worker seconds | Peak bytes | Verify seconds | Harbor exceptions |
|---|---:|---:|---:|---:|---:|---:|---:|
| native-oracle | 242 | 0 | 1.0 | 32.9960 | 851398656 | 34.755777 | 0 |
| native-nop | 1 | 241 | 0.0 | 2.4109 | 659218432 | 6.512161 | 0 |
| nop | 1 | 241 | 0.0 | 1.1026 | 659025920 | — | — |
| standalone-bypass | 0 | 242 | 0.0 | 0.0000 | 0 | — | — |
| static | 105 | 137 | 0.0 | 21.9367 | 815878144 | — | — |
| strong-competent-baseline | 185 | 57 | 0.0 | 60.3727 | 823963648 | — | — |
| archived | 117 | 125 | 0.0 | 158.0393 | 1078140928 | — | — |

The 600 s verifier budget is 17.26 times the native oracle verification interval. The standalone descriptor solver replaced the adapter and failed the fixed-source check before launch. The static solver performs robust similarity consensus with no deformation. The strong control adds incident-face descriptor unmixing and iteratively reweighted nonlinear least squares over pose, scale, modes, sensor bias and harmonic nuisance fields. It estimates compliance from the first two commitments and carries the mechanical state forward. The archived winner was verified against the recovered Round 0 edits and all 57 original records. It lacks the new load and memory coupling.

## Continuous limits

Each row uses the pooled score or the maximum group mean for that axis. Margins are percentages of the ceiling remaining. Full float64 comparisons and per-frame scores are in the JSON files beside this report's generator.

| Scope | Metric | Ceiling | Oracle | Strong | Round 0 winner | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | initial | 1.970 | 1.354328685 | 2.196001000 | 1.472051542 | 31.25% |
| Pooled | material | 0.115 | 0.089149166 | 0.185308574 | 1.507365970 | 22.48% |
| Pooled | bed | 0.086 | 0.068085030 | 0.126565629 | 1.135770663 | 20.83% |
| Pooled | lift | 0.082 | 0.066109197 | 0.065835949 | 0.508554734 | 19.38% |
| Pooled | strain | 0.398 | 0.286652729 | 0.302661144 | 1.836866709 | 27.98% |
| Pooled | increment | 0.110 | 0.085826927 | 0.107288599 | 0.811158474 | 21.98% |
| Worst regime | initial | 2.090 | 1.441749458 | 2.433699528 | 1.583983319 | 31.02% |
| Worst regime | material | 0.119 | 0.090748216 | 0.211025252 | 1.766219863 | 23.74% |
| Worst regime | bed | 0.090 | 0.069474537 | 0.144946972 | 1.342015570 | 22.81% |
| Worst regime | lift | 0.084 | 0.066474055 | 0.068627690 | 0.537251383 | 20.86% |
| Worst regime | strain | 0.410 | 0.293004943 | 0.308361324 | 2.123956418 | 28.54% |
| Worst regime | increment | 0.116 | 0.091633475 | 0.112844582 | 0.935440325 | 21.01% |
| Worst patient | initial | 2.335 | 1.495867994 | 2.900670094 | 1.646932839 | 35.94% |
| Worst patient | material | 0.127 | 0.091708031 | 0.279257930 | 2.034295429 | 27.79% |
| Worst patient | bed | 0.095 | 0.071318943 | 0.192275372 | 1.575583508 | 24.93% |
| Worst patient | lift | 0.086 | 0.068065970 | 0.069799701 | 0.649796602 | 20.85% |
| Worst patient | strain | 0.425 | 0.298140953 | 0.316383104 | 2.209494828 | 29.85% |
| Worst patient | increment | 0.125 | 0.095538837 | 0.120517326 | 1.084584531 | 23.57% |

## Reproduction

From the benchmark root, build the task environment with tag `bmebench-b-bme-104-ieeetmi-landmark-free-preoperative:verify`. In `authoring/bme-104-ieeetmi-landmark-free-preoperative/b-controls/r1-blind/`, the scripts `controls.sh nop standalone-bypass static strong-competent-baseline archived` and `malformed.sh` run disposable offline containers. Invoke the scripts by path from the root. The native script `native.sh` replaces the two named verification jobs. Their trial records and rewards are under `synth/b-verify-jobs/`. Remove the manual image after replay.
