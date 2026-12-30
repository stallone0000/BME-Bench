# Role A validation

## Scope and integration

This CPU task couples an untreated-neck binary drainage model to robust inverse planning. The official numerical implementation is reduced to its binary graph, edges, cached transition tensors, observation confusion matrices and side and paired state methods. The delivered assessment uses the actual joint posterior method once per parameter draw. Its results and the two local evidence calls are observed in a separate worker. A second process checks 256 states and 256 field risks per draw by independent full-state products and event indicators. It receives numeric results only and recomputes every delivery metric. Core source prefixes are pinned in tests/core.sha256. This guards ordinary bypasses and wrong implementations. The shared root container is not a security boundary against malicious tampering.

The oracle uses a subset mass transform on each paired posterior. It favors minimum field size then lower mean joint risk among credible fields. It identifies dominant targets of the library columns, searches 160 directional patterns with four randomized coordinate sweeps, and optimizes the chosen protected subregions through a robust linear program with scenario envelopes, a worst-structure term and integral exposure penalty. Randomization uses a fixed generator seed. With 18 options at each of six target levels there are 34,012,224 one-direction configurations even before mixing beams or considering alternative contours. No optimality claim is needed.

The paper supplies the binary clinical mechanism and uncertainty criterion. The shaped-field and setup response model is a synthetic extension. The two salivary regions and the swallowing structure use finite-width angular footprints, leakage, penumbra and projected shifts. Three samples per target and four cord samples receive cross-dose. These are reduced-order test matrices, without calibrated patient geometry or validated clinical dose limits. See PROVENANCE.md for the boundary between supplied sources and new work.

## Hidden suite and validation

Each of 12 regimes has 40 phantoms, each with 48 paired parameter draws, two observation channels, 144 shuffled columns and three setup scenarios. In order, the regimes cover early N0, ipsi II, ipsi II+III, advanced bilateral II, advanced ipsi II with missing distal evidence, stringent early N0, advanced II+III, isolated contra II, permissive advanced N0, advanced multi-level bilateral, early nonadjacent ipsi disease and advanced isolated ipsi III. tests/phantom.py fixes their missingness, confirmation, distal sensitivity, setup shifts and penumbra. Thresholds span 0.02 to 0.20. Seed 83 supplies the dev suite. Initial stress seed 241227 exposed a 24.36% maximum-regime margin for ipsilateral salivary dose. Its limit was reduced from 0.195 to 0.194. The oracle was unchanged. Fresh seed 642981 regenerates the parameters, calibration, field geometry and delivery coefficients independently, with the same regime definitions and frozen solution. No stress fixtures enter the image.

Harbor 0.28.0 loaded the task configuration with two CPUs, no GPU and in-container verification. Only the authorized ARM64 base is used. From the benchmark root, build the environment using the specified dev tag, then run the private run.sh with a log label, control name or oracle, and optional seed. Default runs execute tests/test.sh. Stress runs select the seed argument of the same tests/grade.py in an isolated interpreter with the same 570 second cutoff. No network or GPU is used. Each run uses a fresh 2 CPU container limited to 3 GiB and the four requested thread settings.

| Run | Reward | Grading seconds | Peak cgroup MiB | 600 s ratio |
|---|---:|---:|---:|---:|
| oracle1 | 1.0 | 37.097 | 81.73 | 16.2× |
| oracle2 | 1.0 | 30.048 | 82.02 | 20.0× |
| unseen1 | 1.0 | 38.360 | 81.49 | 15.6× |
| unseen2 | 1.0 | 30.429 | 82.25 | 19.7× |

All 60 regime means match exactly between repeats for each seed. Headroom is 100 × (limit − result) / limit for each upper-bound score. Worst is the maximum of the twelve regime means, separately per column.

| Gate | Axis | Limit | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Ipsilateral salivary | 0.159 | 0.1275103 | 19.80% | 0.1263815 | 20.51% |
| Pooled | Contralateral salivary | 0.162 | 0.1321877 | 18.40% | 0.1315889 | 18.77% |
| Pooled | Swallowing | 0.151 | 0.1213998 | 19.60% | 0.1234196 | 18.27% |
| Pooled | Bath | 1.378 | 1.1209963 | 18.65% | 1.1222215 | 18.56% |
| Pooled | Residual | 0.580 | 0.4750882 | 18.09% | 0.4709989 | 18.79% |
| Worst | Ipsilateral salivary | 0.194 | 0.1648081 | 15.05% | 0.1497346 | 22.82% |
| Worst | Contralateral salivary | 0.187 | 0.1568230 | 16.14% | 0.1478678 | 20.93% |
| Worst | Swallowing | 0.178 | 0.1380101 | 22.47% | 0.1425069 | 19.94% |
| Worst | Bath | 1.440 | 1.1544824 | 19.83% | 1.1630825 | 19.23% |
| Worst | Residual | 0.741 | 0.5928265 | 20.00% | 0.5936211 | 19.89% |

Hard feasibility is checked separately. Private boundary_check.py independently exercises both probability outputs, weight, coverage, hot spot, cord, organ, strict risk equality and positive inclusion failures. The strict risk comparison rejects equality and accepts the next representable larger tolerance on its fixture. All four runs passed all 480 cases each. No slack allowance is used for integer or event tests. Exact dose coverage can be active at the solution.

| Requirement | Per suite | Violations |
|---|---:|---:|
| Per-draw recorded joint result and complete posterior and miss arrays, absolute tolerance 2e-9 | 23,040 draws | 0 |
| Both sides assessed and all outputs finite, shaped and typed | 480 cases | 0 |
| Every positive prescribed and linearly interpolated 97.5th percentile strictly below tolerance | 480 cases | 0 |
| Weights in [0,1.5] within 1e-7 | 69,120 weights | 0 |
| Included targets ≥1, all targets ≤1.32, cord ≤0.65, functional structures ≤0.95 within 1e-6 | 1,440 setups | 0 |

## Mechanical controls

The private controls use the same Docker tag, test harness and dev cases. The standalone script independently computes the full distribution and invokes the inverse planner on the smoke case, leaving the assessed package untouched. The static and strong controls share the exact inference code and robust LP implementation with the oracle. The static plan optimizes full organ envelopes for a minimum-cardinality mask. The strong variant screens every feasible field by incident costs and residual risk, then optimizes three shortlisted contours with full-volume LP initialization, iterative spared-volume active sets, up to nine solves per candidate and best-iterate retention. It satisfies all hard checks. Quantitative failures therefore measure planning quality.

| Control | Reward | Failed pooled axes | Regimes failing ≥2 axes |
|---|---:|---|---:|
| nop | 0.0 | Starter assessment unimplemented | n/a |
| standalone_bypass | 0.0 | Independent module never reaches required entry point | n/a |
| decoupled_or_static | 0.0 | Ipsilateral salivary, Contralateral salivary, Swallowing | 12 |
| strong_competent_baseline | 0.0 | Ipsilateral salivary, Contralateral salivary, Swallowing | 9 |

| Control / regime | Ipsi | Contra | Swallow | Bath | Residual | Failures |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static pooled | 0.469696 | 0.457807 | 0.481653 | 1.062928 | 0.475088 | 3 |
| strongfinal pooled | 0.208054 | 0.211367 | 0.202230 | 1.139550 | 0.470958 | 3 |
| Strong 0 | 0.171044 | 0.189930 | 0.172972 | 1.137916 | 0.522524 | 1 |
| Strong 1 | 0.216952 | 0.210788 | 0.209434 | 1.161220 | 0.387342 | 3 |
| Strong 2 | 0.225384 | 0.253036 | 0.222532 | 1.166178 | 0.429966 | 3 |
| Strong 3 | 0.177530 | 0.175719 | 0.174416 | 1.088011 | 0.543627 | 0 |
| Strong 4 | 0.196161 | 0.204145 | 0.189717 | 1.158131 | 0.588915 | 3 |
| Strong 5 | 0.203336 | 0.194183 | 0.185587 | 1.128180 | 0.440345 | 3 |
| Strong 6 | 0.208078 | 0.234522 | 0.231752 | 1.115942 | 0.575420 | 3 |
| Strong 7 | 0.228544 | 0.208803 | 0.213143 | 1.112857 | 0.470999 | 3 |
| Strong 8 | 0.248749 | 0.245086 | 0.239551 | 1.121384 | 0.587981 | 3 |
| Strong 9 | 0.181708 | 0.184213 | 0.179373 | 1.129729 | 0.504045 | 1 |
| Strong 10 | 0.221115 | 0.217998 | 0.206134 | 1.198834 | 0.345031 | 3 |
| Strong 11 | 0.218046 | 0.217984 | 0.202149 | 1.156213 | 0.255297 | 3 |

Full-precision logs accompany this report. The strong baseline count in A-STATUS.json uses the stricter two-or-more-axes definition. No external agent trial has been run. Mechanical control failures are evidence of discrimination, not a guarantee against a future solver.
