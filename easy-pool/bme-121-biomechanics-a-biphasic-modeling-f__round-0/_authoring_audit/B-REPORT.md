# Independent arterial wall verification

## Scope and independence

I checked the public files first. All 28 SHA-256 digests matched PUBLIC-HANDOFF.md. The public tree contains no identifiable paper or repository references, private paths, host identifiers or mirrors. The CPU image uses bmebench-base-physics-robotics:arm64 with its default root user, two CPUs and no internet. I found no ambiguous scoring or tie-break rule. The moving-boundary finite elements, pre-stretched skeleton, porosity-dependent filtration, pressure constraint and state updates are active parts of the supplied C++ model.

I moved the previous tests and Role B records unread into blind-backup.2OXX9m. I wrote the independent suite from the public specification and froze the six files in b-controls/freeze.sha256 before the first oracle run. No numerical ceiling or workload was adjusted after that run. No numbered previous winning round was identified for this handoff.

## Independent measurements

The reference uses the public assembly with a dense centered finite-difference Jacobian, pivoted LU and residual backtracking. The grader generates each calibration sweep on the production mesh in increasing pressure order, then permutes frames before applying clock interference and drift. Each specimen uses NumPy seed 813021 plus its zero-based index. The two modes occur once per family. The designs span all five permitted resolutions, four disturbed frames per specimen, five masked cells, both clock directions and the endpoints of the gauge noise range.

| Indices | Family | Challenge |
|---|---|---|
| 0–1 | low_cluster | Four lowest loads disturbed, forward and reverse acquisition |
| 2–3 | high_cluster | Four highest loads disturbed, opposite drift signs across the pair for the optical intercept |
| 4–5 | reversals | Shuffled acquisition, 0.10 kPa gauge scale and substantial curvature |
| 6–7 | fast_clock | Periods 5 and 5.6, including positive curvature limit |
| 8–9 | slow_clock | Periods 11 and 10.4, including negative curvature limit |
| 10–11 | edge_dropout | Missing channels at frames 0, 1, 7, 13 and 14 |

The separate trusted library regenerates the n and 2n validation sweeps. It reconstructs the returned vessel at all eight loads, reassembles the residual, checks endpoints, reference ordering, flow sign, pressure drops, mid-wall agreement, positive total volume, fluid bounds and solid area. It evaluates both Gauss points with the supplied cached profiles, averages paired fine cells and samples coincident pressure nodes. Geometry uses separate 2 kPa normalizations. The six errors are divided by the corresponding uncorrected discrepancy before averaging over specimens. The smallest observed denominator exceeded 1e-6. All twelve specimen checks and six axis means are mandatory. Each family contributes two equally weighted specimens to every mean.

## Isolation and controls

The verifier checks immutable source hashes, stages only required sources and both regular submissions, and runs build.sh unprivileged. The candidate library stays out of the trusted process. Each fit and each production sweep runs in a separate process with read-only sources, a 2600 MiB address-space cap, single-thread numerical libraries and aggregate RSS sampling against 3 GiB. Sampling can miss short spikes. The wrapper initializes failure outputs before running, enforces a global deadline and removes scratch files on exit. No malformed calibration inputs outside the acquisition contract are scored.

The nop run uses the untouched starter. The compiled bypass approximates expansion and Darcy flow directly without solving the coupled equilibrium. The static control solves equilibrium and rescales permeability by the median measured flow ratio while holding the other parameters fixed. The strong control differentiates local element contributions, solves the coupled equations, searches both modes, estimates gauge offsets and drift with robust least squares, trims four frames, fits a quadratic-phase harmonic and refines parameters jointly. It then computes a normalized six-field mesh correction using a linearized model and a smooth absolute loss. The additional malformed control emits wrong lengths, NaN, invalid modes and permeability, or aborts. The grader survived both aborts.

To replay from the repository root, build the environment with the tag bmebench-b-bme-121-biomechanics-a-biphasic-modeling-f:verify and run the private b-controls/run.sh with bypass, static, strong or malformed. The native jobs are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. The host CLI used its local cost-map fallback after a network warning. The verifier itself runs entirely offline.

## Native Harbor and controls

Harbor 0.28.0 used Docker with the shared main container. Both native trials had zero exceptions. The times below come from the trial verifier timestamps. Memory is sampled aggregate RSS for the unprivileged processes, including compilation.

| Run | Passed | Failed | Failed specimen families | Reward | Verify seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 18 | 0 | 0 | 1.0 | 98.645948 | 427.64 |
| nop | 0 | 18 | 6 | 0.0 | 31.523413 | 272.21 |
| bypass | 0 | 18 | 6 | 0.0 | — | 272.29 |
| static | 0 | 18 | 6 | 0.0 | — | 386.70 |
| strong | 0 | 18 | 6 | 0.0 | — | 423.88 |
| malformed | 0 | 18 | 6 | 0.0 | — | 272.49 |

The 600 s harness provides 6.08× the measured oracle time. The internal limit is 565 s.

## Normalized errors

Headroom equals 100 × (1 − oracle / ceiling). Values are rounded only for display. Maximum refers to the largest of the twelve individual scores.

| Axis | Statistic | Oracle | Strong | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|
| geometry | mean | 0.3014024873 | 415.9954372 | 0.45 | 33.02% |
| geometry | maximum | 0.4463883894 | 1677.919443 | 0.627 | 28.81% |
| flux | mean | 0.2812899643 | 596.1590894 | 0.389 | 27.69% |
| flux | maximum | 0.4246026028 | 2662.485842 | 0.592 | 28.28% |
| porosity | mean | 0.2636666297 | 1620.239185 | 0.392 | 32.74% |
| porosity | maximum | 0.3127217686 | 11649.03768 | 0.598 | 47.71% |
| pressure | mean | 0.8340761771 | 61.9813714 | 1.01 | 17.42% |
| pressure | maximum | 0.963043119 | 302.044425 | 1.24 | 22.34% |
| radial | mean | 1.00044772 | 3.847443098 | 1.26 | 20.60% |
| radial | maximum | 1.012718975 | 20.02394095 | 1.28 | 20.88% |
| hoop | mean | 0.9196219704 | 135.9327764 | 1.23 | 25.23% |
| hoop | maximum | 1.204925667 | 529.4721398 | 1.51 | 20.20% |

## Strong control by specimen

| Index | Family | Geometry | Flux | Porosity | Pressure | Radial | Hoop |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | low_cluster | 941.52316 | 615.21908 | 694.36618 | 58.140744 | 2.6998285 | 56.972115 |
| 1 | low_cluster | 159.25585 | 17.265431 | 527.50922 | 6.7994657 | 1.6751304 | 14.618441 |
| 2 | high_cluster | 13.358662 | 46.239131 | 189.49036 | 5.414995 | 0.75869386 | 26.773087 |
| 3 | high_cluster | 1647.1363 | 2662.4858 | 11649.038 | 302.04443 | 20.023941 | 529.47214 |
| 4 | reversals | 33.189535 | 109.85191 | 507.29259 | 93.867459 | 3.2373389 | 42.325398 |
| 5 | reversals | 137.28505 | 590.06354 | 401.90563 | 69.757511 | 2.4993937 | 255.29784 |
| 6 | fast_clock | 102.13292 | 238.487 | 214.50201 | 32.311839 | 2.0966814 | 138.76369 |
| 7 | fast_clock | 59.869182 | 71.134589 | 195.78741 | 20.122299 | 2.6925702 | 34.528268 |
| 8 | slow_clock | 1677.9194 | 2202.7532 | 3922.7897 | 96.46004 | 5.4568623 | 296.02244 |
| 9 | slow_clock | 26.899192 | 11.833641 | 94.28355 | 3.7397596 | 0.84741905 | 12.368382 |
| 10 | edge_dropout | 87.103466 | 263.08176 | 361.85758 | 33.454449 | 3.1545123 | 126.17249 |
| 11 | edge_dropout | 106.27246 | 325.49395 | 684.04832 | 21.66347 | 1.0269456 | 97.879026 |
