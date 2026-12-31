# Role A verification

## System

This is offline point tracking on complex-speckle ventricular phantoms. Material coordinates deform under a delayed asymmetric contraction and regional loss of shortening. The image generator inversely warps complex fields and applies time-varying scattering, acoustic shadow, probe translation and rotation, transient coupling losses, log compression and noise. Each regime has four separately seeded anatomies, acquisitions and annotation times. The 12 rows of tests/phantom.py vary contraction, lag, local motion deficit, drift, turnover, shadow, noise, geometry and resolution jointly. There are no hospital examples or checkpoints.

The CPU front end is pinned by digest. Its actual sampled neighbourhoods and four-dimensional pair volumes are the only observations given to the two submitted components. The engine adds their residuals and resamples at each of four rounds. The judge launches a separate observation-only process, then derives all errors from returned paths and its own material coordinates. See PROVENANCE.md for extraction sites and attribution. This is a numerical replacement for learned encoding and joint refinement. Training and published clinical performance are outside the task.

The reference scores offset diagonals, estimates subpixel modes, infers unreliable frames from both incident edges and fits multiple temporal baselines simultaneously. Robust weighted least squares couples velocity curvature along the wall, spatial deformation and acceleration with a pinned query and banded factorization. More temporal smoothing can erase rapid motion. Too little spatial coupling inflates strain and strain-rate errors. Excessive spatial constraints suppress real regional differences.

## Verification

The private check-offline script runs the specified task image offline with two CPUs, all four thread variables set to two, no GPU, automatic removal and a 3 GiB cgroup limit. No learned parameters or model weights entered these runs. Development uses seeds 317456–317503. The same-distribution validation uses three disjoint 48-clip batches starting at 6777124, 6218252 and 4579504, derived from the first six hex digits of SHA-256 of the task ID alone and with suffixes `:2` and `:3`. The first batch gave unusually low global errors. I extended the check to three batches and retained every result. The separate stress cohorts use suffixes `:4` and `:5`, starting at 2535664 and 7610051. Both raise electronic noise SD by 0.7 intensity units and shadow depth by 0.05. The numerical reference was frozen before these checks.

The early single-axis regime checks had excess slack on some clinical errors. After measuring cohort 4 I tightened the pooled function and rate limits and changed two regime checks to joint quadratic ceilings. These bound regional and global deformation together, and rate and velocity together. Cohort 5 passed but left just 2.5% on the old separate function limit. I retained all six pooled ceilings, combined strain, function and velocity under one regime check, and removed the redundant standalone regime limit on function. That left five per-regime checks. Prospective stress uses disjoint batches starting at 12608842 and 2568269 (suffixes `:6` and `:7`) with the same harder imaging conditions as cohorts 4 and 5. Both batches were generated after the final contract and reference were frozen. I added batch 7 after the first held-out run gave 28.66% headroom on longitudinal function. No batch was discarded. All batches must independently clear the pass limits on both runs. All release measurements used the same judge with only a different seed for stress, plus the acquisition changes in stress-phantom.py. Runtime includes interpreter startup. Memory is cgroup memory.peak.

| Run | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 57 | 10.53× | 718.4 |
| dev2 | 1.0 | 58 | 10.34× | 718.6 |
| stress4-1 | 1.0 | 58 | 10.34× | 714.0 |
| stress4-2 | 1.0 | 76 | 7.89× | 716.8 |
| stress5-1 | 1.0 | 60 | 10.00× | 716.8 |
| stress5-2 | 1.0 | 75 | 8.00× | 715.7 |
| stress6-1 | 1.0 | 59 | 10.17× | 715.2 |
| stress6-2 | 1.0 | 56 | 10.71× | 715.9 |
| stress7-1 | 1.0 | 61 | 9.84× | 715.3 |
| stress7-2 | 1.0 | 74 | 8.11× | 716.8 |

Headroom is 100 × (ceiling − error) / ceiling. Development covers 48 clips. Prospective stress covers two complete 48-clip runs with equal weight. Worst uses the largest individual four-clip check across all 12 development or 24 prospective checks per metric. The regime columns include the two joint scores computed from regime means.

| Lock | Error | Limit | Dev | Margin | Prospective stress | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Position | 1.15 | 0.923350 | 19.71% | 0.916589 | 20.30% |
| Pooled | Tolerance loss | 0.185 | 0.148409 | 19.78% | 0.146739 | 20.68% |
| Pooled | Velocity | 0.122 | 0.099298 | 18.61% | 0.098421 | 19.33% |
| Pooled | Regional strain | 1.8 | 1.470916 | 18.28% | 1.431924 | 20.45% |
| Pooled | Longitudinal function | 0.815 | 0.688767 | 15.49% | 0.611086 | 25.02% |
| Pooled | Global strain rate | 2.68 | 2.251834 | 15.98% | 2.139487 | 20.17% |
| Worst | Position | 1.42 | 1.180423 | 16.87% | 1.167705 | 17.77% |
| Worst | Tolerance loss | 0.255 | 0.212796 | 16.55% | 0.210860 | 17.31% |
| Worst | Velocity | 0.14 | 0.115771 | 17.31% | 0.114945 | 17.90% |
| Worst | Joint strain | 1.0 | 0.811786 | 18.82% | 0.836257 | 16.37% |
| Worst | Joint rate | 1.0 | 0.811322 | 18.87% | 0.788211 | 21.18% |

Five pooled axes and all five worst-regime axes have 15–24% headroom across the prospective stress suite. Longitudinal function has 25.02% pooled headroom there and exceeds 28% in batch 6 alone. It was the most variable of the six pooled metrics. Development meets the 15–24% band on all eleven checks. No further thresholds were tuned on the prospective data.

### Stress batches

Every stress batch has its own independent pass requirement. The target margin is a calibration diagnostic. Below are all individual margins in the order of the table above. Batches 4 and 5 contributed to calibration. Batches 6 and 7 are held out.

| Batch | Pooled margins (%) | Regime margins (%) |
|---|---|---|
| 4 | 20.79, 21.23, 18.69, 20.67, 23.71, 23.54 | 21.37, 20.60, 15.53, 23.56, 22.90 |
| 5 | 21.35, 22.30, 19.06, 19.58, 15.15, 16.39 | 23.05, 20.60, 19.62, 15.66, 19.47 |
| 6 | 20.87, 22.22, 19.32, 20.43, 28.66, 21.57 | 17.77, 17.31, 19.20, 16.37, 21.18 |
| 7 | 19.73, 19.14, 19.33, 20.46, 21.38, 18.76 | 19.70, 19.21, 17.90, 21.19, 24.28 |

### Earlier same-distribution validation

These earlier validation and calibration batches used the identical reference and measurement formulas. Here the final inequalities are reapplied to their logged regime means (rounded to seven decimals). Some individual margins lie outside the target range. These batches are retained here so the spread is visible. All values below are percentages of the respective limits in metric order.

| Batch | Pooled headroom | Worst headroom |
|---|---|---|
| fresh1 | 23.41, 26.12, 20.69, 23.78, 38.19, 32.40 | 25.96, 28.23, 20.20, 28.59, 30.04 |
| cohort2-1 | 21.23, 22.50, 19.67, 20.56, 26.46, 23.54 | 13.14, 7.44, 17.10, 17.19, 20.24 |
| cohort3-1 | 20.85, 21.85, 19.75, 22.86, 19.58, 21.29 | 12.88, 8.45, 19.61, 16.75, 23.22 |

All ten release reference runs passed all 48 clips, 12 regime checks, 4 rounds of update validation per clip and final physical constraints. Discrete conditions have zero allowed violations. Physical extrema below list length ratio, maximum ratio, step size and projected edge ratio.

```
dev1 physical minima [0.68773197 1.01351065 1.88853788 0.68754929] maxima [0.98670778 1.46843805 4.32396507 0.98666309]
stress4-1 physical minima [0.64416932 1.01538698 1.77452259 0.64276958] maxima [0.97735424 1.44994377 4.18629741 0.97735075]
stress5-1 physical minima [0.62408831 1.01001246 1.92895324 0.62115551] maxima [0.98360905 1.47293164 4.27366054 0.98359138]
stress6-1 physical minima [0.6812191  1.01273588 1.80793966 0.68113843] maxima [0.98310751 1.45740364 4.27204513 0.98310572]
stress7-1 physical minima [0.68553604 1.01177704 1.65704565 0.68348897] maxima [0.97865769 1.44602429 4.30182455 0.97847756]
```

## Controls

Pooled vectors follow the metric order above. Individual rows, failed indices and safety outcomes are in final/.

| Control | Reward | Pooled errors | Regimes failing ≥2 axes |
|---|---:|---|---|
| nop | 0.0 | 13.988992, 0.936181, 1.184267, 10.584874, 16.655568, 43.671829 | 12 |
| standalone_bypass | 0.0 | 13.988992, 0.936181, 1.184267, 10.584874, 16.655568, 43.671829 | 12 |
| decoupled_or_static | 0.0 | 11.152632, 0.574513, 5.451313, 31.736793, 15.641152, 340.662949 | 12 |
| multiscale_integrator | 0.0 | 3.520909, 0.462321, 0.580409, 4.574427, 3.352680, 15.950250 | 12 |
| strong_competent_baseline | 0.0 | 1.173360, 0.216530, 0.158526, 1.658799, 0.781012, 3.687053 | 10 |

Strong control multi-axis failures occurred in regimes [2, 4, 5, 6, 7, 8, 9, 10, 11, 12]. The velocity ceiling and joint rate lock overlap. The strong control also exceeded both pooled localization limits, pooled velocity and pooled global strain rate. All of its physical checks passed.

The untouched starter holds all points fixed. The bypass installs an independent bidirectional pyramidal optical-flow predictor and leaves the required modules untouched. The engine never dispatches to that predictor. Independent two-scale query matching omits joint reasoning. The multiscale integrator shares the reference subpixel encoder, combines scales by confidence, fits robust spatially smoothed velocities, integrates in both directions from the query and corrects drift from direct and longer links. The strongest version additionally detects unreliable velocity pairs and interpolates from reliable neighbouring increments.

In initial calibration without acoustic interruptions the multiscale integrator earned 1.0. That version was rejected. The final acquisitions exercise missing evidence at moving phases and the reference fits long and short constraints together. No control is weakened to obtain a failure. Only the final logs in final/ correspond to the released thresholds.

The private invariants.py checks metric equality at the tolerance boundary, a collapsed edge, known uniform shortening with tied minima, the axis order of a translated feature and zero padding. See evidence/units.log. The public smoke checks shapes and anchor handling on a single tiny translation. Harbor's task parser accepted the CPU manifest. Anonymity and hashes are recorded in PUBLIC-HANDOFF.md. No claims about an unrun frontier-agent trial are implied.
