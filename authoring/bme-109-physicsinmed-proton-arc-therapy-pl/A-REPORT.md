# Role A verification after independent review

B's uniform ceilings allowed all three reported planners through. This repair keeps all 12 independent inputs, including seeds 409367 + 113i, ordered windows, machine parameters, motion fields, goals and safety floors. Only the four input budgets vary from the archived generator. The public pooled cap changes from 0.97 to 0.94. Every case ratio must also be at most 1.

## Physical execution

Each candidate must enter through the extension in trajectory.py. The protected upstream velocity graph and offline Ruckig transfers are replayed separately in tests/motion.py and tests/grade.py. A sector change alters switch gaps, minimum-time speeds and midpoint phases downstream. These determine moving WET hits and organ crossings across three uncertainty fields. Energy trims are shared across scenarios and coupled by a slew bound. This is geometric planning on synthetic anatomy, with no dose or patient claims.

The reference builds transition matrices with the upstream operator. It searches 30 generations of sector combinations, computes the speed path, then updates exact scenario losses for slew-feasible trim blocks. Shortlisted geometries get 1,800 annealing proposals and finalists get 18,000. The release solver adds 3,500 proposals per finalist against the supplied normalized budgets. No case IDs, expected outputs or stored plans enter the solver.

## Calibration

The fixed pilot in round3/pilot uses the exploration stage alone with a weighted raw objective independent of limits. Its independently replayed feasible losses divided by 0.79 and rounded to 4, 4, 3 and 1 decimal places yield the frozen thresholds. See round3/calibrate.py and round3/freeze.sha256. This establishes a feasible witness, without asserting global optimality. A different suite requires recalibration and control runs before comparison.

Headroom is one minus the maximum ratio for individual ceilings and one minus the mean ratio divided by 0.94 for pooled ceilings.

| Axis | Maximum | Case margin | Mean | Pooled margin |
|---|---:|---:|---:|---:|
| cold | 0.7911289 | 20.89% | 0.7901727 | 15.94% |
| hot | 0.7908063 | 20.92% | 0.7897341 | 15.99% |
| burden | 0.7908333 | 20.92% | 0.7901696 | 15.94% |
| excess | 0.7908575 | 20.91% | 0.7900090 | 15.96% |

| Family | Cold | Hot | Burden | Excess | Minimum coverage |
|---|---:|---:|---:|---:|---:|
| short_cycle | 0.78990 | 0.78904 | 0.79005 | 0.79049 | 7.92701 |
| long_cycle | 0.78959 | 0.79015 | 0.79059 | 0.78963 | 7.71956 |
| stiff_gantry | 0.79038 | 0.78904 | 0.78968 | 0.79055 | 7.87975 |
| agile_gantry | 0.78862 | 0.79081 | 0.79054 | 0.79086 | 9.09099 |
| tight_aperture | 0.79015 | 0.78910 | 0.79021 | 0.79005 | 7.91024 |
| workload_surge | 0.79055 | 0.78922 | 0.79083 | 0.79029 | 8.69683 |
| distal_shift | 0.79113 | 0.79034 | 0.78957 | 0.78972 | 7.75468 |
| phase_wrap | 0.79058 | 0.78935 | 0.78981 | 0.78954 | 7.62079 |
| organ_shadow | 0.79109 | 0.78921 | 0.79028 | 0.78925 | 6.69094 |
| organ_motion | 0.78991 | 0.78967 | 0.79045 | 0.78973 | 7.44044 |
| dense_target | 0.78939 | 0.79018 | 0.78995 | 0.79015 | 8.55814 |
| full_catalogue | 0.79079 | 0.79070 | 0.79006 | 0.78985 | 11.96442 |

All 12 cases in each oracle run meet the hard floor of 1, exact schema and protected prefix, discrete grid and zero endpoints, positive descending ranges, strict sector resets, trim magnitude ≤4 mm and adjacent change ≤1 mm, switch and exposure constraints, and minimum time within 1 microsecond. These are validity checks without a tradeable margin.

## Clean ARM64 Docker results

The image bmebench-a-bme-109-physicsinmed-proton-arc-therapy-pl:dev was built from environment/Dockerfile. Each run used a fresh auto-removed container with networking disabled, two CPUs, 3 GiB memory and no GPU. Time covers test.sh. Peak is the container cgroup high-water mark including compilation. Ratios are in contract order. Multi counts cases exceeding at least two individual ceilings before pooling.

| Run | Reward | Pass | Fail | Multi | Mean ratios | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---|---:|---:|
| oracle1 | 1.0 | 12 | 0 | 0 | 0.790173, 0.789734, 0.790170, 0.790009 | 72.619 | 144.8 |
| oracle2 | 1.0 | 12 | 0 | 0 | 0.790173, 0.789734, 0.790170, 0.790009 | 73.810 | 150.0 |
| nop | 0.0 | 0 | 12 | 0 | entry failed | 1.212 | 70.8 |
| standalone_bypass | 0.0 | 0 | 12 | 0 | entry failed | 1.206 | 70.5 |
| decoupled_or_static | 0.0 | 0 | 12 | 12 | 12.651157, 45.280846, 0.977625, 1.151124 | 1.755 | 72.0 |
| strong_competent_baseline | 0.0 | 0 | 12 | 9 | 1.443196, 1.441140, 0.882824, 0.938231 | 12.361 | 150.0 |
| strong | 0.0 | 0 | 12 | 12 | 2.045510, 2.072897, 0.880323, 0.989172 | 11.771 | 80.0 |
| multistart | 0.0 | 0 | 12 | 12 | 1.684083, 1.672163, 0.906703, 0.965779 | 44.149 | 81.4 |
| previous_oracle | 0.0 | 0 | 12 | 1 | 2.371428, 0.578744, 0.719008, 0.771908 | 38.147 | 145.7 |

Both oracle runs produced exactly equal loss, minimum, time and ratio vectors for all 12 cases. The slower verification leaves 8.13× timeout headroom.

Nop leaves the starter untouched. The standalone bypass installs a separate Ruckig planner without implementing the required entry. Static selects by window length with exact speeds and zero trims. The compiled strong baseline uses cached motion, eight starts, sector replacement with phase-aware warm starts and coordinate polishing against all four ratios. Strong and multistart reproduce B's 100 and 500 trial searches. The archived previous oracle anneals under fixed raw weights. All five integrated controls returned mechanically replayable results. The previous oracle incurred excessive cold loss in every family, even while its mean hot, crossing and time ratios stayed below the pooled limit.

Individual ceiling failures below precede pooled checks. C, H, B and T indicate cold, hot, crossing and excess time. A dash means the individual ceilings held.

| Family | Compiled strong | Strong | Multistart | Previous oracle |
|---|---|---|---|---|
| short_cycle | C | CH | CH | C |
| long_cycle | CH | CH | CH | C |
| stiff_gantry | CHT | CHT | CHT | C |
| agile_gantry | CH | CHT | CHT | C |
| tight_aperture | CH | CHT | CH | C |
| workload_surge | CH | CH | CH | C |
| distal_shift | – | CHT | CHT | C |
| phase_wrap | CHB | CH | CB | C |
| organ_shadow | H | CHBT | CHT | C |
| organ_motion | CH | CHT | CH | C |
| dense_target | CH | CH | CHT | C |
| full_catalogue | CH | CH | CH | CH |

## Reproduction

Build the environment with the image tag specified in round3/run. Run round3/run with each table name from this directory. The control sources are in a-controls. Each run directory stores raw results.json, output.log, reward.txt, ns and peak. Run round3/validate for the protected library replay probes, 12 catalogue checks, three isolated aggregation checks and the integrated smoke. All 11 malformed or physically invalid plans were rejected. The aggregation probes reject pooled-only and individual-only violations and accept the valid combination. See round3/validation.log.

The container cap enforces memory during these trials. The verifier's sampled RSS may miss transients. Shared root execution does not provide isolation from deliberate verifier tampering. No frontier agent trial was performed in this repair.
