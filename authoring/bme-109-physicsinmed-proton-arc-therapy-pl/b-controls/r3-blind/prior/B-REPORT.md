# Independent proton arc verification

**Needs repair.** Both the 100-trial classical planner and the archived 500-trial strategy earn full credit. This finding applies to the independent workload and its ceilings. It does not establish a defect in the repaired reference planner. The independent limits leave too much room to distinguish search quality.

## Scope and reproducibility

All six public hashes matched. Inspection found no identifying leaks, ambiguous scoring rule or user override in the authorized ARM64 physics-robotics base. The base defaults to root. This CPU task retains the upstream ATOM search and Ruckig transfer clock. A whitespace-insensitive comparison confirmed the function rename, additional exception handling and comment edits. The integrated extension evaluates real transitions before optimizing the scenario-dependent range choices.

The public files alone supplied the motion, replay and scoring definitions. I archived the inherited tests unread before writing the suite. The first complete suite was hashed before opening the solution. A subsequent domain audit found two catalogues with an 8 mm gap, allowing equality under opposite 4 mm trims. I increased only the affected first ranges to enforce a minimum nominal gap of 9 mm. The original generator and hashes remain under `b-controls/independent/preflight`. No ceilings changed. The final suite was frozen again in `b-controls/independent/freeze.sha256` and all runs repeated.

Each of 12 mandatory families contributes 1/12 of each mean. Seeds are 409367 + 113i for zero-based i. Short and long breathing periods change phase sampling. Stiff and agile gantries vary acceleration and jerk. Tight aperture and pulse surges restrict reachable speeds. Distal shift increases scenario disagreement. Phase wrap approaches one cycle and includes fully obstructed samples and integer depths. Organ shadow and organ motion change crossing costs. Dense target reaches 192 points. Full catalogue reaches 216 angles, 12 sectors and 40 options per sector.

The verifier checks the protected prefix and imports the submitted module in a fresh process per case. A separate copy of the upstream code computes the optimum and replays the submitted path. This enforces the physical integration while permitting equivalent solvers. Each replay checks the output schema, ranges, slew, reset, velocity grid, switch times, exposure widths, minimum time, midpoint phase bins, strict depth band and minimum coverage across scenarios. Eleven private negative probes were rejected. See `b-controls/independent/check.log`.

The shell initializes failure logs and cleans temporary files. Offline Docker controls run with two CPUs and 3 GiB. The grader samples process group RSS every 40 ms and has a 585 s internal cutoff. Sampling can miss transients or double-count shared pages. Shared root execution cannot isolate malicious system changes. No GPU is required.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Verify s | Timeout multiple |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 12 | 0 | 0 | 41.478128 | 14.47× |
| nop | 0.0 | 0 | 12 | 0 | 1.554263 | 386.04× |

## Offline controls

The static planner chooses short low-MU windows and exact speeds with zero trims. The standalone replacement compiles but removes the protected library. The strong planner caches Ruckig edges, solves the speed lattice by dynamic programming, replays midpoint phases and optimizes the worst normalized loss with sector mutations, block shifts and single-layer coordinate descent. The archived variant uses 500 trials instead of 100. Scripts are in `b-controls`, with the current runner and raw outputs under `independent`.

| Run | Pass | Fail | Reward | Mean ratios in contract order |
|---|---:|---:|---:|---|
| nop | 0 | 12 | 0.0 | unscored |
| bypass | 0 | 12 | 0.0 | unscored |
| static | 3 | 9 | 0.0 | 0.56416535, 2.76936037, 0.38697487, 0.63094691 |
| strong | 12 | 0 | 1.0 | 0.15664782, 0.15197601, 0.35136392, 0.60972315 |
| multistart | 12 | 0 | 1.0 | 0.15606388, 0.15727516, 0.34462987, 0.59710938 |
| previous_oracle | 12 | 0 | 1.0 | 0.12846778, 0.03290035, 0.29827843, 0.60721364 |
| oracle | 12 | 0 | 1.0 | 0.08223689, 0.06440230, 0.33931884, 0.61956368 |

## Headroom and discrimination

Harbor and offline oracle losses matched exactly. Margins equal one minus the observed ratio divided by its applicable cap. Per-case ratios must be at most 1 and means at most 0.97. The minimum coverage floor is 1. The timing equality and all validity checks are mandatory.

| Axis | Raw cap | Oracle max ratio | Case margin | Oracle mean | Mean margin | Strong max ratio | Archived max ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cold | 0.67 | 0.23239790 | 76.76% | 0.08223689 | 91.52% | 0.37910450 | 0.33892677 |
| Hot | 0.67 | 0.10817796 | 89.18% | 0.06440230 | 93.36% | 0.22805334 | 0.35008598 |
| Burden | 1.3 | 0.53134430 | 46.87% | 0.33931884 | 65.02% | 0.55561737 | 0.53809876 |
| Excess seconds | 80.0 | 0.82065541 | 17.93% | 0.61956368 | 36.13% | 0.79965587 | 0.78194211 |

Minimum oracle coverage was 6.77989627. Maximum sampled RSS was 173.48 MiB.

Raw losses below follow cold, hot, burden, excess seconds. All rows have ceilings 0.67, 0.67, 1.3, 80. Full precision appears in the JSON logs.

| Family | Oracle | Strong | Archived 500 |
|---|---|---|---|
| short_cycle | 0.02917601, 0.04242056, 0.41767296, 47.37431195 | 0.07112177, 0.10696279, 0.45254900, 46.48690364 | 0.10397327, 0.16811921, 0.41561072, 44.89190867 |
| long_cycle | 0.04999757, 0.03923480, 0.31709930, 49.49845670 | 0.25400001, 0.15279574, 0.41343583, 45.35579250 | 0.13393652, 0.23455761, 0.34909994, 44.76860755 |
| stiff_gantry | 0.05214411, 0.02878428, 0.38878540, 58.39764373 | 0.06051422, 0.07696775, 0.36907406, 59.14448200 | 0.06333621, 0.05972016, 0.39090273, 57.32953092 |
| agile_gantry | 0.15570659, 0.06866013, 0.42225663, 26.03458190 | 0.09431490, 0.09965975, 0.42072689, 26.08575206 | 0.09431490, 0.09965975, 0.42072689, 26.08575206 |
| tight_aperture | 0.03393971, 0.03732776, 0.39553000, 61.10845952 | 0.09695330, 0.09054016, 0.42968125, 62.06287687 | 0.09399127, 0.05491082, 0.40597706, 61.04174380 |
| workload_surge | 0.04851596, 0.02959577, 0.35702733, 65.65243267 | 0.05775502, 0.09618377, 0.35599106, 63.97246970 | 0.10577195, 0.12110516, 0.40087539, 62.55536861 |
| distal_shift | 0.04164747, 0.03102931, 0.36030034, 47.00157915 | 0.03830066, 0.06182301, 0.34320852, 48.15644952 | 0.05372888, 0.03182399, 0.37255443, 46.76323010 |
| phase_wrap | 0.03467034, 0.04948178, 0.39974502, 44.57567985 | 0.09251837, 0.07783859, 0.38793235, 38.86837231 | 0.09251837, 0.07783859, 0.38793235, 38.86837231 |
| organ_shadow | 0.04160574, 0.02641267, 0.69074759, 42.53267550 | 0.07583457, 0.09187773, 0.72230258, 44.52112914 | 0.05873218, 0.07103399, 0.69952839, 44.78528395 |
| organ_motion | 0.05573263, 0.07247924, 0.56350931, 44.28262533 | 0.08259527, 0.10373213, 0.58583996, 43.54874212 | 0.12212483, 0.12924202, 0.57796689, 41.73405658 |
| dense_target | 0.05960952, 0.04526106, 0.41131662, 44.74722780 | 0.10845947, 0.12669918, 0.44143048, 46.45864589 | 0.10524424, 0.07967451, 0.39594594, 43.72853533 |
| full_catalogue | 0.05843897, 0.04710713, 0.56938332, 63.57546140 | 0.22708094, 0.13680649, 0.55910517, 60.67261211 | 0.22708094, 0.13680649, 0.55910517, 60.67261211 |

For the next blind run, calibrate case-specific ceilings with an independent feasible planner before freezing. Require both classical controls to fail on multiple regimes while retaining the required oracle margins.
