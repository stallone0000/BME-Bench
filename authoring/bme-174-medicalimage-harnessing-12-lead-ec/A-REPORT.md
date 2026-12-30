# A verification record

## Scope and implementation

T06_CPS. CPU-only ventricular reconstruction in the arm64 physics-robotics image. The task preserves the second inference stage of the paper. Synthetic meshes replace MRI, prescribed activation maps replace an initial QRS fit, and a voltage table substitutes for offline ionic simulations. These synthetic perturbations measure tissue duration and paced waveforms. They have no clinical dose interpretation. The scope excludes whole-heart monodomain translation and clinical validation.

A closed circumferential wall with a tapered lumen, rotating local fibre triads and endocardial activation sources provides 216–252 nodes and 720–840 tetrahedra. Each cohort varies geometry, excitation sites, challenge response, electrode positions and correlated contact interference. Four paced recordings constrain a common baseline and a heterogeneous response to a stronger fifth challenge. The two fields contain regional changes on the same four unknown overlapping patches. A duration error may cancel at a recorded level while reversing the error at full challenge. The edge and electrode criteria penalize both excessive spatial averaging and fitting artifacts as tissue detail.

The immutable pipeline constructs the real trimmed SimulationGeometry smoothing weights, repacks the template through ElectrophysiologyAPDmap.generate_node_apd, and builds PseudoEcgTetFromVM element transforms and electrode vectors. The two method extensions are invoked on those instances. The grader checks SHA-256 of the fixed code and rejects either unchanged starter module. It never imports a participant module into the score process. Only fixed-length float64 output crosses back. Replacing the solver with a standalone package and leaving the pipeline untouched fails. The source checks enforce integration at the API boundary. They are not a security sandbox against arbitrary root code.

The oracle transports lead fields backwards through the row-normalized spatial operator. Its piecewise exact derivatives include both fields, temporal whitening, channel unmixing and offset elimination. Robust iterations transition from Huber weighting to a contaminated-normal model. Joint region elimination uses the local profiled Hessian, followed by candidate support swaps and a sign-conditioned amplitude refit. A separate verifier assembles gradients from homogeneous shape coordinates, applies simultaneous forward averaging directly to voltage suffixes, and independently recomputes all five signals.

Private audit results in results/audit.log cover 12 extra phantoms, finite-difference sensitivities, the duration endpoints, constant voltages and row sums. Maximum direct vs transported replay error there was below 1e-12. The separate fault probes in results/mutations.log scored 0.0 for a left-exclusive smoothing clock, reversed limb lead I, nonfinite duration and negative prolongation. There is one public shape-only smoke fixture. No online or GPU dependency is used.

## Verification

Build from the task root with `docker build -t bmebench-a-bme-174-medicalimage-harnessing-12-lead-ec:dev environment`. Private `benchmark.sh oracle 19284 dev1` and analogous runs mount the solution and controls read-only, use a fresh container with --rm, --network none, --cpus 2 and a 3 GiB memory and swap ceiling, then invoke the actual test.sh. The default grader seed is 19284. Development calibration also used a separate pilot seed 917364821. The independent check used 3807219604 after setting the caps. Every draw uses a fresh generator keyed by seed, family and replicate. Each suite has 600 phantoms and 3,000 beat replays. The log digest covers every ordered per-case five-vector before aggregation.

During a first full run, the uncached verifier needed 104.962 and 121.115 seconds for development, 102.876 and 114.371 seconds for stress. The final verifier caches only geometry-dependent arrays within each case. The travel matrix used for prescribed activation is distinct from its normalized smoothing copy. Every clean signal, including candidate replay, still uses direct voltage propagation. Neither the trials nor any threshold changed. The raw pre-optimization logs are in results/uncached. All per-subject error digests were identical before and after this change for both oracle suites and both quantitative controls.

| Run | Reward | Seconds | Timeout ratio | Peak MiB (cgroup) | Max replay error | Digest |
|---|---:|---:|---:|---:|---:|---|
| dev1 | 1.0 | 94.557 | 6.35× | 84.53 | 1.2e-13 | 55889460d3bf26cabbc59bf9a4931f25a7069208e1a4ff114e44400346a4a225 |
| dev2 | 1.0 | 103.461 | 5.80× | 84.40 | 1.2e-13 | 55889460d3bf26cabbc59bf9a4931f25a7069208e1a4ff114e44400346a4a225 |
| stress1 | 1.0 | 96.769 | 6.20× | 85.13 | 1.15e-13 | 441b42558aecbab3165bc7adece3e7d1f3f6752c2b32d04928005157bf65340f |
| stress2 | 1.0 | 101.504 | 5.91× | 84.51 | 1.15e-13 | 441b42558aecbab3165bc7adece3e7d1f3f6752c2b32d04928005157bf65340f |

## Continuous limits

Headroom is 100 × (limit − measured error) / limit. Each pooled result is the arithmetic mean of the 600 subject RMS values. Each worst result is the largest of the twelve family means. Exact numbers are in the raw logs. Schema, integration, finite outputs, duration ranges and the absolute replay tolerance of 1e-7 are pass/fail invariants. Both runs of each suite passed all of them on all 600 cases.

| Lock | Error | Limit | Dev | Dev margin | Unseen | Unseen margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | D (ms) | 0.247 | 0.204812 | 17.08% | 0.207078 | 16.16% |
| pooled | R (ms) | 0.667 | 0.550025 | 17.54% | 0.563208 | 15.56% |
| pooled | edge (ms) | 0.52 | 0.430442 | 17.22% | 0.433578 | 16.62% |
| pooled | observed (milliunits) | 3.1 | 2.543572 | 17.95% | 2.566113 | 17.22% |
| pooled | held (milliunits) | 7.84 | 6.380661 | 18.61% | 6.486144 | 17.27% |
| worst | D (ms) | 0.362 | 0.302484 | 16.44% | 0.295831 | 18.28% |
| worst | R (ms) | 0.935 | 0.767135 | 17.95% | 0.769201 | 17.73% |
| worst | edge (ms) | 0.724 | 0.600195 | 17.10% | 0.562270 | 22.34% |
| worst | observed (milliunits) | 3.99 | 3.341602 | 16.25% | 3.044452 | 23.70% |
| worst | held (milliunits) | 9.92 | 7.645516 | 22.93% | 7.876548 | 20.60% |

## Mechanical controls

The static model uses the supplied nominal and reserve maps with the full forward operator. The standalone control installs a complete working solution in a separate tree. The strong alternative shares the exact forward and sensitivity engine, channel and temporal whitening, nuisance offset projection and robust nonlinear iterations. It runs 18 joint group-penalized IRLS updates, chooses the four strongest paired modes, then uses 10 debiasing updates with the supplied amplitude scales. This is a competitive implementation with access to the same physical model and priors. No output is deliberately perturbed.

| Control | Reward | Pooled D | R | Edge | Observed | Held | Families failing ≥2 local limits |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | unchanged core | — | — | — | — | preflight |
| standalone_bypass | 0.0 | unchanged core | — | — | — | — | preflight |
| decoupled_or_static | 0.0 | 9.424985 | 7.211212 | 8.251343 | 348.447468 | 381.519004 | 12/12 |
| strong_competent_baseline | 0.0 | 0.667075 | 1.205343 | 1.033159 | 5.416565 | 13.397985 | 10/12 |

decoupled_or_static took 38.055 s, used 75.65 MiB at peak and passed consistency with maximum absolute difference 1.35e-13.
strong_competent_baseline took 104.044 s, used 83.39 MiB at peak and passed consistency with maximum absolute difference 1.32e-13.

### Family detail

Vectors follow the order D, R, edge, observed, held. The last column counts failed family ceilings on the strong control. Conditions are listed in the same order as REGIMES in the private generator. The four entries in the configuration are angular resolution, wall twist in radians, electrode shift in mm and noise correlation.

| Family | Configuration | Dev | Unseen | Strong | Failed axes |
|---|---|---|---|---|---:|
| 1 | 12, 0.21, -8, 0.83 | 0.1924, 0.5274, 0.4060, 2.4012, 6.4605 | 0.2107, 0.5522, 0.4644, 2.3993, 6.2082 | 0.4437, 0.9266, 0.7737, 3.8150, 9.9864 | 3 |
| 2 | 13, -0.33, 15, 0.91 | 0.2923, 0.7671, 0.5528, 2.5930, 6.2823 | 0.2897, 0.7497, 0.5623, 2.6369, 5.9220 | 1.0219, 1.5116, 1.1666, 5.4870, 11.8672 | 5 |
| 3 | 14, 0.39, 8, 0.79 | 0.1379, 0.3844, 0.3253, 2.0326, 5.5367 | 0.1421, 0.3924, 0.2952, 2.1415, 5.2574 | 0.2770, 0.6491, 0.5091, 3.4053, 7.7974 | 0 |
| 4 | 12, -0.18, -18, 0.88 | 0.2896, 0.7088, 0.6002, 3.3416, 7.5978 | 0.2070, 0.5918, 0.4380, 2.9508, 7.1568 | 0.9911, 1.7334, 1.5099, 8.2575, 15.8099 | 5 |
| 5 | 14, 0.28, 21, 0.95 | 0.1590, 0.4656, 0.3746, 2.8812, 7.6455 | 0.1386, 0.4497, 0.3299, 3.0260, 7.8765 | 0.5791, 1.0157, 0.9864, 6.5391, 16.8056 | 5 |
| 6 | 13, -0.41, -5, 0.73 | 0.1215, 0.3544, 0.2402, 2.1579, 5.3460 | 0.1215, 0.3297, 0.2418, 2.1364, 5.6203 | 0.2286, 0.5356, 0.3726, 3.3257, 7.7473 | 0 |
| 7 | 14, 0.16, -14, 0.89 | 0.3025, 0.6877, 0.5656, 2.5353, 6.0564 | 0.2642, 0.7301, 0.5513, 2.5480, 6.6567 | 0.7608, 1.2553, 1.0446, 4.1700, 9.0661 | 4 |
| 8 | 12, 0.42, 20, 0.77 | 0.1346, 0.3830, 0.3011, 2.1060, 5.1515 | 0.2147, 0.5120, 0.5095, 2.5644, 6.9455 | 0.4553, 0.8283, 0.7623, 5.2705, 12.2823 | 4 |
| 9 | 13, -0.27, 4, 0.92 | 0.1878, 0.5882, 0.4475, 2.9807, 7.5818 | 0.2236, 0.6224, 0.4527, 3.0445, 7.5041 | 0.8548, 1.7736, 1.5736, 7.6594, 22.4230 | 5 |
| 10 | 12, 0.35, 14, 0.81 | 0.2052, 0.5464, 0.4312, 2.3691, 5.9662 | 0.2319, 0.5936, 0.4487, 2.4354, 6.2168 | 0.7929, 1.3386, 1.2252, 5.4114, 12.8027 | 5 |
| 11 | 14, -0.38, -20, 0.94 | 0.2720, 0.7557, 0.5744, 2.8727, 7.3195 | 0.2958, 0.7692, 0.5246, 2.7769, 6.7095 | 1.0247, 1.7919, 1.4186, 5.8218, 13.7971 | 5 |
| 12 | 13, 0.23, -9, 0.76 | 0.1630, 0.4314, 0.3464, 2.2516, 5.6237 | 0.1452, 0.4656, 0.3847, 2.1334, 5.7597 | 0.5751, 1.1044, 1.0552, 5.8359, 20.3908 | 5 |

These are Docker measurements on the ARM64 host. No claim is made about a blind participant success rate. The task is ready for independent adversarial review.
