# Role A validation

## Execution and scope

The supplied ARM64 checkout contains implementable numerical source. The hardware loop depends on ROS, PyKDL and an absent motion package. This task isolates its constrained camera tracking experiment on a six-axis pivoting arm with an ideal spherical wrist and a rigid pickup. It uses simulated kinematic and optical observations. It does not reproduce the commercial manipulator, participant study, PID servo or live camera video.

The protected TrackingCost prefix comes from costComputation.py and runs the upstream transforms, angle, distance, absolute level, wrist displacement and three Huber terms for every true endpoint. The geometric cross products and pickup inverse run in geometry.py. The adapted simulator initializes those same costs from estimated poses before dispatching trajectory IK. Prefix and module hashes are checked before execution. A child imports the two extended modules and sees complete sensor arrays. The parent imports only fixed code, replays the joints, and checks 23,296 scored endpoints and 93,184 interpolated samples including endpoints. A standalone solver gets no entry point. This separation guards scoring from accidental mutation. It is not a security sandbox against hostile root code.

The independent audit.py cross-checks the five scored quantities against direct vector equations on a random off-trajectory pose sequence.

Each of 13 regimes has 16 eased wire traversals, with independent seed streams per regime and clip. Profiles vary lateral extent, depth, elevation, azimuth, pitch, tempo, protected roof height, flex, outage length and speed-modulated port vibration together. The two modalities have different failure modes including changing queue depth, false optical detections and biased tool poses. Hidden geometry and sensing use the same generator for both suites. Stress changes the seed, resampling trajectory phase, flex, timing, noise, visibility and false detections. Profiles and score caps remain fixed.

The reference compares local cross-stream differences to estimate two delay segments. A robust second-difference fit estimates slowly varying registration errors. The trajectory stage repeatedly linearizes camera errors and signed clearance in normalized joint space and solves sparse constrained quadratic programs over the entire clip. Intermediate box supports were necessary because endpoint-only clearance admitted corner cuts in development. After seven passes it allows extra corrections on clips with larger horizon residuals. Joint speed and acceleration couple the full sequence. The solver trades view and range against the nominal geometric placement and acceleration. The evaluation uses independent true geometry throughout.

## Measured margins

Margin is 100 × (limit − value) / limit. Worst is the largest regime result on each axis separately. Raw logs retain full precision. Physical guards are hard pass/fail requirements with no margin target.

| Lock and metric | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| pooled aim deg | 0.42 | 0.3428589 | 18.37% | 0.3382738 | 19.46% |
| pooled range mm | 1.15 | 0.9383018 | 18.41% | 0.928327 | 19.28% |
| pooled horizon deg | 0.0266 | 0.02158162 | 18.87% | 0.02150473 | 19.16% |
| pooled acceleration fraction | 0.324 | 0.2645649 | 18.34% | 0.2643907 | 18.40% |
| pooled placement | 3.54 | 2.887393 | 18.44% | 2.883626 | 18.54% |
| worst aim deg | 0.537 | 0.4331607 | 19.34% | 0.4350202 | 18.99% |
| worst range mm | 1.67 | 1.356108 | 18.80% | 1.391038 | 16.70% |
| worst horizon deg | 0.0335 | 0.02595992 | 22.51% | 0.02640374 | 21.18% |
| worst acceleration fraction | 0.373 | 0.304757 | 18.30% | 0.3045323 | 18.36% |
| worst placement | 4.62 | 3.770441 | 18.39% | 3.777812 | 18.23% |

| Clean run | Reward | Guard violations | Regimes passed | Verifier s | Timeout factor | Container peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 0 | 13/13 | 78.161 | 7.68× | 122.04 |
| dev2 | 1.0 | 0 | 13/13 | 55.127 | 10.88× | 122.25 |
| stress1 | 1.0 | 0 | 13/13 | 67.891 | 8.84× | 122.24 |
| stress2 | 1.0 | 0 | 13/13 | 63.950 | 9.38× | 122.29 |

Guard values below are maximum signed residuals. All must be at most 1e-8. Speed and acceleration use fractional excess over the limit, joint bounds use native joint units, side is dimensionless, and Cartesian residuals are in metres. No loss of visibility or forbidden contact occurred at the sampled instants.

| Guard | Dev | Fresh |
|---|---:|---:|
| bounds | -0.060228372 | -0.060777928 |
| speed | -0.00020000245 | -0.00020000379 |
| accel | -0.00020000758 | -0.00020000356 |
| cart | -0.0076952548 | -0.0077862132 |
| floor | -0.014742163 | -0.014781269 |
| box | -0.00018000002 | -0.00018000008 |
| side | -0.35776499 | -0.35599461 |
| range | -0.023916488 | -0.022769316 |
| fov | -0.044721966 | -0.044534553 |

All numerical results including guard extrema matched exactly between repetitions of each suite. Container peaks use cgroup memory.peak. CPU only, zero GPU allocation. All controls ran through tests/test.sh in fresh containers. The private run.sh mounts the solution, controls and tests read-only with network disabled, 2 CPUs, a 3 GiB hard memory limit and four thread caps of 2. The base image supplies every dependency. Harbor loaded task.toml successfully. The six-row interface fixture passed with the reference.

## Negative controls

| Control | Reward | Observed outcome |
|---|---:|---|
| nop | 0.0 | No estimate implementation |
| standalone_bypass | 0.0 | Separate working planner passes its own interface smoke, untouched upstream estimate fails |
| decoupled_or_static | 0.0 | Per-frame analytic IK with bounded steps fails all pooled metrics and acceleration, floor, box, proximity and field-of-view guards |
| strong_competent_baseline | 0.0 | Passes every guard, fails pooled aim and horizon |

The strong control uses robust clock segmentation, iteratively reweighted spline drift correction, a distance-preserving upper-face projection, closed-form pivot and wrist IK, a full-clip constrained differential IK projection and a second task-space linearization with repeated safety corrections. It uses the same task-space and acceleration scales as the reference. The table lists the baseline's own scores. Counts use the per-regime ceilings.

Two simultaneous failures occurred in regimes 4, 7, 10, 12.

| Regime | Aim | Range | Horizon | Acceleration | Placement | Failed axes |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.4866368 | 0.6936921 | 0.05388513 | 0.1977898 | 2.03343 | 1 |
| 2 | 0.4163577 | 0.6497538 | 0.09435725 | 0.2105929 | 2.248403 | 1 |
| 3 | 0.4057527 | 1.395878 | 0.1458146 | 0.2946276 | 3.439107 | 1 |
| 4 | 0.5427054 | 1.026296 | 0.1722324 | 0.2570723 | 3.337661 | 2 |
| 5 | 0.4467716 | 0.9209861 | 0.1337078 | 0.2638174 | 3.478891 | 1 |
| 6 | 0.413213 | 0.9774911 | 0.08913971 | 0.2603986 | 3.068935 | 1 |
| 7 | 0.5399677 | 1.425709 | 0.313265 | 0.2894295 | 3.258938 | 2 |
| 8 | 0.370887 | 0.7594026 | 0.09185725 | 0.2335493 | 3.613954 | 1 |
| 9 | 0.3848149 | 1.205028 | 0.1165606 | 0.2884647 | 3.072365 | 1 |
| 10 | 0.598046 | 1.19769 | 0.2088396 | 0.2859488 | 3.30323 | 2 |
| 11 | 0.4048863 | 1.283485 | 0.104148 | 0.3041076 | 2.946635 | 1 |
| 12 | 0.5608839 | 1.488503 | 0.3779322 | 0.3011991 | 4.2048 | 2 |
| 13 | 0.5154787 | 0.8563208 | 0.05392273 | 0.2336606 | 1.861552 | 1 |

Pooled decoupled_or_static in table order was 8.1870352, 7.4237589, 2.2534057, 2.01195, 49.209676.

Pooled strong_competent_baseline in table order was 0.46818475, 1.1024797, 0.17735596, 0.26528094, 3.0667617.

Calibration included a separate pilot reroll (2006993568). Worst-regime variation motivated extra IK passes and averaging the viewing angle in degrees as in the paper. A second pilot (3976343190) showed sensitivity to drift during outages. Added a thirteenth regime with speed-dependent high-frequency port vibration to exercise noise rejection separately from slow drift. The final validation used a new seed drawn after freezing the ceilings. Dev seed 30021. Fresh SEED = 2662235991. No frontier agent was evaluated in this authoring pass.
