# Role A commissioning report, Round 1

**bme-118-icra-a-synergistic-framework-for-l** · T09_BRB · physics-robotics · linux/arm64

## Recovery of the actual winner

The two modules in a-controls/r0_winner come from the recorded session for the supplied successful trial ending in yyRVfTB. I started from the matching Round 0 public modules and applied the 18 recorded patches in order. Its installer copies both files verbatim. The pre-change Docker replay scored 1.0. Its entire results.json equals the Harbor reference (SHA-256 e053f0b67fa645b6f66d49230f06a40c964ffc30747150ebd0b59466ba84faa2). The log, original result and byte comparison are r1/winner-round0.log, r1/r0-reference.json and r1/identity.py. See r1/notes.md and r1/qualification.md for the replay shell, rejected versions and validation design.

The winner fits gain and backlash, filters force with multiple dynamics, forecasts the shaft over 14 steps and optimizes setpoints with segment clearance and a local restoration step. Its original hooks still execute. All 14 target and zone rows now carry only the setpoint at the start of the current interval. Extra rows contain no future information. The estimator's transmission assumption misses cross-section displacements and guide relaxation. The controller receives no advance notice of path curvature and its objective omits distal pointing and cumulative heat. Its Round 1 failure is measured over completed physical runs.

## System and task boundary

The hash-checked parent runs the exported prior and firmware, recomputes the drive from each submitted backbone, and advances the upstream loaded rod by cold boundary solves with 40 integration steps per section. Both mechanical kernels and the deployed coefficients match the pinned checkout byte for byte. See PROVENANCE.md for the mapping. The fixture isolates gain and play from the installed guides. A nine-channel relaxation state then couples axial and transverse commands across cable pairs. The resulting backbone simultaneously determines marker observations at the next sample, the tip, the sight line, and clearance to the two protected structures.

Each protected region stores its own temperature and irreversible exposure from approach onward. Temperature can fall while accumulated exposure persists. Its buffer expands with accumulated exposure. The thermal quantities are normalized phantom indices without clinical calibration. Safety uses all 30 closed segments, stable sphere identities and independent caps. The robot cannot trade one region's dose against the other's. A single violation is fatal to reward even if subsequent samples recover.

Each suite has 12 runs (two orientations each of reversal, lag, occlusion, load step, sweep and payload), 216 approach updates and 999 scored updates. Both the individual runs and the tick-weighted pool must pass all six axes. The public smoke test uses one stationary frame. It contains no private generator data. The unprivileged worker consumes read-only frames one at a time over pipes and returns the estimate, firmware drive and trim. Python call auditing is intended to check integration. It cannot sandbox arbitrary native code.

## Oracle and adversarial controls

The oracle fits the fixture, propagates play and guide displacement and estimates current loads from visible marker residuals. It extrapolates the reference solely from up to four current and past observations. A six-update constrained plan uses two linearizations of a reduced loaded rod. The controller balances pointing, tracking, drive speed and acceleration against two clearance penalties. It uses accumulated squared temperature as a smooth planning surrogate including subthreshold heat. The verifier independently uses the exact thresholded exposure rule and full-resolution geometry.

The independent three-step baseline fits the calibration with bounded nonlinear least squares. It models the cross-plane guide and play, filters marker-derived loading, extrapolates current motion quadratically, carries temperature and exposure, and performs two bounded least-squares updates using 31-node nonlinear rollouts. The static alternative uses a loaded nominal shaft and damped local tip inverse. The bypass solves an independent inverse problem outside the two hooks. It and nop fail the explicit source prerequisite. horizon_two retains the oracle with a two-step horizon. cold_guard retains its six-step coupled model and aiming task with fixed clearance penalties in place of thermal history.

## Docker evidence

The image `sha256:f458224c6df03379c4cc90f859a98989059c88d6d6c66b2ba3799aedef00eb5c linux/arm64` was built from the authorized arm64 base with network disabled and tagged `bmebench-a-bme-118-icra-a-synergistic-framework-for-l:r1`. Each container used automatic removal, no network, two CPUs and a 3 GiB memory and swap limit. Each verification had a 560 s guard inside the 600 s task timeout. The slowest oracle ran in 42.403 s, giving 13.21× internal and 14.15× external headroom. All reported times cover the verifier. Results were identical between repeats at each seed. The development suite uses root 3409701 and the validation suite uses 832831920, drawn after r1/freeze7.sha256. Only the seed assignment in the container copy of the private generator changed. Runs 1, 2, 4 and 6 are fixed regression cases drawn from earlier development sweeps. They exercise the largest observed lag-related exposure, occlusion error, sweep tracking error and reversal demand. Each of the other eight runs draws a new transmission, fixture, measurement noise, load phase and orientation. All six families are represented among those eight held-out runs. The oracle and the negative controls never see the seeds or the run number. No results are used as inputs.

| Implementation | Passed cases | Failed families of six | Reward | Seconds | Peak MiB | Log in r1 |
|---|---:|---:|---:|---:|---:|---|
| Oracle, development | 13/13 | 0 | 1.0 | 39.853 | 74.48 | dev7.log |
| Development repeat | 13/13 | 0 | 1.0 | 42.403 | 74.48 | dev7r.log |
| Oracle, validation | 13/13 | 0 | 1.0 | 42.201 | 74.16 | fresh7.log |
| Validation repeat | 13/13 | 0 | 1.0 | 39.946 | 74.28 | fresh7r.log |
| r0_winner | 0/13 | 6 | 0.0 | 229.265 | 96.42 | winner7.log |
| strong_competent_baseline | 0/13 | 6 | 0.0 | 25.302 | 88.08 | strong7.log |
| Three-step baseline, validation | 0/13 | 6 | 0.0 | 29.943 | 88.11 | generalization7.log |
| decoupled_or_static | 0/13 | 6 | 0.0 | 8.180 | 58.51 | decoupled_or_static7.log |
| standalone_bypass | 0/1 | — | 0.0 | 0.100 | 44.32 | standalone_bypass7.log |
| nop | 0/1 | — | 0.0 | 0.083 | 20.56 | nop7.log |
| horizon_two | 0/13 | 6 | 0.0 | 10.397 | 74.28 | horizon_two7.log |
| cold_guard | 10/13 | 3 | 0.0 | 18.523 | 74.40 | cold_guard7.log |

### Failures across individual runs

Pooled failures are excluded from the counts below.

- **r0_winner** failed 12/12 runs. acceleration (8), aim (12), backbone (12), dose (9), gap (9), peak (12), speed (7), thermal (1), tracking (12).
- **strong_competent_baseline** failed 12/12 runs. acceleration (6), aim (12), dose (7), peak (10), tracking (6).
- **Three-step baseline, validation** failed 12/12 runs. acceleration (6), aim (11), dose (5), peak (10), tracking (5).
- **decoupled_or_static** failed 12/12 runs. acceleration (12), aim (12), backbone (12), dose (10), gap (10), peak (12), thermal (6), tracking (12).
- **horizon_two** failed 12/12 runs. acceleration (2), aim (12), dose (12), gap (12), peak (10), thermal (1), tracking (9).
- **cold_guard** failed 3/12 runs. dose (2), gap (2).

## Continuous margins

The denominator is the limit. The clearance floor uses observed minus limit. All ceilings use limit minus observed. Each worst value is the extremum across the suite, independently for each metric. Actuator fractions use componentwise maxima over all updates. Rounding is for display only.

| Metric | Limit | Dev | Margin | Validation | Margin | R0 winner | Strong |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled backbone | 0.155 | 0.123005 | 20.64% | 0.120559 | 22.22% | 2.039032 | 0.111883 |
| Pooled tracking | 0.385 | 0.305699 | 20.60% | 0.310789 | 19.28% | 6.723438 | 0.496946 |
| Pooled speed | 0.257 | 0.208755 | 18.77% | 0.206753 | 19.55% | 0.299961 | 0.259379 |
| Pooled acceleration | 0.049 | 0.040263 | 17.83% | 0.039758 | 18.86% | 0.150614 | 0.067111 |
| Pooled thermal | 0.915 | 0.734766 | 19.70% | 0.734687 | 19.71% | 0.886767 | 0.843113 |
| Pooled aim | 0.81 | 0.635327 | 21.56% | 0.653012 | 19.38% | 13.125276 | 1.468845 |
| Worst run backbone | 0.185 | 0.151110 | 18.32% | 0.151110 | 18.32% | 3.130897 | 0.134413 |
| Worst run tracking | 0.475 | 0.387150 | 18.49% | 0.399742 | 15.84% | 10.847617 | 0.842038 |
| Worst run speed | 0.3 | 0.235958 | 21.35% | 0.235958 | 21.35% | 0.396392 | 0.281001 |
| Worst run acceleration | 0.067 | 0.054660 | 18.42% | 0.054660 | 18.42% | 0.218746 | 0.084423 |
| Worst run thermal | 0.965 | 0.780307 | 19.14% | 0.780307 | 19.14% | 0.979008 | 0.888381 |
| Worst run aim | 1.105 | 0.901926 | 18.38% | 0.901926 | 18.38% | 18.850960 | 2.011500 |
| Minimum buffered gap | 4 | 4.743278 | 18.58% | 4.743278 | 18.58% | -4.147438 | 4.165556 |
| Peak tip error | 1.06 | 0.808968 | 23.68% | 0.808968 | 23.68% | 42.197959 | 3.225475 |
| Maximum cumulative dose | 78 | 60.234683 | 22.78% | 60.234683 | 22.78% | 278.665584 | 92.194134 |
| Trim fraction | 1 | 0.833333 | 16.67% | 0.833333 | 16.67% | 1.000000 | 1.000000 |
| Rate fraction | 1 | 0.821469 | 17.85% | 0.821469 | 17.85% | 1.000000 | 1.000000 |
| Command fraction | 1 | 0.807633 | 19.24% | 0.805211 | 19.48% | 1.000000 | 1.000000 |

## Audit and reproduction

From this directory run `python3 r1/identity.py`, `python3 audit.py` and `bash rerun1.sh`. The last script rebuilds, repeats the two suites and all controls, checks the results and removes the tag. The archived winner can also be tested on the unmodified archived benchmark with `bash reproduce0.sh` as a separate operation. The final acceptance evidence is the set of logs in the table. Earlier logs reflect development workloads. The final control hashes are in r1/controls7.sha256. The primary private checker is verify1.py. It independently reconstructs RMS pooling from run lengths, rechecks all verdicts, and checks repeated cases and the runtime budget. The private rig checks include endpoint and segment interiors, heat retention, starting geometry, packet timing, policy dependence and trial bounds. The independent guide calculation in validate1.sh matched 288 updates to 1e−9 mm and checked the new cases across all six families. See r1/rig7.log and r1/validation7.log. The release surface is recorded in PUBLIC-HANDOFF.md.
