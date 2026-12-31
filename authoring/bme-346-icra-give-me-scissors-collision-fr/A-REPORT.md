# Role A verification record

## Scope and fit

The paper contains a separately evaluated dual-arm avoidance simulation. The pinned source contains numerical optimization, point-cloud processing, motion simulation and robot geometry. This task exercises the perception and motion core of that simulation. It uses synchronized preview and explicit segment geometry. It needs no live acquisition, learned distance proxy, VLM, ROS hardware or GPU. See PROVENANCE.md for the section-level mapping and distinctions from the authors’ system.

A recording contains a full sweep of two seven-axis tools, 81 knots over eight seconds, with native base alignment. Two moving spherical obstacles and the other arm can be simultaneously active. Twelve families vary forearm, flange and hand approaches, azimuth, elevation, phase, approach depth and swing. Registration changes, partial surfaces, sustained occlusions, multipath and incorrect anchor readings obscure true positions. Each family has three independent realizations. The closed-segment geometry, arm and tool envelopes, step clock and gap thresholds define a phantom. The discrete checks give no certification of continuous-time or clinical safety.

## Integration and discrimination

* The simulator imports cleaned functions/env_closest_point.py for nominal capsule construction and return selection. Both the starter and the grading plant use the seven-joint transforms derived from the original URDF and the supplied measured base transform. The independent scoring process uses the cleaned BoundsCalculator, set_target extracted from solve and objective_function on all 2,880 intervals. The verifier has its own trusted source snapshot under tests/functions. Changing workspace scoring functions cannot change the grading plant.
* The worker imports the submitted perception and motion entry points inside the two upstream modules and transports only numeric arrays between processes. It never calls a standalone planner. A fresh solver receives the estimated tracks. Actual minimum gap is recomputed for each arm against both true obstacles and for all 49 inter-arm pairs. Every trial must satisfy joint and endpoint checks and 321 sample times for each of three clearance channels. The solver receives no true obstacle centres. A root process remains outside the threat model.
* The reference estimates camera bias, then jointly fits known-radius surfaces over time with robust weights and a fourth-difference penalty. It optimizes all 1,134 joint coordinates with repeated sparse constrained solves, active segment and sphere derivatives, TCP acceleration curvature, step and posture terms, a shared deficit per physical minimum and a second penalty near the safety floor. It uses no fixture identifiers, seed recovery, offline answers or optimizer training.
* The strong comparison applies calibrated robust geometric sphere fitting with local polynomial filtering, rejection and cubic gap completion. Its full-horizon constrained solver shares the oracle's exact contact derivatives, coupled sparse constraints, trust bounds and eight relinearization passes. It emphasizes separation with a 65 mm inner buffer and smaller acceleration penalty. It achieves lower clearance deficit than the reference while losing localization accuracy and smoothness. The static comparison has the same robust estimator and executes the nominal transfer without a safety filter. The standalone control supplies the functional strong planner through a separate plan.py while leaving the required modules untouched.
* Independent checks in geometry_check.py compare 48 articulated poses with transforms parsed directly from the original URDF, and 400 segment pairs (including parallel ones) with bounded linear least squares. Both maximum absolute errors were 4.44e−16 m. Harbor 0.28.0 TaskConfig parsed task.toml with two CPUs, 4096 MB and zero GPUs. Manual verification used a tighter 3 GiB cgroup limit, no network, and two threads per specified library.
* The public contract specifies shapes, order, camera directions, missing observations, zero lag and full preview, no angle wrap or endpoint padding, units, frames, inclusivity, ties, interpolation, norm and averaging conventions. One short public interface fixture has no grading data. PUBLIC-HANDOFF.md records the file audit.

## Execution

Build the authorized image from the task's environment directory with tag `bmebench-a-bme-346-icra-give-me-scissors-collision-fr:dev`. From this private directory run `a-controls/check.sh dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline`. Each invocation of the verifier uses a new auto-removed container. Full results are in logs/ under those names. Runs used the actual solution installer and tests/test.sh. The fresh suite changes only the base seed, drawn independently after development, and regenerates joint perturbations, trajectories, camera drift, clouds and missing observations in all families. It tests new draws within the same regime definitions. A blind frontier-model attempt was not part of these mechanical controls.

Development seeds 17363–17365. Independent seeds 297912617–297912619. Each pair of oracle runs matched across all printed regime metrics, gap minima and hard checks.

| Run | Reward | Verify seconds | Cgroup peak MiB |
|---|---:|---:|---:|
| dev1 | 1.0 | 30.203 | 166.80 |
| dev2 | 1.0 | 22.889 | 167.28 |
| fresh1 | 1.0 | 23.892 | 166.77 |
| fresh2 | 1.0 | 29.288 | 167.09 |
| nop | 0.0 | 4.157 | 140.04 |
| standalone_bypass | 0.0 | 5.124 | 140.14 |
| decoupled_or_static | 0.0 | 5.407 | 184.97 |
| strong_competent_baseline | 0.0 | 27.746 | 194.68 |

The slowest reference run leaves 19.87× timeout headroom. Cgroup memory.peak includes the worker, verifier and file cache. GPU usage is zero.

## Oracle margins

Headroom for each upper limit is 100 × (limit − measured) / limit. Worst means the largest three-trial regime mean, independently by column.

| Check | Limit | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| mean Centre mm | 1.215 | 1.01029211 | 16.85% | 1.00005248 | 17.69% |
| mean TCP mm | 61.8 | 50.62388831 | 18.08% | 50.60447873 | 18.12% |
| mean Acceleration m/s² | 0.073 | 0.06001735 | 17.78% | 0.05992505 | 17.91% |
| mean Joint cost rad | 0.45 | 0.36810126 | 18.20% | 0.36784140 | 18.26% |
| mean Deficit mm | 33.5 | 27.49209032 | 17.93% | 27.43808856 | 18.10% |
| max Centre mm | 1.47 | 1.21470454 | 17.37% | 1.24110941 | 15.57% |
| max TCP mm | 70.5 | 57.66779144 | 18.20% | 57.60886122 | 18.29% |
| max Acceleration m/s² | 0.0855 | 0.06980551 | 18.36% | 0.06935319 | 18.89% |
| max Joint cost rad | 0.518 | 0.42308638 | 18.32% | 0.42488373 | 17.98% |
| max Deficit mm | 38.5 | 30.62076721 | 20.47% | 30.41701067 | 20.99% |

Hard invariants across all 36 trials on each suite. The discrete clearance check shows both the excess over the 32 mm floor and the percentage of observed separation that could be lost before failure. Equality and binary checks have no percentage slack.

| Check | Development | Fresh |
|---|---:|---:|
| Inter-arm mm | 40.84270 | 40.97681 |
| Arm 0 to obstacles mm | 39.78610 | 39.82589 |
| Arm 1 to obstacles mm | 39.49350 | 40.02024 |
| Excess over floor | 23.42% | 24.46% |
| Available clearance loss | 18.97% | 19.65% |
| Shape, dtype and finite values | 36/36 | 36/36 |
| Endpoints, position, speed and acceleration limits | 36/36 | 36/36 |
| Maximum combined excess before 1e−7 tolerance | 1.44e−15 | 7.77e−16 |
| Hard separation samples passed, three channels | 34,668/34,668 | 34,668/34,668 |
| Regimes passing all five ceilings | 12/12 | 12/12 |

## Negative controls on development data

| Control | Integrated interface | Hard checks | Pooled failures | Regimes failing | Reward |
|---|---|---|---|---:|---:|
| nop | Fail, unimplemented reconstruction | — | — | — | 0.0 |
| standalone_bypass | Fail, untouched entry points | — | — | — | 0.0 |
| decoupled_or_static | Pass | Fail, overlap | Centre, acceleration, deficit | 12 | 0.0 |
| strong_competent_baseline | Pass | Pass | Centre, acceleration | 12 | 0.0 |

| Control | Centre mm | TCP mm | Acceleration m/s² | Joint rad | Deficit mm | Minimum gap mm |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 1.99503387 | 0.00000000 | 0.08161676 | 0.05895308 | 64.65904572 | -85.55283000 |
| strong_competent_baseline | 1.99503387 | 53.83112626 | 0.09775942 | 0.40600476 | 24.19333741 | 43.21204000 |

The strong baseline missed both ceilings in 10 regimes (zero-based IDs 0, 1, 2, 4, 5, 6, 7, 8, 10, 11). It missed the centre ceiling in the other two. A-STATUS counts the stricter dual failure.
