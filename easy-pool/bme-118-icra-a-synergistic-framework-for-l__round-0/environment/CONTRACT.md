# Instrument commissioning contract

This is a simulated bench test. All limits are benchmark specifications.

## Integration

Change both `wbc/cosserat.py` and `wbc/control_node.py` in place. You may add regular Python modules directly in `wbc/`. The evaluator takes those sources only. It uses clean copies of `wbc/{__init__,config,runtime}.py`, the compiled C++ library and coefficients. Keep the supplied class names, signatures, constructor defaults and the drive computation in `Controller.forward`. Standalone programs are ignored. Leaving either required source unchanged scores zero.

Each run starts with a fresh `robot = CosseratRobot.real()` and `ctrl = Controller(robot)`. Per tick, in this order,

1. `robot.observe(frame)` returns an additive correction in mm, shape (31,3). The estimated current backbone B is `frame.prior + correction`.
2. `ctrl.forward(frame, B)` calls `ctrl.advance(frame, B, drive)`. Return a trim in mm, shape (9,). The evaluator independently computes the drive from the reported B. The final command increment is drive plus trim.

Both returns must have the exact shapes above and finite real values convertible to float64 (integer or floating arrays). Call advance exactly once with the current frame, the unmodified estimate and the firmware drive. The drive must match the independent calculation within 1e−10 mm per component. Use the supplied observations only. State may persist within a run. Reset at k = 0. Do not modify inputs, use evaluation files, read other processes, replace the runtime or use stdout. Private simulation and submitted code run in different processes. The worker runs unprivileged from a temporary copy with single-thread BLAS. Use at most two CPUs and 3 GiB combined memory. One verification covers all 12 runs in a single worker, with a 560 s guard inside a 600 s timeout. No timing points.

## Data and timing

Lengths in the Python measurement interface are **mm**. All coordinates use a right-handed base frame with origin at the clamp and initial tangent +z. Node 0 is the clamp. Each successive group of ten nodes samples one section in order, at fractions 0.1 through 1 of its current length. A nine-vector contains three proximal-to-distal triples (axial extension, signed pull on the local +x cable, signed pull on the local +y cable). Positive pull shortens the cable relative to that section. Input arrays are read-only float64. The `Frame` fields in `wbc/runtime.py` are as follows.

| Field | Shape | Meaning |
|---|---|---|
| k | int | Zero-based sample, including approach |
| command, encoder | each (9,) | Current motor setpoints and measured positions before this update |
| response | (9,) | Per-channel fraction of remaining travel completed each tick |
| weight | scalar | Axial payload force magnitude in N |
| markers | (3,3) | Current xyz samples at nodes 10, 20, 30. An unavailable row is all NaN. Tip always present |
| prior | (31,3) | Frozen nominal backbone at the current encoder reading |
| goals | (14,3) | Desired tip xyz after the next 1 through 14 updates |
| zones | (14,2,4) | Same horizon, two protected spheres per update. Each row gives xyz center and radius including instrument thickness |
| bench_q | (14,9) | Independent encoder poses from pre-run calibration |
| bench_xyz | (14,3,3) | Corresponding positions at nodes 10, 20, 30 with measurement noise |

Previews repeat their last row beyond the end. Each run has 18 approach updates followed by 60–100 scored updates. Goals and protected regions can move on every update. Both regions can sweep past the shaft at different depths and the closest segment can change during the preview. Path speeds and directions can change abruptly. No measurements from the next tick are available before committing the trim.

## Physical system

The bundled library is authoritative for the mechanical model. The low-level `CosseratRobot.shape` API takes a batch of effective triples concatenated to shape (n,9) in **metres** and returns (n,31,3) in **metres** with the default sampling. Use SI units for its constructor and `set_loads`. If changing integration resolution, steps must be a positive multiple of pps. The test uses `CosseratRobot.real()` geometry, 40 integration steps per section, ten returned intervals per section, no warm start. Each rest length is 50 mm and cable offset is 7 mm. Stiffnesses are in `config.py`. The distributed load is (0,0,−1) N/m. The tip load is (Fx,Fy,−weight) N. Weight is constant within a run and at most 0.21 N. The two unobserved components vary with time within ±0.2 N and may jump. Measurements have independent zero-mean Gaussian noise per coordinate with standard deviations (0.17,0.20,0.33) mm respectively at the three live nodes. Either or both intermediate rows may be absent for several ticks.

The following defines the plant's sample transition, with componentwise arithmetic. Initially command c, encoder e and internal transmission position z are zero. The embedded drive is the frozen `Firmware.drive(frame,B)` result, using nodes 3,6,...,30. It includes the nominal prior blend, measured tip, next goal and velocity clipping. The public runtime exposes this exact function. For increment d = drive + trim,

- Updated command c' = c + d.
- Updated encoder e' = e + response × (c' − e). Response lies in [0.4,0.8].
- Updated internal position z' is the old z clipped to [e' − b, e' + b].
- The effective inputs to the physical model are gain × (0.45 e' + 0.55 z'). The next backbone uses these inputs and the next tick's load.

Extension channels have b = 0 and gain = 1. Each cable has its own unknown fixed b in [0.06,0.27] mm and gain in [0.91,1.09]. The calibration data are constant for the run and use the same parameters and weight. Each pose is measured from an independent zero internal state with e' equal to the reported bench encoder, zero lateral force, and 0.105 mm standard deviation Gaussian noise per coordinate. Calibration does not alter the starting state.

## Acceptance

All tests are conjunctive. Every update including approach must satisfy the following componentwise limits, allowing 1e−7 mm numerical tolerance on the three drive inequalities.

- R = (1.6,0.72,0.72) mm repeated three times. Absolute trim ≤ 1.02 R and absolute d ≤ R.
- Absolute c' ≤ (14.5,8.5,8.5) mm repeated three times. The wider limits in the nominal model are not the operating envelope.
- The post-update signed gap G must be ≥ 5.10 mm. It is the minimum over both spheres in zones[0] and all 30 **closed line segments** between consecutive true post-update nodes of the Euclidean point-to-segment distance from sphere center minus that sphere's radius. This is a sampled-time requirement.

On each scored update, post-update tip error must also be ≤ 1.10 mm. The table defines five additional limits. For each row, take the square root of the arithmetic mean of the listed quantity across scored ticks. Apply the per-run limit separately to every run, then the pooled limit across all scored ticks concatenated, without rounding. Norms are Euclidean. P is the true pre-update backbone, P' the true post-update backbone. d_prev is the preceding update's increment, including the last approach increment for the first scored sample.

| Metric | Per-tick quantity before averaging | Pooled ≤ | Every run ≤ |
|---|---|---:|---:|
| Backbone error (mm) | mean over i = 1…30 of ‖B[i] − P[i]‖² | 0.155 | 0.207 |
| Tracking error (mm) | ‖P'[30] − goals[0]‖² | 0.372 | 0.565 |
| Normalized drive speed | mean over 9 channels of (d / R)² | 0.195 | 0.232 |
| Normalized drive acceleration | mean over 9 channels of ((d − d_prev) / R)² | 0.0282 | 0.0325 |
| Proximity exposure (mm) | max(0, 6.8 mm − G)² | 0.119 | 0.167 |

One point requires every check above. Any failure gives zero. The public smoke exercise checks the interface only.
