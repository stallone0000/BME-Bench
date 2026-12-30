# Instrument commissioning contract

This is a simulated bench test of an instrument with a heated shaft. All limits and the heat response are phantom specifications. They carry no clinical interpretation.

## Integration

Change both `wbc/cosserat.py` and `wbc/control_node.py` in place. You may add regular Python modules directly in `wbc/`. The evaluator takes those sources only. It uses clean copies of `wbc/{__init__,config,runtime}.py`, the compiled C++ library and coefficients. Use regular files, without symlinks. Keep the supplied class names, signatures, constructor defaults and the drive computation in `Controller.forward`. Standalone programs are ignored. Leaving either required source unchanged scores zero.

Each run starts with a fresh `robot = CosseratRobot.real()` and `ctrl = Controller(robot)`. Per tick, in this order,

1. `robot.observe(frame)` returns an additive correction in mm, shape (31,3). The estimated current backbone B is `frame.prior + correction`.
2. `ctrl.forward(frame, B)` calls `ctrl.advance(frame, B, drive)`. Return a trim in mm, shape (9,). The evaluator independently computes the drive from the reported B. The final command increment is drive plus trim.

Both returns must have the exact shapes above and finite real values convertible to float64 (integer or floating arrays). Call advance exactly once with the current frame, the unmodified estimate and the firmware drive. The drive must match the independent calculation within 1e−10 mm per component. Use the supplied observations only. State may persist within a run. Reset at k = 0. Do not modify inputs, use evaluation files, read other processes, replace the runtime or use stdout. Private simulation and submitted code run in different processes. The worker runs unprivileged from a temporary copy with single-thread BLAS. The worker is restricted to two CPUs and 3 GiB of address space. Use at most 3 GiB combined memory. One verification covers all 12 runs in a single worker, with a 560 s guard inside a 600 s timeout. No timing points.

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
| goals | (14,3) | Desired tip xyz for this update, repeated in all 14 rows |
| zones | (14,2,4) | Two protected spheres for this update, repeated in all 14 rows. Each sphere gives xyz center and radius including instrument thickness |
| bench_q | (14,9) | Independent encoder poses from pre-run calibration |
| bench_xyz | (14,3,3) | Corresponding positions at nodes 10, 20, 30 with measurement noise |
| axis | (3,) | Desired unit vector along the distal probe for this update |

Each run has 18 approach updates followed by 60–100 scored updates. Goals and protected regions can move on every update. Both regions can sweep past the shaft at different depths and the closest segment can change. Sphere indices preserve identity. The 14 bus slots are duplicates for compatibility. At k, goals[0], axis and zones[0] are the setpoints and geometry already available at the start of this interval, to be evaluated against the resulting pose. There is zero lookahead into subsequent intervals, disturbances, or measurements. Each response vector stays fixed during its run.

## Physical system

The bundled library is authoritative for the mechanical model. The low-level `CosseratRobot.shape` API takes a batch of effective triples concatenated to shape (n,9) in **metres** and returns (n,31,3) in **metres** with the default sampling. Use SI units for its constructor and `set_loads`. If changing integration resolution, steps must be a positive multiple of pps. The test uses `CosseratRobot.real()` geometry, 40 integration steps per section, ten returned intervals per section, no warm start. Each rest length is 50 mm and cable offset is 7 mm. Stiffnesses are in `config.py`. The distributed load is (0,0,−1) N/m. The tip load is (Fx,Fy,−weight) N. Weight is constant within a run and at most 0.21 N. The two unobserved components vary with time within ±0.2 N and may jump. Measurements have independent zero-mean Gaussian noise per coordinate with standard deviations (0.17,0.20,0.33) mm respectively at the three live nodes. Either or both intermediate rows may be absent for several ticks.

The following defines the plant's sample transition, with componentwise arithmetic. Initially command c, encoder e, internal transmission position z and relaxed guide position m are zero. The embedded drive is the frozen `Firmware.drive(frame,B)` result, using nodes 3,6,...,30. It includes the nominal prior blend, measured tip, current target and velocity clipping. The public runtime exposes this exact function. For increment d = drive + trim,

- Updated command c' = c + d.
- Updated encoder e' = e + response × (c' − e). Response lies in [0.4,0.8].
- Updated internal position z' is the old z clipped to [e' − b, e' + b].
- Updated relaxed position m' = 0.86 m + 0.14 e'. Define x = e' − m' and u = gain × (0.45 e' + 0.55 z').
- Let E₀, E₁, E₂ be the three cable pairs of e' in proximal order (indices 1–2, 4–5, 7–8). Similarly X₀…X₂ and U₀…U₂ are the cable pairs of x and u. Let J(a,b) = (−b,a). The installed guides route the three cable pairs to the following effective pulls in mm. x[0] and x[3] use zero-based indexing.

    1. U₀ − 0.145 X₀
    2. U₁ − 0.145 X₁ − 0.21 J(E₀) − x[0] (0.027, −0.020)
    3. U₂ − 0.145 X₂ + 0.24 J(E₁) − 0.11 E₀ − x[3] (−0.025, 0.028)

The extension inputs stay at u[0], u[3], u[6]. The true post-update backbone uses this assembled vector and the next tick's load. It becomes the true pre-update backbone at the next sample. The initial pose uses zero inputs with the initial load.

Extension channels have b = 0 and gain = 1. Each cable has its own unknown fixed b in [0.06,0.27] mm and gain in [0.91,1.09]. The calibration data are constant for the run and use the same parameters and weight. Each pose is measured from an independent zero internal state with e' equal to the reported bench encoder, zero lateral force, and 0.105 mm standard deviation Gaussian noise per coordinate. The fixture bypasses the installed guides, so its physical inputs are u directly. Calibration does not alter the starting state.

## Heat and clearance

P is the true pre-update backbone and P' is the true post-update backbone. Norms are Euclidean. For each protected sphere j in zones[0], Gⱼ is the minimum over all 30 **closed line segments** between consecutive nodes of P' of the distance from that sphere's center to the segment, minus its supplied radius. Use millimetres. Clearance is checked at sample times.

Each sphere carries a separate dimensionless excess temperature Tⱼ and cumulative exposure Dⱼ, both initially zero. On **every** update, including approach, apply these equations in order using the current sphere identity. The heat input models spatial attenuation near a powered shaft. Only temperature above 0.55 contributes to cumulative exposure. Exposure expands the required protective buffer. There is no reset when the nearest shaft segment changes or when scoring starts.

1. T'ⱼ = 0.82 Tⱼ + 0.18 exp((8 − max(0,Gⱼ)) / 3).
2. D'ⱼ = Dⱼ + (max(0, T'ⱼ − 0.55) / 0.45)².
3. Buffered gap Sⱼ = Gⱼ − 0.035 D'ⱼ in mm.

Only the geometric spheres are supplied. Their radii already include shaft thickness and exclude the exposure buffer. The buffer affects the clearance check only. Heat input uses Gⱼ and the mechanical solve is independent of temperature.

## Acceptance

All tests are conjunctive. Every update including approach must satisfy the following limits. The three actuator inequalities are componentwise, with 1e−7 mm numerical tolerance.

- R = (1.6, 0.72, 0.72) mm repeated three times. Absolute trim ≤ 1.02 R and absolute d ≤ R.
- Absolute c' ≤ (9.4, 5.5, 5.5) mm repeated three times.
- For **each** sphere, Sⱼ ≥ 4.00 mm and D'ⱼ ≤ 78. Exposure is cumulative across the entire run.

On each scored update (k ≥ 18), ‖P'[30] − goals[0]‖ must also be ≤ 1.06 mm. The pointing vector V = (P'[30] − P'[25]) / ‖P'[30] − P'[25]‖ follows the distal chord. The aiming error measures displacement at a 30 mm working distance relative to the tip. d_prev is the preceding increment, including the final approach increment for the first scored update.

For each row, take the square root of the arithmetic mean of the listed quantity over scored updates. Apply the per-run limit separately to every run and the pooled limit across all scored updates concatenated, without rounding.

| Metric | Per-tick quantity before averaging | Pooled ≤ | Every run ≤ |
|---|---|---:|---:|
| Backbone error (mm) | mean over i = 1…30 of ‖B[i] − P[i]‖² | 0.155 | 0.185 |
| Tracking error (mm) | ‖P'[30] − goals[0]‖² | 0.385 | 0.475 |
| Normalized drive speed | mean over 9 channels of (d / R)² | 0.257 | 0.300 |
| Normalized drive acceleration | mean over 9 channels of ((d − d_prev) / R)² | 0.049 | 0.067 |
| Thermal exposure | mean over both spheres of (T'ⱼ)² | 0.915 | 0.965 |
| Aiming error (mm) | (30 ‖V − axis‖)² | 0.81 | 1.105 |

One point requires all integration, resource, per-update, per-run and pooled checks. Any failure gives zero. The public smoke exercise checks the interface only.
