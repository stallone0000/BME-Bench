# Instrument commissioning contract

This is a simulated bench test of an instrument with a heated shaft. All limits and the heat response are phantom specifications. They carry no clinical interpretation.

## Integration

Change both `wbc/cosserat.py` and `wbc/control_node.py` in place. You may add regular Python modules directly in `wbc/`. The evaluator takes those sources only. It uses clean copies of `wbc/{__init__,config,runtime}.py`, the compiled C++ library and coefficients. Use regular files, without symlinks. Keep the supplied class names, signatures, constructor defaults and the drive computation in `Controller.forward`. Standalone programs are ignored. Leaving either required source unchanged scores zero.

Each run starts with a fresh `robot = CosseratRobot.real()` and `ctrl = Controller(robot)`. Each tick has two calls.

1. `robot.observe(frame)` returns an additive correction in mm, shape (31,3). The estimated current backbone B is `frame.prior + correction`.
2. `ctrl.forward(frame, B)` calls `ctrl.advance(frame, B, drive)`. Return a trim in mm, shape (9,). The evaluator independently computes the drive from the reported B. The final command increment is drive plus trim.

Both returns must have the exact shapes above and finite real values convertible to float64 (integer or floating arrays). Call advance exactly once with the current frame, the unmodified estimate and the firmware drive. The drive must match the independent calculation within 1e−10 mm per component. Use the supplied observations only. State may persist within a run. Reset at k = 0. Do not modify inputs, use evaluation files, read other processes, replace the runtime or use stdout. Private simulation and submitted code run in different processes. The worker runs unprivileged from a temporary copy with single-thread BLAS. The worker is restricted to two CPUs and 3 GiB of address space. Use at most 3 GiB combined memory. One verification covers all 14 runs in a single worker, with a 560 s guard inside a 600 s timeout. The evaluator samples aggregate worker RSS before sending frames. Exceptions, timeouts, nonzero worker exit or invalid output fail verification. No timing points.

## Data and timing

Lengths in the Python measurement interface are **mm**. All coordinates use a right-handed base frame with origin at the clamp and initial tangent +z. Node 0 is the clamp. Each successive group of ten nodes samples one section in order, at fractions 0.1 through 1 of its current length. A nine-vector contains three proximal-to-distal triples (axial extension, signed pull on the local +x cable, signed pull on the local +y cable). Positive pull shortens the cable relative to that section. Input arrays are read-only float64. The `Frame` fields in `wbc/runtime.py` are as follows.

| Field | Shape | Meaning |
|---|---|---|
| k | int | Zero-based sample, including approach |
| command, encoder | each (9,) | Current motor setpoints and measured positions before this update |
| response | (9,) | Per-channel fraction of the distance to the lagged spool position covered each tick |
| weight | scalar | Axial payload force magnitude in N |
| markers | (3,3) | Current xyz samples at nodes 10, 20, 30. An unavailable row is all NaN. Tip always present |
| prior | (31,3) | Frozen nominal backbone at the current encoder reading |
| goals | (14,3) | Desired tip xyz for this update, repeated in all 14 rows |
| zones | (14,2,4) | Two protected spheres for this update, repeated in all 14 rows. Each sphere gives xyz center and radius including instrument thickness |
| bench_q | (14,9) | Independent encoder poses from pre-run calibration |
| bench_xyz | (14,3,3) | Corresponding positions at nodes 10, 20, 30 with measurement noise |
| axis | (3,) | Desired unit vector along the distal probe for this update |
| sleeves | (2,3) | Current xyz of the two moving sleeve mounts in proximal order |

Each run has 18 approach updates followed by 54–72 scored updates. Goals and protected regions can move on every update. Both regions can sweep past the shaft at different depths and the closest segment can change. Sphere indices preserve identity. The 14 bus slots are duplicates for compatibility. At k, goals[0], axis, sleeves and zones[0] are the setpoints and geometry already available at the start of this interval, to be evaluated against the resulting pose. There is zero lookahead into subsequent intervals, disturbances, or measurements. Each response vector stays fixed during its run.

## Physical system

The bundled library is authoritative for the mechanical model. The low-level `CosseratRobot.shape` API takes a batch of effective triples concatenated to shape (n,9) in **metres** and returns (n,31,3) in **metres** with the default sampling. Use SI units for its constructor and `set_loads`. If changing integration resolution, steps must be a positive multiple of pps. The test uses `CosseratRobot.real()` geometry, 40 integration steps per section, ten returned intervals per section, no warm start. Each rest length is 50 mm and cable offset is 7 mm. Stiffnesses are in `config.py`. The distributed load is (0,0,−1) N/m. The tip load is (Fx,Fy,−weight) N. Weight is constant within a run and at most 0.21 N. The two unobserved components vary with time within ±0.2 N and may jump. Measurements have independent zero-mean Gaussian noise per coordinate with standard deviations (0.17,0.20,0.33) mm respectively at the three live nodes. Either or both intermediate rows may be absent for several ticks.

## Command queue and guide routing

The following defines the plant's sample transition, with componentwise arithmetic. Initially command c, spool position l, encoder e, internal transmission position z and relaxed guide position m are zero. The embedded drive is the frozen `Firmware.drive(frame,B)` result, using nodes 3,6,...,30. It includes the nominal prior blend, measured tip, current target and velocity clipping. The public runtime exposes this exact function. For increment d = drive + trim apply the following transition. Primes denote updated states. The transport delay is one complete update. The command accepted at k first affects the backbone on update k+1. There is no queue flush after the last sample.

- Updated command c' = c + d.
- Updated spool l' = 0.52 l + 0.48 c using the **old** command.
- Updated encoder e' = e + response × (l' − e). Response lies in [0.4,0.8].
- Updated internal position z' is the old z clipped to [e' − b, e' + b].
- Updated relaxed position m' = 0.86 m + 0.14 e'. Define x = e' − m' and u = gain × (0.45 e' + 0.55 z').
- Let E₀, E₁, E₂ be the three cable pairs of e' in proximal order (indices 1–2, 4–5, 7–8). Similarly X₀…X₂ and U₀…U₂ are the cable pairs of x and u. Let J(a,b) = (−b,a). The installed guides route the three cable pairs to the following effective pulls in mm. x[0] and x[3] use zero-based indexing.

    1. U₀ − 0.145 X₀
    2. U₁ − 0.145 X₁ − 0.21 J(E₀) − x[0] (0.027, −0.020)
    3. U₂ − 0.145 X₂ + 0.24 J(E₁) − 0.11 E₀ − x[3] (−0.025, 0.028)

Before the sleeve reactions the extension inputs are u[0], u[3], u[6]. Each of the two sleeves has a previous elastic displacement rⱼ in xyz (mm), initially zero. Its reaction acts on the corresponding section. For j = 0, 1 subtract

    (0.12, 0.035, 0.035) × clip((rⱼ.z, rⱼ.x, rⱼ.y), −3, 3)

from the assembled triple at indices 3j through 3j+2. The clip acts componentwise in mm. For the same j also subtract 0.62 Tⱼ + 0.006 min(Dⱼ,80) in mm from extension channel 3j. This models axial take-up due to thermal expansion and residual swelling in the sheath. Both terms use the **old** states defined below. Only the contribution to take-up saturates at 80. Section 2 has no direct sleeve reaction. The true post-update backbone uses the resulting nine-vector and the next tick's load. It becomes the true pre-update backbone at the next sample. The initial pose uses zero inputs with the initial load.

Extension channels have b = 0 and gain = 1. Each cable has its own unknown fixed b in [0.06,0.27] mm and gain in [0.91,1.09]. The calibration data are constant for the run and use the same parameters and weight. Each pose is measured from an independent zero internal state with e' equal to the reported bench encoder, zero lateral force, and 0.105 mm standard deviation Gaussian noise per coordinate. The fixture bypasses the command queue, installed guides and sleeves, so its physical inputs are u directly. Calibration does not alter the starting state.

## Sleeve deformation, heat and clearance

P and P' are the true pre-update and post-update backbones in mm. Norms are Euclidean. Sleeve j surrounds node nⱼ = 10(j+1) and is thermally linked to protected sphere j. The sleeve has a relaxing internal offset aⱼ in xyz and cumulative normalized dissipated work Wⱼ. Each sphere has a local heat reservoir Hⱼ, excess temperature Tⱼ and cumulative exposure Dⱼ. All start at zero. Every update, including approach, uses the following rules. No state resets when scoring starts or the closest segment changes.

1. r'ⱼ = P'[nⱼ] − sleeves[j] − aⱼ. Update a'ⱼ = aⱼ + 0.16 r'ⱼ. The reaction on the **next** update uses r'ⱼ as stored here.
2. Dissipation Lⱼ = ‖r'ⱼ‖² uses all three components before clipping. W'ⱼ = Wⱼ + Lⱼ. The work index has units of mm² with the common mechanical scale factored out.
3. Gⱼ is the minimum distance from the center in zones[0,j] to any of the 30 **closed line segments** between consecutive nodes of P', minus that sphere's supplied radius. The radius includes shaft thickness. Clearance is sampled at the end of each interval.
4. H'ⱼ = 0.71 Hⱼ + 0.29 (exp((8 − max(0,Gⱼ)) / 3) + 0.105 Lⱼ).
5. T'ⱼ = 0.80 Tⱼ + 0.02 T₁₋ⱼ + 0.18 H'ⱼ. Both temperatures use the old temperatures for thermal exchange.
6. D'ⱼ = Dⱼ + (max(0, T'ⱼ − 0.55) / 0.45)².
7. Buffered clearance Sⱼ = Gⱼ − 0.035 D'ⱼ in mm. Only S uses this buffer. The axial take-up above uses D directly. Heat and exposure indices are dimensionless.

## Acceptance

All tests are conjunctive. Every update including approach must satisfy the following limits. The three actuator inequalities are componentwise, with 1e−7 mm numerical tolerance.

- R = (1.6, 0.72, 0.72) mm repeated three times. Absolute trim ≤ 1.02 R. With both sleeves installed, absolute d ≤ 0.76 R.
- Let C = (9.4, 5.5, 5.5) mm repeated three times. Absolute c' ≤ 0.87 C. R and C are the nominal limits. Firmware clipping uses R. When a submission exceeds the installed limits, the run fails. Diagnostic simulation may continue within nominal travel and speed limits.
- For **each** region, Sⱼ ≥ 4.93 mm, D'ⱼ ≤ 68 and W'ⱼ ≤ 73.5 mm². Both cumulative limits include the entire approach.

On each scored update (k ≥ 18), ‖P'[30] − goals[0]‖ must also be ≤ 1.745 mm. The pointing vector V = (P'[30] − P'[25]) / ‖P'[30] − P'[25]‖ follows the distal chord. The aiming error measures displacement at a 30 mm working distance relative to the tip. Let d₁ and d₂ denote increments from one and two updates earlier respectively. The first scored jerk value uses increments from updates 18, 17 and 16. Time is measured in update intervals.

For each row, take the square root of the arithmetic mean of the listed quantity over scored updates. Apply the per-run limit separately to every run and the pooled limit across all scored updates concatenated, without rounding.

| Metric | Per-tick quantity before averaging | Pooled ≤ | Every run ≤ |
|---|---|---:|---:|
| Backbone error (mm) | mean over i = 1…30 of ‖B[i] − P[i]‖² | 0.11 | 0.139 |
| Tracking error (mm) | ‖P'[30] − goals[0]‖² | 0.439 | 0.64 |
| Elastic sleeve displacement (mm) | mean over both sleeves of Lⱼ | 0.65 | 0.98 |
| Normalized drive jerk | mean over 9 channels of ((d − 2 d₁ + d₂) / R)² | 0.0355 | 0.0478 |
| Excess temperature | mean over both spheres of (T'ⱼ)² | 0.895 | 1.02 |
| Aiming error (mm) | (30 ‖V − axis‖)² | 0.484 | 1.055 |

One point requires all integration, resource, per-update, per-run and pooled checks. Any failure gives zero. The public smoke exercise checks the interface only.
