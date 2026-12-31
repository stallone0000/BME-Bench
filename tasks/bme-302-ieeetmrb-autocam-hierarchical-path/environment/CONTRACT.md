# Camera replay contract

## Submission and execution

Python 3 on CPU, offline. Only the portions **after** the line `    # Begin editable section` in costComputation.py and solverSimulator.py are editable. Preserve the markers and all preceding bytes, arm.py and geometry.py. Only these four modules are staged into a clean directory. Use the installed packages and put all helpers and imports in the editable portions. No external files, subprocesses, persistence, access to the verifier or modification of fixed code at runtime. Make both methods deterministic, independent of clip order and free of side effects. The suite has 208 clips. Budget 600 seconds total including verification, two CPUs, at most 3 GiB combined memory. No speed score.

The fixed Replay.stepSimulator(obs) calls TrackingCost.estimate(obs) once per clip. Return a finite real array of shape (N,6) with estimated world centre in columns 0–2 and positive ring normal in columns 3–5. Each normal must have norm within 1e-6 of one and absolute vertical component below .9999. The fixed engine constructs one TrackingCost per row and calls Replay.solve_joints(costs, obs). In each cost, T_target stores the estimated centre and normal in its translation and second rotation column. The other axes complete a frame and do not encode tool twist. T_des is a nominal wrist pose. The cost object includes joint bounds, transforms and scalar evaluation routines. Estimates are intermediate quantities. Return absolute commanded joints as a finite real numeric array of shape (N,6), one row per timestamp. Only these commands are scored, using independent geometry and hidden true ring positions and normals. No output file or console protocol. Exceptions, invalid output, broken fixed code or any failed limit give zero. The smoke clip has N=6 and tests the interface only.

## Recording

Each scored clip has N=112 rows indexed i=0,...,111. Consecutive samples are 0.08 s apart. The entire clip including later observations is available for every command. No adjacent clip context, periodic extension, implicit padding, warmup exclusion or end hold. `obs` contains only three float64 arrays.

* `tool` (N,4,4) is the measured operating-arm transform at i. In the absence of errors the ring centre would be its translation plus .033 times column 2 of its rotation. The positive normal is column 1. There is unknown registration drift from flex and backlash as well as sample noise. Errors can reach centimetres and several degrees.
* `fix` (N,6) is an optical readout in the same world coordinates and centre/normal layout as estimate. At **arrival** i the source index is i minus an unknown integer delay in [0,4]. Delay is constant except for at most one change within a clip. Source samples can repeat or be skipped. Negative source indices, occlusions and absent measurements produce six NaNs. No late arrivals after row N-1 are supplied. Ordinary fixes have submillimetre per-coordinate noise and roughly degree-scale directional noise. Grossly corrupted detections and multi-frame outages are possible. Normals are oriented, with no sign ambiguity.
* `box` (2,3) gives the lower then upper XYZ corners of a fixed axis-aligned exclusion volume, already enlarged for the camera. The reference point for guards is the optical centre.

All array indices are zero-based. Lengths are metres and joint angles radians. World is right-handed with +Z up, XY parallel to the table and origin fixed by BASE in arm.py. A transform acts on homogeneous column vectors from local to world or parent. Rotation columns are local axes in parent coordinates. Camera +Z points forward, +X is image horizontal. There is no additional camera registration offset. Each clip starts with the camera at HOME, the ring centre at the home optical centre plus .110 times home optical +Z, one tick before row 0.

## Manipulator and safety

Use arm.py as the numeric definition. BASE maps the fixed remote centre to world. With joint row q, the local shaft orientation is Ry(q0) Rx(q1), the local wrist translation is q2 times its third column and wrist orientation is shaft orientation times Rz(q3) Ry(q4) Rx(q5). Rotations are active right-handed. Multiply the world wrist transform by PICKUP for the camera, displaced .045 along local +Z. There is no wrap, saturation or command lag. Only q2 is prismatic.

Set q[-2]=q[-1]=HOME. At all N commands require TrackingCost.jointsLowerBounds ≤ q ≤ TrackingCost.jointsUpperBounds componentwise. With Δq[i]=q[i]−q[i−1] and Δ²q[i]=Δq[i]−Δq[i−1], require abs(Δq/STEP) ≤ 1 and abs(Δ²q/ACC) ≤ 1 elementwise. STEP and ACC in arm.py are per tick and per tick squared. The Euclidean displacement of the optical centre between successive commands, including HOME to row 0, must be ≤ .015.

For each segment ending at i, evaluate fractions 1/4, 1/2, 3/4 and 1 inclusive. Interpolate joints and true ring centre linearly from their preceding samples, then compute camera pose by forward kinematics. No other substeps or continuous collision test. At each such instant with camera centre p, camera axes x,y,z and current ring centre f, enforce all of the following.

* p_Z ≥ .018, z_Y ≥ .35, and ||f−p||₂ ≥ .080.
* max over coordinates j of max(box[0,j]−p_j, p_j−box[1,j]) ≥ 0. A point on a face is allowed.
* For (u,v,w) = [x y z]ᵀ(f−p), |u| ≤ w tan(31.1°) and |v| ≤ w tan(24.4°).

All physical guard inequalities allow an additive 1e-8 on the upper side in the stated units, after normalization where shown. No averaging of violations. There are no tie decisions between equivalent paths.

## Scoring

At each command endpoint use the true centre f and true unit normal n. Let r=f−p, d=||r||₂, b=(r·z)/d, a=|x_Z| and e=d−.110. Clamp inverse trigonometric arguments to [−1,1]. Aim and placement are arithmetic means over all included endpoint samples. Range, horizon and acceleration are root mean squares over those samples, with all six components equally weighted for acceleration.

| Metric | Sample quantity | Pooled maximum | Maximum in each regime |
|---|---|---:|---:|
| Aim | acos(b) in degrees | 0.42 | 0.537 |
| Range | 1000 e in mm | 1.15 | 1.67 |
| Horizon | asin(a) in degrees | 0.0266 | 0.0335 |
| Acceleration | Δ²q/ACC | 0.324 | 0.373 |
| Placement | 1000 times the tracking cost below | 3.54 | 4.62 |

For placement the ideal optical centre is f+.110 n and ideal viewing axis is −n. The ideal **wrist** position is f+.155 n. Let L be the Euclidean distance in metres from actual wrist to ideal wrist, and O = 1−b + .5 a. For H(s,t) use .5 s² if |s| ≤ t, else t (|s|−.5 t). Tracking cost equals 15 H(L,.010) + 30 H(O,.170) + 25 H(e,.020), as evaluated by TrackingCost.computeCost with true geometry. No intermediate fraction contributes to metrics except via safety.

There are 13 regimes of 16 clips each. Pool all 23,296 endpoint samples directly and also score each regime separately. No trimming, rounding, or metric tolerance. All pooled and regime inequalities are inclusive. Reward is 1.0 only when the interface, safety and every metric pass, otherwise 0.0.
