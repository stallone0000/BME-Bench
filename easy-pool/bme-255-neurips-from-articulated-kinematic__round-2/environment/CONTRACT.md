# Needle-driver tracking contract

## Submission

Edit the section **after** the line `# === TRACKING EXTENSION ===` in
`/workspace/action_utils.py`. Keep that line and everything above it byte-for-byte
unchanged. Define the following function there. Additional Python modules in
`/workspace` are allowed.

```python
reconstruct(pixels, enc, f, baseline, sigma) -> numpy.ndarray
```

One call receives one independent clip. Return a finite float64 array of
shape (T,9), one state per optical frame in acquisition order. All frames
count for validity, including optical gaps. The entire clip is available
offline. There is no look-ahead limit within a clip. A single interpreter
calls the function repeatedly. No cross-clip inference, files containing
answers, test inspection, process interaction, network access or modification
of the supplied operators is allowed. Use only the arguments for observations.
Keep module import silent. Use deterministic computation with at most two
CPU threads. The worker runs as an unprivileged user. Its peak resident set must be at most 3 GiB. The
480 second wall budget runs from worker setup through shutdown,
including import, test generation, transfers and reference scoring. The complete verifier has 600 seconds.
Any failure, malformed return or physical violation gives zero.

## Optical clock and state

Indices start at zero. Optical sample t occurs at t/30 seconds. This is the replay clock.
Both cameras use a global shutter. The delivered pair can be asynchronous. The two camera frames have parallel
axes, X right, Y down, Z forward. The left optical centre is the origin.
The right optical centre is at (baseline,0,0) mm. Each view is 640 by 480
with square pixels, focal length f pixels and principal point (320,240).
Coordinates (u,v) are continuous, with (0,0) at the upper left pixel centre.
This is the nominal projection and the target for replay. There is no lens
distortion. Delivered detections can have a residual image translation as
described below.

The nine columns in order are wrist X,Y,Z in mm, a three-component rotation
vector in radians, shaft angle a, left opening l and right opening r in radians.
The rotation is active and right-handed, from wrist-local into left-camera
axes. Its vector direction is the axis and its norm the angle. Zero is identity.
The supplied `landmarks` and `stereo` define the exact geometry. In local mm,
marker 1 is the wrist origin, 0 the proximal end of a 21 mm shaft pointing
along negative X at zero and toward negative Z as a increases. The jaw pivot
2 lies 7 mm along positive X. Tips 3 and 4 are 12 mm from the pivot, rotated
from positive X about local Z through +l and −r respectively. Markers 5–8
are fixed wrist fiducials in the array order given in the module. Labels
refer to the tool, independent of image ordering.

All output rows must obey these inclusive physical bounds. No postprocessing
or clipping by the verifier repairs violations.

| Quantity | Range |
|---|---|
| X, Y separately | −40 to 40 mm |
| Z | 50 to 125 mm |
| Rotation vector norm | 0 to 2.5 rad |
| a | −1.2 to 1.2 rad |
| l, r separately | 0 to 0.8 rad |

## Observations

All clocks below count frames at 30 Hz. Calibration, timing errors, outages,
motion, and associations can change between clips. No regime index is given.

* `pixels` is float64 (T,2,9,2), indexed by replay time, camera (left
  then right), marker, and (u,v). Missing detections are (NaN,NaN).
  Coordinates may fall outside the sensor. The three Python floats f,
  baseline and sigma are calibrated per clip. In the scored suite they
  lie in [530,625] px, [5.4,7] mm and [0.65,0.95] px respectively.
* At delivery t the nominal centre in camera c before image shift and label exchange is the
  `stereo` projection of the true pose at t−delay(t,c). Normally delay is zero.
  Unmarked queue bursts delay **all** landmarks in one view by a common
  integer 1–3 frames for 6–12 deliveries. At most one head is late at
  any t. Captures can thus be skipped or repeated, including captures
  before t=0.
* After projection, residual digital stabilization shifts **every** marker
  in a delivered view by the same unknown 2D vector in pixels. Thus even
  inliers can suggest false disparity or rigid motion. For each view the
  shift components are independent zero-mean Gaussian draws, independent
  across deliveries and heads conditional on a hidden noise scale. The
  per-coordinate standard deviation is normally 0.85–1.45 px and switches
  to 3.2–5.5 px during one or more unmarked intervals of 9–17 frames.
  Intervals may overlap. There is also independent zero-mean Gaussian
  localization noise of standard deviation sigma per marker coordinate.
  Neither image shift nor queue delay belongs in the replay pose.
* Each camera can independently exchange labels 3 and 4 in sustained
  intervals, including their visibility. Other labels are fixed. Gross
  errors include isolated false detections and sustained displacement
  of a single track in one camera, typically several to tens of pixels.
  There are scattered losses, complete outages of 6–10 frames, extended
  jaw occlusion and possible monocular windows. Defects can overlap.
* `enc` is finite float64 (T+6,9) in the output units, axes and order.
  The wrist bus (first six columns) and distal bus (last three) have
  **separate**, unknown integer lags Lw and Ld in [−3,3], constant per
  clip. Define w(j) = j−3−Lw and d(j) = j−3−Ld. At physical time t
  let p(t) be wrist position, v(t) its rotation vector, R(t) the corresponding
  rotation matrix, and u(t) = (a,l,r) in column form. Before additive errors
  the readouts at encoder row j are

  * Position, p(w(j)) + [R(w(j)) − R(w(0))] h in mm. The tool-centre
    registration was zeroed at the first wrist sample with a residual
    lever h fixed in wrist-local coordinates. Its unknown direction varies
    across clips and its norm is 5–10 mm.
  * Orientation, v(w(j)) in radians.
  * Distal, u(d(j)) + M [u(d(j)) − u(d(0))] + B [v(d(j)) − v(d(0))].
    M models gain error and cross-coupling between distal axes. B models
    the effect of wrist bend on the routed cables. Both are unknown,
    constant, signed 3 by 3 matrices. Entry magnitudes are at most 0.21
    for M and 0.19 for B, typically of order 0.1. The wrist contribution
    to the distal readout is sampled on the **distal** clock.

  Lags may coincide. Extra samples follow the underlying motion outside
  the scoring window. Return only indices 0 through T−1. No verifier
  resampling applies.
* Both buses have additive offsets (order 1 mm or 0.03 rad), cumulative
  random drift (order 0.02 mm or 0.001 rad per step), smaller independent
  read noise and persistent jumps at shared **row** boundaries. A jump
  can affect multiple channels on both buses at once, with either sign,
  typically 0.4–1.7 mm or 0.02–0.09 rad. Measured values can exceed the
  physical output bounds.
* Motion includes smooth nonstationary translations, reorientation,
  independent articulation, rapid corrections and correlated closure.
  There is no promised trajectory basis, resting period or calibration
  segment. The four operating regimes emphasize rapid transport and
  reorientation, asymmetric fine closure with cable coupling, camera
  queueing with vibration, and combined disturbances with longer
  occlusions. All include simultaneous defects.

## Interface and sensor checks

The same validity requirements apply to three unscored boundary clips
(T=10,26,26), including short motion, an out-of-range encoder and missing
optics at both ends with out-of-image detections. Checks outside the
scored suite can use simpler measurements, including zero lag, no
cross-coupling, no lever or image shift, clean or padded telemetry, f=550–560, baseline=6 and
sigma=0.5–0.8. The stationary smoke fixture checks the interface only.

Two paired checks (T=40) require genuine sensor response. Each pair uses
the same noise realization and zero lag. With unchanged encoder, displacing
the whole true optical trajectory by +3.5 mm in X must increase mean
returned X by at least 1.5 mm over the clip. With identical optics missing
at t=12 through 27 inclusive, compare encoder X perturbations
±4.5 exp(−0.5 ((j−3−20)/3)²) mm at row j. Mean returned X for the positive
case minus the negative case over t=16 through 23 inclusive must be at
least 2 mm. All probe outputs must obey the same physical limits.
One scored clip per regime is also repeated in reverse regime order after
the suite. Maximum absolute change across any returned entry must be
at most 1e−12. These checks are mandatory and contribute no score averages.

## Measurement

There are 4 regimes of 144 clips each, T = 76. The tiny smoke clip uses a
shorter length. All numerical scoring uses the supplied `fields` function.
For clean state Q and estimate X, compare semantic channels from
`fields(Q,f)` and `fields(X,f)`. For the other six planes compare
`fields(Q,f)` and `fields(X,f,Q)`. The final argument fixes only the raster
footprint to the true projected skeleton, so misregistration cannot conceal
errors by eliminating overlap. Motion still uses the estimated 3D points
and their own projections.

Scored centres are t = 1,6,11,…,71. Motion uses immediate full-rate neighbours
t−1 and t+1, without temporal padding. Frame 0 contributes to motion at frame 1.
All frames count for physical admissibility. Raster size is 120 rows by 160 columns, focal length f/4 and
principal point (80,60) in the left view. Projected endpoints truncate
toward zero. OpenCV line drawing with thickness 3 and default LINE_8 clips
at the image boundaries. Paint 0→1, 1→2, 2→3, 2→4 in that order, last
writer wins. The three binary labels are shaft, wrist and combined jaws.

Per bone, depth in metres is the mean endpoint Z, and local rotation is
0, a, l or r in paint order. Motion uses SI 3D centred velocity and second
difference, dt = 1/30 s. The perspective differential at the current point
gives horizontal and vertical velocities in reduced pixels/s. Divide by
400 for each image velocity, 0.2 m/s for axial velocity and 4 m/s² for
3D acceleration magnitude. Saturate signed values to [−1,1], magnitude
to [0,1], then average endpoints. The provided float32 raster planes are
authoritative. The verifier promotes values to float64 before differences.

Let F be the true foreground, J its wrist and jaw subset, and S and A the
sets of occupied (row,column,label) triples in true and estimated semantic
maps. Each error below is computed per scored frame. A mean over an empty
subset is zero. True foreground is always present.

| Error | Definition |
|---|---|
| Part | 1 − 2 cardinality(S ∩ A) / (cardinality(S) + cardinality(A)) |
| Depth | 1000 times mean absolute depth difference over F, in mm |
| Joint | Mean absolute local rotation difference over J, in radians |
| Velocity | Mean Euclidean norm over F of the three-component normalized velocity difference |
| Acceleration | Mean absolute normalized acceleration magnitude difference over F |

Average each column arithmetically over frames within clip, then clips within
regime, then regimes. Every column must satisfy the pooled ceiling and the corresponding
ceiling in each of the four regimes. Compare using float64 arithmetic with
no rounding, tolerance or ranking. Equality passes. Reward is 1.0 exactly
when all conditions pass, otherwise 0.0.

| Scope | Part | Depth (mm) | Joint (rad) | Velocity | Acceleration |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.0292 | 0.1134 | 0.00599 | 0.00316 | 0.001275 |
| Transport | 0.0275 | 0.1125 | 0.00563 | 0.00347 | 0.001655 |
| Closure | 0.0268 | 0.1057 | 0.0056 | 0.00288 | 0.000995 |
| Queue | 0.0312 | 0.1155 | 0.00563 | 0.00315 | 0.00124 |
| Combined | 0.0336 | 0.1305 | 0.0076 | 0.00343 | 0.00133 |
