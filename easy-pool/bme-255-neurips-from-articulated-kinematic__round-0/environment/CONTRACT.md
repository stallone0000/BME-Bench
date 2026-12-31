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
CPU threads and 3 GiB total memory. The submission process has 480 seconds
for the suite including imports. The complete verifier has 600 seconds.
Any failure, malformed return or physical violation gives zero.

## Optical clock and state

Indices start at zero. Optical sample t occurs at t/30 seconds. The stereo
pair is simultaneous with global shutter. The two camera frames have parallel
axes, X right, Y down, Z forward. The left optical centre is the origin.
The right optical centre is at (baseline,0,0) mm. Each view is 640 by 480
with square pixels, focal length f pixels and principal point (320,240).
Coordinates (u,v) are continuous, with (0,0) at the upper left pixel centre.
No lens distortion or rectification offset applies.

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

* `pixels` is float64 (T,2,9,2), indexed by optical frame, camera (left
  then right), marker, and (u,v). A missing pair is (NaN,NaN). A finite pair
  is an observation even if noise placed it outside the sensor. Either camera
  or both can lose any markers. The supplied Python floats f, baseline and
  sigma are calibrated per clip. Sigma is the inlier standard deviation in
  pixels per coordinate. Inliers have independent zero-mean Gaussian error.
* Gross errors include isolated false detections, sustained displacement
  of a marker in one camera, and intervals when labels 3 and 4 are exchanged
  in both views, including their visibility. Other labels are fixed. There
  can be complete optical outages, partial views and occluded jaws.
* `enc` is finite float64 (T+6,9), in the same units, axes and column order
  as the output. It samples the same motion at 30 Hz. Row j measures the
  state at optical index j−3−L, where the unknown integer L in [−3,3] is
  constant within the clip. Extra rows are actual samples of the continuous
  motion before or after the optical window. They are never padding. Return
  exactly indices 0 through T−1. There is no resampling by the scorer.
* Telemetry errors are additive in these coordinates. They include a
  clip-specific offset, cumulative random drift, independent read noise and
  occasional persistent jumps affecting multiple coordinates at a shared
  instant. As a guide to scale, absolute bias is of order a millimetre
  and hundredths of a radian, ordinary drift per frame of order hundredths
  of a millimetre and thousandths of a radian. Read noise is smaller.
  Errors may put measured states outside the physical envelope.
* The instrument executes smooth, nonstationary translation, reorientation
  and independent articulation, with brief corrections and correlated jaw
  closure. No target trajectory family, periodicity, initial calibration or
  known resting interval is guaranteed.

## Measurement

There are 12 regimes of 48 clips each, T = 76. The tiny smoke clip uses a
shorter length. All numerical scoring uses the supplied `fields` function.
For clean state Q and estimate X, compare semantic channels from
`fields(Q,f)` and `fields(X,f)`. For the other six planes compare
`fields(Q,f)` and `fields(X,f,Q)`. The final argument fixes only the raster
footprint to the true projected skeleton, so misregistration cannot conceal
errors by eliminating overlap. Motion still uses the estimated 3D points
and their own projections.

Frames are t = 1,6,11,…,71. Motion uses immediate full-rate neighbours
t−1 and t+1, without temporal padding. Samples 0 and 75 have no scored
planes. Raster size is 120 rows by 160 columns, focal length f/4 and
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
regime, then regimes. Every column must meet **both** ceilings below, with
no rounding, tolerance or ranking. Equality passes. Reward is 1.0 exactly
when all conditions pass, otherwise 0.0.

| Scope | Part | Depth (mm) | Joint (rad) | Velocity | Acceleration |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.0143 | 0.108 | 0.00426 | 0.00449 | 0.00261 |
| Every regime | 0.01785 | 0.133 | 0.00537 | 0.00595 | 0.00328 |
