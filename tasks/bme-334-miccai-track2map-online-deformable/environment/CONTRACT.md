# Calibrated tissue mapping

## Lifecycle

Use Python 3.12 with the installed CPU libraries. Only `run.py` and `deformation.py` are submitted. Retain the public classes and signatures. Helpers may live in either module. The evaluator uses fresh copies of these two files alongside byte-checked `operators.py`, `pose_utils.py` and `session.py`. The engine calls the two modules directly. No entry point, output file or separate executable participates.

The camera and tissue start at a known reference state at time 0. A new Session constructs one Reconstruction and one Deformation per episode using the same four arguments. Subsequent calls are consecutive keyframes at 0.2 s intervals, starting at time index 1. All measurements in one call refer to the same exposure. The camera can move, stop and resume. No future frames, warm-up, padding, late correction or reset inside an episode. Time 0 is never scored. All later frames count, including the first. Keep state per instance and treat inputs as read-only.

* `rest` is an (N,3) world array of Gaussian centers in mm. This curved phantom is sampled on an H by W material grid, with N = H W. The outermost row and column on each side are physically fixed in world coordinates. The interior moves smoothly under physiological loading, local instrument pressure, shear and release. The fixed rim is a property of the true surface. There is no separate output equality test for rim estimates.
* `shape` is (H,W). Rows go down (+Y at rest), columns right (+X), ID = row W + column, zero based. Both dimensions are odd. Scored grids are 25 by 33 with 1.375 mm pitch in reference X and Y centered at (0,0). Reference Z is positive, roughly 60–80 mm. Correspondences never change row order.
* `intrinsics` is (fx,fy,cx,cy,b) as a length-5 array. Focal lengths and principal point are in pixels. Rectified baseline b is in mm. Image size is 640 by 480. Pixel centers run from (0,0) at top left to (639,479) at bottom right inclusive. Coordinates are continuous. There is no lens distortion, image resampling or rounding.
* `topology` is the shared SparseMap defined in operators.py. Its tensors are CPU tensors. All floating input arrays are NumPy float64. Return real floating arrays, converted to float64 for scoring.

## Frame interface

1. `Reconstruction.estimate(tracks, prior, stats, previous, surface)` returns a finite (6,) body increment. `previous` is the last committed 4 by 4 camera-to-world transform, initially identity. `surface` is the last committed dense world array, initially rest.
2. `Deformation.update(tracks, pose, previous_surface)` receives the same observations, the newly committed camera-to-world pose and the same previous dense surface. It returns finite (M,3) absolute world displacements in mm from the reference controls. The map is committed immediately.

`tracks` has shape (N,4). Each row contains (u,v,z,q) at that material ID. Four zeros mean unobserved, including masked tools and out-of-frame samples. A positive confidence q in (0,1] gives an observed 2D position. z=0 then means missing depth only. Positive z is measured optical-axis depth in mm corresponding to rectified disparity fx b / z in pixels. Confidence is imperfect. Expect subpixel localization noise, gross mismatches, partial obscuration, independent depth failures and spatially varying, temporally correlated disparity bias. Measurement errors can affect rim samples too. There is no measured RGB or absolute camera motion flag.

`prior` is None or a noisy absolute (4,4) camera-to-world kinematic estimate for this exposure in the same gauge. Its reliability is unknown and it may disappear. `stats` is the output of Motion.statistics for the previous and current observed tracks, or None on frame 1 or insufficient support. Values describe unweighted flow directions in radians and magnitudes in pixels. See operators.py for the exact fields and validity rules.

Camera local axes point right, down and forward. For column coordinates a pose T=(R,t) maps a local point p to Rp+t. Projection of a world point P uses (X,Y,Z) = Rᵀ(P−t) and π = (fx X/Z + cx, fy Y/Z + cy). The committed pose equals previous times `se3_exp_map` of the returned vector. Entries 0–2 are the right-handed rotation vector in radians, entries 3–5 the translational Lie algebra coordinates in mm. The translation part of the exponential includes the rotation-dependent Jacobian. The supplied implementation defines the small-angle convention.

Controls are the even rows crossed with the even columns in row-major order, including the boundary, M = ((H+1)/2)((W+1)/2). The scored surface P is exactly SparseMap.read of the returned offsets. For each rest center this adds a normalized weighted combination of nine control offsets to that center. The authoritative indices, weights and denominators are `neighbours`, `neighbour_weights` and `neighbour_weights_sum` in the supplied topology. Indices refer to control order. Distance ties follow these stored entries from the installed KDTree. There is no boundary extension, clipping or special interpolation at control sites.

## Required invariants

At each frame the two three-vector increment norms must be ≤0.25 rad and ≤12 mm respectively. Every control component must be within [−18,18] mm. Every reconstructed optical Z must lie in [20,120] mm inclusive. Each material cell with corners TL, TR, BL, BR must preserve orientation in the world XY plane. For both ordered triangles (TL,TR,BL) and (BR,BL,TR) the 2D determinant of (second minus first, third minus first) must be strictly positive. These are phantom validity checks.

## Binary evaluation

There are 12 hidden regimes, each with 24 independent episodes of 18 scored frames. A star (★) denotes latent truth. For each metric within a regime take the square root of the sum of squared residual norms divided by the total number of samples across all frames and episodes. Each vector counts once. The pooled value is the root mean square of the twelve regime values, with equal regime weights. No gauge fit, scale correction, pixel clipping, masking beyond the definitions below, rounding or tolerance. All pooled values and every individual regime value must be at or below the respective limits.

|Metric and residual|One sample per|Pooled|Each regime|
|---|---|---:|---:|
|Camera center, t − t★ (mm)|frame|0.097|0.1165|
|Rotation, principal angle of R R★ᵀ in [0,180] degrees|frame|0.075|0.0895|
|Surface, P − P★ (mm)|center in every frame|0.143|0.169|
|Hidden overlay, π(T,P) − π(T★,P★) (pixels)|center with q=0 in that frame|0.183|0.215|
|Stretch, (L − L★)/L₀ (dimensionless)|edge in every frame|0.014|0.0155|

Stretch uses every horizontal and vertical nearest-neighbor material edge once, with no diagonals or wraparound. L, L★ and L₀ are 3D edge lengths on the committed, true and rest surfaces respectively. Overlay uses the committed camera and surface against the true camera and surface at the same ID, even outside the sensor rectangle.

A valid complete run meeting every limit earns 1. Any violation earns 0. Use only the supplied inputs, deterministic computation and per-episode state. No external data, test inspection, harness modification or cross-episode learning. Evaluation uses a CPU worker with one numerical thread, two container CPUs and a 600 second verifier timeout including startup and scoring. Keep combined memory under 3 GiB. The worker runs unprivileged in a temporary directory. Standard input and output belong to the engine. Use stderr for diagnostics. The tiny smoke session checks array plumbing only.
