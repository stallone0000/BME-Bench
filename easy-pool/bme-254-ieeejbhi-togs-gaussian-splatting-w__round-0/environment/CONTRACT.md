# Sparse rotational subtraction angiography

## Deliverable

Complete both `gaussian_renderer.prepare(scan, uv, axial, radial)` and
`scene.gaussian_model.GaussianModel.fit(self, state)` in their current source
files. The first function prepares your acquisition model and returns any
in-memory state. The second uses it with `self.scan` to estimate the dynamic
scene. Both files must change. Keep the original geometry, opacity and
projection APIs operational. You may add helpers or compiled code in
`/workspace`. Keep `driver.py`, `scene/__init__.py` and `utils/` unchanged.
Only the call chain in `driver.reconstruct` runs. The evaluator renders the
returned parameters independently with the original geometry and opacity
code. A separate executable writing predictions cannot replace these calls.

One isolated Python 3 worker imports the workspace once and calls the driver
sequentially for independent studies. All frames of the current study are
available at once. Use only its inputs, without modifying them. No cross-study
fitting or use of test files, labels, seeds or case order. Deterministic
execution only. Cache code or compiled kernels if useful. No stdin or stdout
from your implementation, including imports and builds. Use stderr for
diagnostics. Work offline on two CPU cores, within 3 GiB total and 600 seconds
for the entire verification including startup and scoring. There is no GPU.
The single blank smoke study checks the interface only and has smaller shapes.

## Arrays and clock

All inputs are NumPy float64 except zero-based int64 branch IDs. Graded
studies have B=14 candidate vessel segments with L=12 primitives each,
N=B L, K=10 knots, H=60 and 15 to 20 acquired views F. The scan is a dict.

|key|shape|meaning|
|---|---|---|
|xyz|N,3|fixed world centers in mm, isocenter at zero|
|rotation|N,4|nonzero local-to-world quaternion, scalar first, normalized by the model|
|scale|N,3|nominal Gaussian standard deviations in mm along tangent and two transverse axes|
|branch|N|contiguous blocks in ascending ID, proximal to distal inside each block|
|base|N|fixed dimensionless baseline opacity|
|knots|K|normalized times k/(K−1), endpoints included|
|time|F|strictly increasing exposure times in [0,1], including 0 and 1|
|camera|F,4,4|one calibrated camera per exposure, packed as below|
|image|F,H,H|signed noisy subtraction intensity, dimensionless, indexed [frame,row,column]|

Each exposure samples the instantaneous signal at its listed time.
No time offset, temporal averaging or wrap. Vessel junctions can have
coincident primitives belonging to distinct branches. Keep every row,
including both sides of any such tie. Width is constant along each segment
up to its supplied nominal scale. Centers and rotations never move.
There is a first passage of contrast with transit delay and dispersion,
a weaker late return and possible localized attenuation. Branches need
not have identical timing, amplitudes or pulse shapes. Observed intensities
include frame-dependent additive noise, smooth residual fields and signed
line artifacts. They can be negative or exceed one. Detector translation
can drift and jump. None of these nuisances appears in the clean target.

## Required result

Return `(P, R, D)` from fit. All three must be finite NumPy float64 arrays.
Bounds are inclusive with no numerical grace. No batch axis.

|array|shape|bounds|meaning|
|---|---|---|---|
|P|N,K|[0,0.8]|additive opacity above base, in direct intensity units|
|R|B|[0.6,1.4]|true transverse standard deviation divided by nominal|
|D|F,2|[−2,2]|acquired center minus calibrated center in pixels, column then row|

The arrays describe one scene at all times. Opacity is base plus the
piecewise linear interpolant of that row of P at the knot times, including
the exact endpoint values. No nonlinear activation. D translates all
projected centers of that frame equally after projection, with no change
to covariance. Absolute shifts are required, including the first frame.
An exception, protocol violation, unchanged required module, change to a
protected module, invalid shape, dtype, range or nonfinite value fails the
entire suite.

## Imaging conventions

For a packed camera C, the first three rows map homogeneous world points
to camera (x,y,z) in mm, with positive depth z. C[3,0] stores focal length f
in pixels. Remaining last-row entries are zero. Projection is perspective
with center ((H−1)/2,(H−1)/2) plus f(x/z,y/z). Pixel centers are integer
(column,row) in [0,H−1]² from the upper left, right and down positive.
Only those centers are sampled. No padding, resampling or pixel integration.

The supplied projection code defines the geometry. The arguments to
prepare are unshifted `uv[F,N,2]` in pixels and two covariance contributions
`axial[F,N,2,2]` and `radial[F,N,2,2]` in pixel². They include the camera
Jacobian. The first includes the detector variance of 0.3 pixel² on each
diagonal. The full covariance for primitive i is axial plus radial times
R[branch[i]]². For displacement h from the shifted center, squared distance
q is h transposed times the inverse covariance times h. The primitive's
coverage equals its opacity times exp(−q/2) for q ≤ 25 and zero otherwise.
All sources have unit brightness over black. Clean intensity is one minus
the product of one minus coverage over all primitives in input order.
There is no other cutoff, clipping or depth tie rule.

## Grading

For each study compare the returned arrays to the corresponding hidden
truth. Let E(A,T) = sqrt(sum((A−T)²)/sum(T²)), summed over every indicated
element, with T the truth. Denominators are positive. Use float64, no
epsilon and no rounding. Clean images are rendered from P,R at zero shift
for both truth and prediction. Use 14 views with t=(j+0.5)/14 for j=0…13,
azimuth a=2.3−4.6t and pitch b=0.24 cos(7t) in radians. The rows of C are

```
[cos a,        -sin a,         0,       0]
[sin b sin a,   sin b cos a,  -cos b,   0]
[cos b sin a,   cos b cos a,   sin b, 150]
[150,           0,             0,       0]
```

Every regime contains ten independent studies. Each regime score is the
arithmetic mean of its ten study errors. The pooled score is the arithmetic
mean of all 12 regime scores, independently for each column of errors.
Every pooled score and every regime score must be at or below the respective
limit. Reward is 1.0 for passing all checks and 0.0 otherwise.

|Study error|Pooled limit|Each regime limit|
|---|---:|---:|
|E on the entire stack of clean views|0.041|0.052|
|E on P restricted to rows with nominal scale[i,1] strictly below 0.75 mm|0.098|0.1215|
|E on adjacent differences P[:,k+1]−P[:,k] over all rows and k=0…K−2|0.17|0.217|
|sqrt(sum of squared R errors / B)|0.0375|0.04745|
|sqrt(sum of squared D errors over both coordinates and all frames / F), pixels|0.0605|0.077|
|Spurious enhancement, sqrt(mean(max(P predicted − P true, 0)²)) over entries where P true is strictly below 0.02|0.00457|0.00604|

The two geometric regime limits in the table apply to scans with F ≥ 18.
For F < 18, the regime width limit is 0.0516 and the regime shift limit is
0.092 pixels. A regime has a single F. Shorter scans have fewer angles to
constrain each segment width and less information about the passage during weak exposures.
All pooled limits apply unchanged.
