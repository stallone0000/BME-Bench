# Dynamic rotational angiography with an interleaved detector

## Deliverable

Complete both `gaussian_renderer.prepare(scan, uv, axial, radial)` and
`scene.gaussian_model.GaussianModel.fit(self, state)` in their current source
files. The first function prepares your acquisition model and returns any
in-memory state. The second uses it with `self.scan` to estimate the dynamic
scene. Both files must change. Keep the original geometry, opacity and
projection APIs operational. You may add helpers or compiled code in
`/workspace`. Keep `driver.py`, `scene/__init__.py` and `utils/` unchanged.
Only the call chain in `driver.reconstruct` runs. The evaluator renders the
returned parameters independently with the original geometry and opacity code.
A separate executable writing predictions cannot replace these calls.

One isolated Python 3 worker imports the workspace once and calls the driver
sequentially for independent studies. All frames of the current study are
available at once. Use only its inputs, without modifying them. No cross-study
fitting or use of test files, labels, seeds or case order. Deterministic
execution only. Cache code or compiled kernels if useful. No stdin or stdout
from your implementation, including imports and builds. Use stderr for
diagnostics. Use at most two CPU cores offline. The container sets OpenBLAS,
OpenMP, MKL and Torch thread counts to two and the OpenMP wait policy to
passive. There is no GPU. The outer verifier has 600 seconds including startup,
compilation and scoring. Within that, elapsed wall time from verifier
initialization through scoring and the repeat must be at most 585 seconds. The
larger of worker and child peak RSS (Linux RUSAGE_SELF and RUSAGE_CHILDREN)
must be at most 3072 MiB. The environment has 4096 MiB for all processes
together. The single blank smoke study checks the interface only and has
smaller shapes.

The two required files must differ in bytes from their originals. Do not add
files under utils/ (Python bytecode caches ignored). The driver must call
project, prepare and fit once each in that order, including on the blank probe
in smoke.py. Pass the exact state object from prepare to fit. The isolated
worker must import and run successfully. The scan keys, shapes, dtypes and
array contents must remain unchanged. Geometry checks compare project,
get_covariance (scalar 1 and modifier [0,1,1]) and opacity_at with a supplied
offset table against the originals at matching shapes using finite NumPy
arrays. The parity probe uses the first four grading cameras, offsets sampled
in [0,0.5] and times 0, 0.13, 0.5, 0.87 and 1. Compare with absolute and
relative tolerance 1e−12 each (absolute error ≤ 1e−12 + 1e−12 times absolute
reference). After the suite, the first graded scan is repeated. Maximum
absolute change across all returned elements must be ≤ 1e−9. A blank probe has
no accuracy threshold. It is still subject to all output and integrity checks.

## Arrays and clock

All inputs are NumPy float64 except zero-based int64 branch IDs. Graded studies
have B=14 candidate vessel segments with L=12 primitives each, N=B L, K=10
knots, H=60 and 17 to 20 acquired views F. The scan is a dict.

|key|shape|meaning|
|---|---|---|
|xyz|N,3|fixed world centers in mm, isocenter at zero|
|rotation|N,4|nonzero local-to-world quaternion, scalar first, normalized by the model|
|scale|N,3|nominal Gaussian standard deviations in mm along tangent and two transverse axes|
|branch|N|contiguous blocks in ascending ID, proximal to distal inside each block|
|base|N|fixed dimensionless baseline opacity|
|knots|K|normalized times k/(K−1), endpoints included|
|time|F|strictly increasing exposure times in [0,1], including 0 and 1|
|camera|F,4,4|one nominal camera per exposure, packed as below|
|image|F,H,H|signed noisy subtraction intensity, dimensionless, indexed [frame,row,column]|

Each underlying projection is instantaneous at the listed time, with no time
offset or wrap. The recorded frame also contains detector memory as defined
below. Junctions can have coincident primitives belonging to distinct branches.
Keep every row, including both sides of a tie. Width is constant along a
segment up to the supplied nominal scale. World centers and local frames are
fixed. The anatomical ordering does not guarantee flow direction.

The synthetic studies include transit delay, dispersion, focal attenuation and
recirculation. Pulses vary in shape, with asymmetric or log-normal first
passage, a weaker late return, and local variation in peak strength. Some
branches also fill from the distal end via a collateral. The two fronts can
overlap or produce separate peaks, with their relative contributions changing
along the branch. A pulse may extend beyond the scan. Neither arrival times nor
the presence or extent of collateral supply is annotated. Graded base opacity
is 0.018. Only the offset is scored as P.

## Required result

Return `(P, R, D)` from fit. All three must be finite NumPy float64 arrays.
Bounds are inclusive with no numerical grace. No batch axis.

|array|shape|bounds|meaning|
|---|---|---|---|
|P|N,K|[0,0.8]|additive opacity above base, in direct intensity units|
|R|B|[0.6,1.4]|true transverse standard deviation divided by nominal|
|D|F,2|[−2,2]|translation of the optical center in pixels, column then row|

The arrays describe one scene at all times. Opacity is base plus the piecewise
linear interpolant of that row of P at the knot times, including the exact
endpoint values. No nonlinear activation. D translates each frame after the
geometric correction below. Absolute shifts are required, including the first
frame. An exception, protocol violation, unchanged required module, change to a
protected module, invalid shape, dtype, range or nonfinite value fails the
entire suite.

## Imaging conventions

For a packed camera C, the first three rows map homogeneous world points to
camera (x,y,z) in mm, with positive depth z. C[3,0] stores focal length f in
pixels. Remaining last-row entries are zero. Projection is perspective with
center ((H−1)/2,(H−1)/2) plus f(x/z,y/z). Pixel centers are integer
(column,row) in [0,H−1]² from the upper left, right and down positive. Only
those centers are sampled. No padding, resampling or pixel integration.

The supplied projection code defines the geometry. The arguments to prepare are
nominal, unshifted `uv[F,N,2]` in pixels and two covariance contributions
`axial[F,N,2,2]` and `radial[F,N,2,2]` in pixel². They include the camera
Jacobian. The first includes the detector variance of 0.3 pixel² on each
diagonal. For primitive i let C0 be axial plus radial times R[branch[i]]².

## Unobserved acquisition geometry

During acquisition, each exposure has a residual similarity transform about the
principal point o = ((H−1)/2,(H−1)/2). It represents changes in roll and
magnification. With I₂ the identity and Mᵀ the transpose, use

```
M_f = [[1+g_f, −h_f], [h_f, 1+g_f]]
center = o + M_f (uv − o) + D[f]
covariance = M_f (C0 − 0.3 I₂) M_fᵀ + 0.3 I₂
```

The dimensionless coefficients satisfy |g_f| ≤ 0.075 and |h_f| ≤ 0.12. Both
vary with low-frequency flex, jitter and one to three shared slip events with
separately signed changes. They can saturate at the bounds. D has its own
drift, jitter and transient or sustained jumps. Neither the first frame nor the
average transform is constrained to be the identity. The detector variance
stays fixed in pixel units. The transform preserves orientation and does not
rescale opacity. Clean grading views use M = I₂ and D = 0. The public project
function always returns nominal geometry.

For displacement h from the resulting center, squared distance q is h
transposed times the inverse covariance times h. The primitive's coverage
equals its opacity times exp(−q/2) for q ≤ 25 and zero otherwise. All sources
have unit brightness over black. Clean intensity is one minus the product of
one minus coverage over all primitives in input order. There is no other
cutoff, clipping or depth tie rule.

## Acquisition channel

Let I_f be the projection after geometric correction, including D[f]. Even rows
(zero-based) belong to bank r=0 and odd rows to r=1. Write d=+1 for bank 0 and
d=−1 for bank 1. Within a row, at column u, use

```
T_f(u) = 0.45 I_f(u−d) + 0.33 I_f(u−2d) + 0.22 I_f(u−3d)
S_f    = (1−a[f,r]) I_f + a[f,r] T_f
Y_−1   = 0
Y_f    = (1−b[f,r]) S_f + b[f,r] Y_(f−1)
image[f] = Y_f + background_f + streaks_f + noise_f
```

Use zero outside the row for T. Retained signal stays at the same detector
pixel as the camera and geometric correction change. The readout trail
fractions a and persistence fractions b are in [0.02,0.46]. Each of the four
sequences has its own weak and strong response periods, with one to three
abrupt switches, drift and fluctuations. Switches can occur at different times.
Memory continues through each switch. No bank exchanges charge with the other.
These are synthetic response models.

Additive effects enter after persistence. Residual subtraction fields include
low-order trends and broad smooth lobes (spatial standard deviation of the
combined field 0.012–0.019 in intensity units). One to three signed streaks per
frame are single rows or columns or oblique Gaussian ridges (0.45–0.90 pixel
standard deviation), absolute amplitudes 0.065–0.155. Independent zero-mean
Gaussian read noise has framewise standard deviation 0.018–0.026. Intensities
are signed and unclipped. Return only P, R and D. Flex coefficients, detector
responses and flow regimes are unobserved. No acquisition channel effects enter
the grading views.

## Grading

For each study compare the returned arrays to the corresponding hidden truth.
Let E(A,T) = sqrt(sum((A−T)²)/sum(T²)), summed over every indicated element,
with T the truth. Denominators are positive. Use float64, no epsilon and no
rounding. Clean images are rendered from P,R at zero shift for both truth and
prediction. Use 14 views with t=(j+0.5)/14 for j=0…13, azimuth a=2.3−4.6t and
pitch b=0.24 cos(7t) in radians. The rows of C are

```
[cos a,        -sin a,         0,       0]
[sin b sin a,   sin b cos a,  -cos b,   0]
[cos b sin a,   cos b cos a,   sin b, 150]
[150,           0,             0,       0]
```

There are four regimes of 48 independent studies each, identified here by F.
The 20-view studies stress persistence, 19-view studies readout changes, flex
and translation, 18-view studies rapid mixed-direction passage, and 17-view
studies limited arc and crowding. All mechanisms may occur in every regime. The
regime score is the arithmetic mean of its study errors. The pooled score is
the arithmetic mean of the four regime scores. Compute each column
independently. Every one of the 30 scores must be at or below its own limit.
Reward is 1.0 for passing every check and 0.0 otherwise.

All errors are nonnegative. If, for the same metric in every regime, the
accumulated error sum already exceeds 48 times that regime's ceiling, the
verifier may end grading early with reward 0.0. Even perfect remaining cases
could not recover a pass. In this case reported scores are optimistic lower
bounds with zeros for the unprocessed cases. The repeat and integrity checks
still run on the processed portion. A pass requires all 192 studies.

|Error|Definition per study|
|---|---|
|View|E on the entire stack of clean views|
|Thin|E on P for rows with nominal scale[i,1] strictly below 0.75 mm|
|Change|E on adjacent differences P[:,k+1]−P[:,k] over all rows and k=0…K−2|
|Width|Mean absolute error of R over all B segments|
|Motion|Mean over all F frames of the Euclidean distance between predicted and true D in pixels|
|Quiet|sqrt(mean((P predicted − P true)²)) on entries where P true is strictly below 0.065|

|Ceiling|View|Thin|Change|Width|Motion|Quiet|
|---|---:|---:|---:|---:|---:|---:|
|Pooled|0.047187|0.10826|0.23616|0.025574|0.058772|0.009386|
|F=20|0.043894|0.10183|0.22394|0.024361|0.058359|0.0089973|
|F=19|0.046297|0.10685|0.23362|0.024482|0.063919|0.0093957|
|F=18|0.056152|0.12803|0.26714|0.027375|0.061659|0.010217|
|F=17|0.049712|0.11178|0.2522|0.028012|0.059159|0.0099666|
