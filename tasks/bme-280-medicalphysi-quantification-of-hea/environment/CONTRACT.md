# Serial neck surface recovery

## Submission

Append code to `/workspace/helpers.py` including a definition of
`recover(case)` that supersedes the stub. Keep all existing bytes intact.
Place all submission code in that suffix. The worker imports the module
once, then calls the function serially for independent courses. Use installed
Python packages on CPU. No external data, processes, file or network I/O,
test inspection, persistent information between courses, modification of
the measurement functions or runtime patching. Treat the input as read-only.
Return the same result every time. The verifier uses a separate copy of the
fixed measurement logic. It ignores standalone programs. The time allowance
for the entire suite including measurement is 600 seconds on two CPUs.
Stay within 3 GiB combined working memory.

## Geometry and clock

All lengths are mm. The common axial slab has Z planes spaced by 3,
with z = 3i at plane i. The right-handed planning frame has +x to patient
left, +y posterior and +z superior. Azimuth j is θ = 2πj/A from +x
toward +y. Indices start at zero. A radius r denotes the point
(r cos θ, r sin θ, 3i). Every skin section is star-shaped with respect
to the axis. The A distinct angles span one turn without duplicating
the endpoint. Each contour closes from A−1 to 0 by a straight segment.
There is no wrap or padding across axial boundaries. The slab has already
been restricted to the common extent of the available scans.

One call covers one acquisition history up to and including its last
fraction F. The planning scan at fraction 0 is exact. All scans in this
prefix may inform every output in this call, including reconstruction
of earlier scans. There are no later observations, no imputed days and
no outputs between acquisitions. F is 5, 10 or 15. The acquired fractions
are the initial portion through F of (1, 3, 5, 8, 10, 12, 15). T is their
count. Each regime has four independent courses per horizon.

## Input

`case` is a dict of NumPy arrays. Values are float64 except integer
`fx`. Z is 16–22 and A is a multiple of eight from 64 through 88.
The following are the full set of keys.

| Key | Shape | Meaning |
|---|---|---|
| plan | Z,A | Planning skin radii |
| target | Z,A | Outer planning target envelope, sampled on the same rays. Only the specified bilateral arcs count |
| mask | Z,A | Nominal inner shell radius in the planning setup |
| jaw | 1,3 | Inferior mandibular landmark in planning xyz, on a slice |
| fx | T | Increasing treatment fraction numbers |
| bone | T,24,2 | Paired bony landmark offsets, scanner minus planning xy |
| offset | 33 | −16 through +16 inclusive, step 1 |
| hu | T,Z,A,33 | Cone-beam intensity samples in approximate Hounsfield units |
| sigma | T | Nominal radial Gaussian point spread standard deviation in mm |
| thickness | () | Nominal shell thickness along rays in mm |
| plastic | Z,A | Effective material contrast of the perforated shell relative to the tissue–air difference, dimensionless |

The scanner frame shares axes, angles and planes with planning. In each
scan the body has an unknown common residual xy translation of up to
2.5 mm per component, applied **after** anatomical change. Bony offsets
include submillimetre localization noise and a minority of correlated
mismatches that can span several mm. There is no rotational or axial
setup error. The translated polygon is intersected by scanner rays.
Sample k on ray (i,j) lies at scanner radius
`plan[i,j] + offset[k]` even when the patient moves. A missing ray has
33 NaNs. All other samples are finite. Missing sectors and scattered
missing rays still require complete output. No samples beyond the
specified offsets are implied.

## Acquisition context

Phantoms include gradual diffuse tissue loss, faster localized regression,
transient swelling and scan-specific smooth soft tissue motion. Several
can coexist. Changes tend to be spatially coherent over multiple slices
and rays. A focal change may span only a few angles. Skin can move
several mm in either direction, occasionally over 10 mm inward.

Profiles cross approximately uniform soft tissue (near 0 HU), possibly
a gap of air (near −1000 HU), a thin shell and air again. The shell
is fixed to the scanner setup near `mask`, with small smooth offsets.
It yields outward where necessary to accommodate the translated skin
and can be in near contact. Its actual inner surface cannot cut through
skin. `plastic` gives the nominal increase above air in units of 1000 HU,
with local uncertainty of order 0.1 in those units. Finite resolution
mixes all interfaces. Typical blur is around one mm with small local
variation. Local gain and shading vary by several percent. Samples
also contain noise of order 100 HU, occasional localized oscillatory
streaks and concentric ring artifacts comparable to the polymer signal.
The rings depend on absolute scanner radius and can contain several
superposed oscillations with periods of a few to a dozen mm. Coherence
extends across azimuths, with slowly varying amplitude across slices.
Acquisitions can differ in phase, spectrum, blur, setup and missing
field of view. These are statistical descriptions. No exact noise
realization, shell motion or deformation parameters are given.

## Return and measurements

Return one finite NumPy float32 or float64 ndarray shaped (T,Z,A).
Each entry is a **planning-frame skin radius** in [20,120] inclusive,
after removing setup displacement. Return no CT row, labels, confidence
or extra channels. All measurements use float64 and all error limits
are inclusive without rounding. The same measurement definitions apply
to recovered radii R and latent registered radii Y.

* All surface comparisons include missing sectors. Write D = R − Y.
  Skin error is the mean of |D|. Detail error is the mean of
  |D[t,i,j] − D[t,i,(j−1) mod A]|. These use all t,i,j.
* For each scan keep planes 4 through Z−5 inclusive for both target and
  skin. Score target points where |cos θ| > 0.60. Clearance C is the
  shortest 3D Euclidean distance from each such target point to any
  retained skin **vertex** of that scan, across all angles. It is negative
  if target radius exceeds skin radius on the same ray, positive inside,
  zero at contact. Equal nearest distances have identical value.
  Target error is the mean of |C(R) − C(Y)| over scans and scored points.
* Neck planes are 3 through one plane below the jaw, inclusive.
  Partition j in increasing order into eight consecutive blocks of A/8
  angles starting at j = 0. For each scan and block, G is the maximum,
  over nominal mask vertices in that block on neck planes, of the unsigned
  minimum 3D Euclidean distance to any skin vertex on any neck plane
  of that scan. All skin angles participate in every minimum. This
  measurement always uses the nominal mask in planning coordinates.
  Mask error is the mean of |G(R) − G(Y)| over scans and blocks.
* At every neck plane, S is the enclosed polygon area in mm² using
  straight edges, equal to half the sum of x[j] y[j+1] − y[j] x[j+1]
  around the closed contour. Let P be 100(S/S_plan − 1) in percentage
  points. Area error is the mean of |P(R) − P(Y)| over scans and neck
  planes. For each neck plane B is F times the unweighted least squares
  slope with intercept of P against actual fraction number, including
  the planning pair (0,0). Thus B = F Σ(f−mean(f))P_f / Σ(f−mean(f))².
  Trend error is the mean of |B(R) − B(Y)| across neck planes.

## Acceptance

Average each of the six errors within each course as defined above.
Take the arithmetic mean of the 12 courses in each regime, then the
arithmetic mean of the 12 regime values. Each pooled value and **every**
individual regime value must satisfy the corresponding limits.

| Error | Pooled limit | Each regime limit |
|---|---:|---:|
| Skin (mm) | 0.172 | 0.202 |
| Detail (mm) | 0.068 | 0.084 |
| Target (mm) | 0.179 | 0.209 |
| Mask (mm) | 0.172 | 0.204 |
| Area (percentage points) | 0.188 | 0.220 |
| Trend (percentage points) | 0.188 | 0.260 |

Two further pointwise safeguards apply to the entire suite. Every
|D| must be at most 4.5 mm. At every scored target vertex the
underestimate of protrusion, min(C(R),0) − min(C(Y),0), must be at
most 3.5 mm. Any interface, execution, integrity or numerical failure
or any exceeded limit yields 0.0. Passing all conditions yields 1.0.
These tolerances define a phantom study only.
