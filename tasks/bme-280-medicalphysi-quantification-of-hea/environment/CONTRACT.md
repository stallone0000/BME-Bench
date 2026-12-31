# Causal neck surface recovery

## Submission

Append code to `/workspace/helpers.py` including a definition of
`recover(case)` that supersedes the stub. Keep all existing bytes intact.
Place all submission code in that suffix. The worker imports the module
once from a clean directory containing the starter and your suffix. Only
installed Python packages are available to the extension. The worker calls
the function serially on read-only inputs. No external data, other submitted
files, subprocesses, file or network I/O, test inspection, modification of
measurement functions, or runtime patching. No mutable state between calls.
The returned radii must repeat exactly on identical input, even after
intervening courses. The verifier checks the starter bytes, the nonempty
suffix and upstream function integrity, and computes all scores separately.

Use CPU only. The container has two CPUs and 4 GiB memory. Peak worker RSS
must be at most 3072 MiB. Worker startup including imports has 30 s and each
scan response has 25 s including any first-call compilation. The suite has
1080 s including generation, transport and measurement. The outer script
watchdog is 1090 s and the verifier container timeout is 1140 s.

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

Planning at fraction 0 is exact. A course consists of the initial portion
of (1, 3, 5, 8, 10, 12, 15) through fraction 5, 10 or 15. Each call
receives exactly **one** current acquisition. The worker commits the answer
before releasing another packet. It provides only your previously committed
surfaces in `history`, oldest first. No past raw data, future observations,
endpoint announcement, imputed days, feedback or revisions. An empty history
starts a course. H is the number of earlier acquisitions, 0 through 6.
The singleton scan dimension is retained throughout the call.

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
| fx | 1 | Current fraction number |
| history | H,Z,A | Earlier returned planning radii converted to float64 |
| anchors | 24,3 | Planning xyz of bony landmarks in row correspondence with bone |
| bone | 1,24,2 | Paired bony landmark offsets, scanner minus planning xy |
| offset | 33 | −16 through +16 inclusive, step 1 |
| hu | 1,Z,A,33 | Cone-beam intensity samples in approximate Hounsfield units |
| sigma | 1 | Nominal radial Gaussian point spread standard deviation in mm |
| thickness | () | Nominal shell thickness along rays in mm |
| plastic | Z,A | Effective material contrast of the perforated shell relative to the tissue–air difference, dimensionless |

The scanner uses the same angle grid and slice planes. After anatomical
change, each planning point (x,y) on slice i moves to
`(x cos φ − y sin φ + dx, x sin φ + y cos φ + dy)`. Bending and twist are
represented by independent affine functions of axial position for dx, dy
and φ. From the slab midpoint to either end the translation can change by
up to 1.85 mm in Euclidean norm and yaw by up to 0.026 rad. At the midpoint
each translation component is within ±1.85 mm and yaw within ±0.061 rad.
There is no through-plane displacement. These parameters can change between
scans. The bony landmarks follow this setup motion alone. Their measured
xy offsets have about 0.1 mm localization noise per component and a minority
of correlated mismatches with biases of several mm. The skin polygon is
transformed as a whole within each plane, then intersected by scanner rays.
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
It yields outward where necessary to accommodate the moved skin
and can be in near contact. Its actual inner surface cannot cut through
skin. `plastic` gives the nominal increase above air in units of 1000 HU,
with local uncertainty of order 0.1 in those units. Finite resolution
mixes all interfaces. Typical blur is around one mm with small local
variation. Local gain and shading vary by several percent. Samples
also contain noise of order 100 HU, occasional localized oscillatory
streaks and concentric ring artifacts comparable to the polymer signal.
Ring phase depends on the distance of the sample xy from an
unknown reconstruction axis. Its xy center varies affinely with z, typically
one to four mm off center at mid-slab with up to 1.65 mm additional shift
toward each end. The axis can jitter or jump between scans independently
of patient pose. Several oscillations with periods around 3–12 mm and
different amplitudes superpose, with combined RMS of order 200–300 HU.
Phase is coherent around the axis with smooth axial amplitude modulation.
Spectrum, phase, blur, setup and missing field of view vary by acquisition.
These are statistical descriptions. No exact noise
realization, shell motion or deformation parameters are given.

## Return and measurements

Return one finite NumPy float32 or float64 ndarray shaped (1,Z,A).
Each entry is a **planning-frame skin radius** in [20,120] inclusive,
after removing setup displacement. Return no CT row, labels, confidence
or extra channels. All measurements use float64 and all error limits
are inclusive without rounding. The same measurement definitions apply
to the full sequences of committed radii R and latent registered radii Y.
Use t for acquisition index. For N values let Tail be the arithmetic mean
of the largest ceil(N/20) entries, counting ties with multiplicity up to
that count. Compute each Tail once across the entire course.

* All surface comparisons include missing sectors. Write D = R − Y.
  Skin error is
  (mean(|D|) + Tail(|D|))/2. Detail error is the mean of
  |D[t,i,j] − D[t,i,(j−1) mod A]|. These use all t,i,j.
* For each scan keep planes 4 through Z−5 inclusive for both target and
  skin. Score target points where |cos θ| > 0.60. Clearance C is the
  shortest 3D Euclidean distance from each such target point to any
  retained skin **vertex** of that scan, across all angles. It is negative
  if target radius exceeds skin radius on the same ray, positive inside,
  zero at contact. Equal nearest distances have identical value.
  Define missed protrusion M = max(0, min(C(R),0) − min(C(Y),0)).
  Let E = |C(R) − C(Y)|. Target error is
  0.50 mean(E) + 0.35 Tail(E) + 0.15 Tail(M) over all scans
  and scored points including zeros.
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
  planes. For every acquired endpoint F from fraction 5 onward and
  each neck plane, B is F times the unweighted least squares
  slope with intercept of P against actual fraction number, through F, including
  the planning pair (0,0). Thus B = F Σ(f−mean(f))P_f / Σ(f−mean(f))².
  Trend error is the mean of |B(R) − B(Y)| across all such endpoints and neck planes.

## Acceptance

Average each of the six errors within each course as defined above.
Each of six hidden regimes has 48 courses, sixteen at each final horizon.
Conditions include shell contact, eccentric rings, focal loss, large setup
motion, scatter and combinations. No regime label is supplied. For each
axis take the arithmetic mean of course errors in a regime and then the
arithmetic mean of the six regime values. The pooled mean and the largest
regime mean must both meet their respective limits.

| Error | Pooled limit | Each regime limit |
|---|---:|---:|
| Skin (mm) | 0.286 | 0.308 |
| Detail (mm) | 0.0498 | 0.0535 |
| Target (mm) | 0.234 | 0.258 |
| Mask (mm) | 0.150 | 0.162 |
| Area (percentage points) | 0.172 | 0.200 |
| Trend (percentage points) | 0.174 | 0.211 |

Four additional courses check the interface and finite measurements only,
including minimum and maximum grids and zero and extreme motion. The first
is repeated after the other three to check exact determinism. These courses
are excluded from the error means. There are 1465 scan calls in total.
Any exceeded limit or interface, execution, integrity or numerical failure
yields 0.0. Passing all conditions yields 1.0. These tolerances apply only
to this phantom study.
