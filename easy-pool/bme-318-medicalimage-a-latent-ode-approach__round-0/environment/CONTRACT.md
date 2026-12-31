# Synchronized cine reconstruction

## Submission

Edit the section below the line `# --- posterior extension ---` in `modules.py`. Preserve that line, the preceding bytes, `graph.py` and `measures.py`. You may add top-level Python helper files. The grader copies regular non-symlink `*.py` files from the workspace into an isolated directory, reserves `_run.py` for its driver and calls `modules.PosteriorEncoder()(case)` with one argument. The instance is reused. Each answer must depend only on that case and fixed calibration. Return a Python tuple of two finite real floating NumPy arrays in the order below. Use CPU, no external files or network, and deterministic computation. The process has read-only access to its source. Leave standard output to the driver. The verification budget is 600 seconds for the full suite on two CPU cores. Keep total memory below 3 GiB.

## Anatomy and observations

The dictionary values are float64 NumPy arrays. Coordinates are Cartesian millimetres in a fixed right-handed scanner frame. Chamber index 0 is LV and 1 is RV. Both surfaces use the same local numbering. The origin is between cavity centres at mid-height, with +x toward the RV, +z from apex to base. The two closed endocardial surfaces are registered independently and have no shared vertices.

| Key | Shape | Meaning |
|---|---|---|
| ed | 2 × 74 × 3 | Exact, synchronized end-diastolic coordinates |
| fields | 74 × 3 × 8 | Calibrated vector fields shared by the two chambers |
| bank | 128 × 3 | Temporal response samples for this heart rate |
| mean | 2 × 8 × 3 | Nominal motion code in mm |
| scale | 8 × 3 | Typical deviation scales in mm, shared across chambers |
| bpm | scalar | Heart rate in beats/min |
| times | T | Strictly increasing nominal timestamps in beats |
| xyz | T × 2 × 72 × 3 | Measured coordinates in ed vertex order. All three components are NaN for a missing observation |

Index `12*s+a` denotes slice s from 0 through 5 and angular sample a from 0 through 11. The angular index increases counterclockwise viewed from +z, starting on the +x side of the cavity. Wrap angles modulo 12 within a ring. Indices 72 and 73 cap the apex and base and have no direct observations. `modules.topology()` supplies all oriented faces with local zero-based indices. There are no additional interpolation sites, boundary ghosts or cross-chamber faces.

The beat spans [0,1) with 0 at reference end diastole. One beat takes 60/bpm seconds. Cases span 45–120 bpm and T from 10 through 16. Frame j has nominal time in [j/T,(j+1)/T). No observed frame is guaranteed to be the reference. All frames are available together. There is no causal restriction or padding.

## Required estimates and acquisition model

1. Return the subject code Z of shape (2,8,3) in mm, including the mean. At synchronized time t the exact clean phantom is the output of `modules.decode(ed, fields, bank, Z, times)` evaluated at t. Equivalently, add to each ed coordinate the contraction of its eight field entries with the chamber's 8 by 3 code and the three temporal responses. Sample the bank by piecewise linear interpolation at 128 times the fractional part of t, wrapping index 128 to zero. The sample at an exact knot is its stored row. The fields in order describe radial shortening, longitudinal shortening, torsion, four angular variations and a longitudinal gradient of radial motion. Temporal columns describe a primary response, timing variation and filling variation. Scales describe typical population scatter. Systematic chamber deficits, delayed recovery and subject variation can coexist. The nominal code is not a subject measurement.
2. Return a (6,2) matrix in beats with row (d,e) per slice. The actual time of a point recorded at nominal t on that slice is `(t + d + e*sin(2*pi*t)) mod 1`. Positive offset means a later sample. The two chambers share this clock. Both columns have zero arithmetic mean over the six slices, including slices with missing data. True offsets have magnitude below 0.08 and modulation below 0.06. Clocks affect acquisition only. The target cine itself remains on the synchronized grid.

The following nuisance effects are superposed on the sampled clean positions. They are absent from the target. Magnitudes describe the acquisition family, without specifying any individual case.

* Slice pose varies between breath holds. Each slice has a common 3D translation and a small in-plane rotational displacement shared by both chambers. These vary smoothly with nominal time as a constant and a fundamental sinusoidal component of arbitrary phase. The rotation uses the first-order displacement proportional to (-ed_y, ed_x, 0) about the scanner origin. Typical coefficient sizes are 0.5–2.5 mm per axis and 0.01–0.04 radians.
* Occasional abrupt slice tracking errors add a common several-mm translation in one frame. Short arcs of an individual contour can also move together by several mm. These defects are unflagged.
* Individual contours can expand or contract along the first field with independent submillimetre offset scales. Independent point noise is approximately isotropic with standard deviation 0.4–0.7 mm per component. Noise and gross errors have unbounded tails.
* Persistent angular shadows with moving margins and intermittent loss of whole contours remove observations. Remaining vertex identities are reliable. NaNs are the only missing-data indicator.

## Verification

The grader decodes Z in float64 on the 32 phases j/32, j=0 through 31. All comparisons use the corresponding clean subject cine and true clocks. No rigid alignment, phase search, fitting to submitted points, or rounding precedes scoring. The following lower-is-better errors are computed separately for each subject. All means are unweighted over the listed indices, including unseen locations. Both chambers count equally.

* **Position** is mean Euclidean distance in mm over phases, chambers and all vertices.
* **Normal** is the mean angular error in degrees over phases, chambers and faces. For each ordered triangle (i,j,k) take the cross product of j−i and k−i in coordinate space and divide by the greater of its length and 1e−8. Take arccos of the dot product between estimated and true unit normals clamped to [−1,1].
* **Acceleration** is mean Euclidean error in the second difference of coordinates, in mm per grid step squared. Use next minus twice current plus previous at centres 1 through 30 only, without wrap or time scaling. Average over centres, chambers and vertices.
* **Volume** is mean absolute volume error in mL over phases and chambers. For a cavity sum the scalar triple products of the three absolute position vectors in face order and divide by 6000. The orientation gives positive volume.
* **Strain** is mean absolute longitudinal strain error in percentage points over phases and chambers. Arc length L is the sum of segment lengths along [72,0,12,24,36,48,60,73] in that order. Use 100 times (L at phase j divided by L at phase 0 minus one) for each cine separately. As in `measures._polyline_length_bvtc`, sum in float64, cast the length to float32 and back to float64 before division.
* **Timing** is 1000 times the mean absolute difference of the unwrapped clock corrections d + e sin(2πt), evaluated at the 32 nominal grid phases on all six slices, in thousandths of a beat.

Each of 12 regimes contains 30 subjects. For every column, both the arithmetic mean of all 360 subject errors and **every** 30-subject regime mean must be at most the corresponding limits.

| Scope | Position | Normal | Acceleration | Volume | Strain | Timing |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.18 | 0.369 | 0.0258 | 0.814 | 0.214 | 9.3 |
| Each regime | 0.221 | 0.438 | 0.0313 | 0.98 | 0.268 | 12.0 |

Every case must also meet the following hard limits.

* Both estimated clock columns have absolute mean strictly below 1e−6 beats and every entry has magnitude at most 0.15 beats.
* For each chamber all grid volumes are at least 12 mL. The ejection fraction 1 − minimum grid volume / phase-zero volume lies in [0.10,0.86]. Ties use the earliest phase and only the volume value matters.
* At every phase, each unnormalized face cross product dotted with its own phase-zero cross product must strictly exceed 0.04 times the squared length of the latter.

The reward is 1.0 only if the interface, integrity, hard limits and all error limits pass. Otherwise it is 0.0. These are synthetic reconstruction quality checks with no diagnostic interpretation.
