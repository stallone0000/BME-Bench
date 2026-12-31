# RV tracking and measurement contract

## Invocation and edit boundary

The working directory is `/workspace`. GNU Octave with the statistics package and Python 3 with NumPy and SciPy are installed. For each independent cohort the runner calls `addpath core; [U,S,D] = process(path)` in Octave. The complete observation file is available before processing. There is no streaming state, future frame or cross-cohort calibration. Treat each path as opaque. Repeated calls may share a process. No network, external data, or reading the evaluator, other cases or hidden files. Do not change inputs or the runner. Computation must be deterministic.

Replace the body of `function U = recover(path)` **below** the exact line `% EDIT BELOW` in `core/jointSpace.m`. Keep that line, every byte through it and all other existing .m files unchanged. An unchanged recovery section fails even if a standalone estimator is present. You can add helpers in the working directory. For Python, `U = bridge(path);` runs `python3 -B restore.py INPUT OUTPUT`. Implement `estimate(a)` in the supplied restore.py or replace that file, keeping the MAT-file protocol. The bridge expects a real double array named U. Stay within two CPU cores and 3 GiB. The entire verifier including replay has 600 seconds.

## Data

All dimensions below are in storage order as returned by Octave load or scipy.io.loadmat without squeezing. The MAT v5 inputs use double precision for real-valued fields and one-based integer indices for connectivity and labels. K is subject count, V vertex count, F face count, B view count and L candidate site count. Hidden cohorts use K=72, V=160, F=288, B=6, L=40. The single smoke case is smaller with dummy data and checks only interface and finiteness.

| Name | Shape | Meaning |
|---|---|---|
| xyz | V × 3 | Shared registered end-diastolic vertex positions in mm |
| faces | F × 3 | Ordered vertex triples with consistent winding |
| H | F × 3 × 3 | Tangent derivatives of barycentric shape functions in inverse mm, indexed by face, local corner, direction |
| beam | B × V × 3 | Unit rays pointing from each probe towards the reference vertices |
| y | K × B × V | Measured signed beam displacements in mm. NaN denotes absent data, including complete sector losses |
| sigma | K × B × V | Positive nominal standard deviation in mm for the ordinary measurement error |
| block | B × V | Tracking sector labels local to a view, consecutive from one. Sectors have eight vertices each |
| drift | V × 4 | Calibrated patterns of signed probe drift in mm |
| meanU | V × 3 | Reference contraction in mm |
| modes | V × 3 × 12 | Population displacement variations in mm per unit coefficient |
| focal | V × 3 × L × 2 | Local displacement patterns, two components per anatomical site in mm per unit coefficient |

All Cartesian vectors use the same right-handed (x,y,z) frame with the origin at the nominal apex and +z towards the base. The indices already correspond across subjects, views and phases. ED is the reference instant. ES is a single synchronized endpoint. U is ES minus ED in mm, positive along each axis. There is no velocity conversion, rigid re-registration, scaling, time interpolation, padding or extrapolation. Only listed triangles exist. Open boundaries have no additional cells or ghost vertices.

## Acquisition

The clean displacement consists of meanU plus a linear combination of the broad modes and a small number of locally active sites from focal. Broad coefficients are centered with nominal unit standard deviation. A site may contribute either or both components with signed coefficients of order one. Sites, amplitudes and broad coefficients vary by subject. Motion is limited to physically admissible surface deformations. No coefficients, supports or clean outcomes are supplied.

Each available y measures the dot product of beam with the clean displacement at that vertex, plus a linear combination of the four drift patterns, ordinary zero-mean Gaussian error at the stated sigma, and possible tracking errors. Drift coefficients are independent across subjects and views with nominal unit standard deviation and zero mean. A tracking slip adds a common signed offset to a sector within one subject and view. Isolated gross errors may coexist with slips. The corresponding flags and error amplitudes are unknown. The same block number across views confers no shared offset. Noise, aperture, shape, dropout, drift, local recruitment and artifact burden vary across cohorts. Missing values carry no numerical measurement.

## Measurement endpoint

Return U of shape K × V × 3, real finite double. The shipped code defines the endpoint exactly. It returns S of shape K × F × 3 and D of shape K × F. These too must be finite real doubles. The evaluator recomputes both from your U in a clean process. The maximum absolute difference on each array must be at most 1e-8.

For one face, write p and x for the three ordered ED and estimated ES Cartesian positions, respectively. The area vector A(p) is (p₂−p₁) × (p₃−p₁), with the same convention at ES. Every subject and face must satisfy

    0.05 ≤ dot(A(x), A(p)) / dot(A(p), A(p)) ≤ 2.5

Every vertex displacement must have Euclidean norm at most 40 mm. No clipping by the evaluator. Direction indices are longitudinal, alternative oblique longitudinal and circumferential, in that order. H specifies the exact unit reference directions via the ED positions. S in direction j is half the squared length of the sum over corners c of H[face,c,j] times x[c], minus one half. This is dimensionless strain in fractional units. There is no radial component or inter-face averaging.

D is the local sample standard deviation in strain units of the 100 reconstructed first-view fields produced by the fixed population pipeline for each subject. The subject participates in the joint coordinates and is excluded from the reference decoder fit for its own readout. All subjects and all three views matter. The supplied core fixes descriptor order, numerical conventions, random state and eigenvector ordering. Ties use the installed Octave routines directly. No separate implementation of the readout is requested.

## Binary grading

There are 12 independent cohorts. Let T and D0 be S and D computed from true U in the same cohort. C is strain from meanU, broadcast over subjects. Set d = abs(T−C) and e = abs(S−C) elementwise. RMS means the square root of the unweighted mean of squares over all indicated entries. Each cohort contains entries in both masks. There are no rank cutoffs, tie choices or weights by area.

| Loss | Within one cohort | Pooled maximum | Any cohort maximum |
|---|---|---:|---:|
| Motion | RMS of the Euclidean displacement error over subjects and vertices, mm | 0.54 | 0.615 |
| Directional strain | RMS(T−S) over subjects, faces and directions | 0.00933 | 0.0109 |
| Lost contrast | mean of max(d−e,0) restricted to d ≥ 0.050 | 0.00446 | 0.00534 |
| Spurious contrast | mean of max(e−d,0) restricted to d ≤ 0.020 | 0.00326 | 0.00382 |
| Discrepancy | mean absolute difference between D and D0 over subjects and faces | 0.00291 | 0.00372 |

A pooled value is the arithmetic mean of that loss over cohorts, after each cohort's reduction. All comparisons use unrounded double values with inclusive limits. Reward is 1.0 exactly when every pooled limit, every cohort limit, integration check, geometric bound and output requirement passes. Otherwise it is 0.0.
