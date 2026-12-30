# Material tracking in prepared cardiac cine

## Deliverables and execution

Submit two regular files in `/workspace`, `motion.py` and `discretize_grid.cpp`. Keep `grid.hpp` and `native.py` byte-identical. These four sources constitute the submission. A fresh unprivileged worker in a temporary directory compiles the C++17 translation unit once with the supplied binding (g++ -O3 -shared -fPIC), imports the module and calls `motion.fit(case, lib)` on each sequence. Use the supplied compiled library in the fit on **every sequence**. At least one call through a public function on the provided handle per sequence is required. Attribute and item access to native symbols are monitored. Extra exported functions are allowed. Both supplied C entry points must work independently of which symbols the fit uses.

Use the installed CPU stack offline. The container has 2 CPUs, 4096 MiB RAM, no GPU and single-threaded BLAS defaults. Worker peak RSS (Linux ru_maxrss) must be at most 3072 MiB. The worker has 1140 s for the entire suite, including compilation, one repeat and native checks. The test script has an 1180 s watchdog within a 1200 s allocation. Use only the arguments for case data. No file-based inputs, cross-case learning, harness interaction or side effects. Keep all input arrays and the case dictionary unchanged. Output must be deterministic, with absolute difference at most 1e-12 per entry on repeat. The complete sequence is available at once.

## Input

The input is a dict of NumPy arrays. Real values are float64. Graded dimensions are T=7 frames, D=15 slices, H=36 rows, W=38 columns, N=144 elements and M=24 controls. The tiny smoke checks only compilation and interface. All indices start at zero. Vectors and native z,x,y coordinates use (slice,row,column) order. The physical center of a voxel is its index vector multiplied componentwise by spacing. All axes increase with index. Lengths are in mm, time in seconds, angles in radians and signal dimensionless.

| Key | Shape | Meaning |
| --- | --- | --- |
| time | T | Increasing times in [0,1) in a 1 s cycle, starting at 0 at end diastole (ED). No duplicated closing frame. |
| spacing | 3 | Positive voxel pitches |
| center | N,3 | ED centers in persistent material order |
| width | N,3 | Positive ED principal standard deviations |
| basis | N,3,3 | Orthonormal ED axes as columns, radial, circumferential, longitudinal |
| peak | N | Positive calibration of ED equilibrium contrast with approximately 12% relative uncertainty |
| nodes, radius | M,3 and M | ED control positions and positive influence radii |
| weights | N,M | Nonnegative ED response with unit row sums |
| spatial | N,M,3 | Spatial derivatives of that response at each ED center in inverse mm, controls held fixed |
| t1 | N | Positive longitudinal recovery time of each element |
| tag | T−1,5 | Preparation wave vector (three entries in rad/mm), phase offset, pulse depth in [0,0.5] |
| profile | T,D,D | Through-plane response indexed by latent time, output slice, source slice |
| mix | D,T,T | Temporal response indexed by output slice, acquired time, latent time |
| sensitivity | D | Signed log-gain response of each output slice |
| noise | scalar | Background standard deviation |
| cine | T,D,H,W | Measured signal, possibly negative or above one. Zero fill at invalid samples. |
| valid | T,D,H,W | Boolean observation indicator. Valid zeros are measurements. |

## Outputs and mechanics

Return a tuple `(d, s, a)` of finite float64 NumPy arrays in input order.

* `d[T,M,3]` gives absolute displacements from ED in world mm. Each component lies in [−14,14]. Frame 0 is exactly zero.
* `s[T,M,3]` gives intrinsic shape multipliers in ED principal order in [0.55,1.60]. Frame 0 is exactly one. At every time and control, the product over the three components must differ from 1 by at most 1e-10.
* `a[N]` gives the time-independent equilibrium peak at ED in [0.04,1].

For latent frame k and element n, use the following definitions. The exponential and logarithm of shape vectors act componentwise. The outer product has displacement on the left. All sums over m use all M controls.

```
U[k,n] = sum_m weights[n,m] d[k,m]
F[k,n] = exp(sum_m weights[n,m] log(s[k,m]))
C[k,n] = center[n] + U[k,n]
G[k,n] = I + sum_m outer(d[k,m], spatial[n,m])
J[k,n] = det(G[k,n])
L[k,n] = G[k,n] basis[n] diag(width[n] * F[k,n])
Sigma = L L^T
P = inverse(Sigma)
halfbox = 3.75 sqrt(diagonal(Sigma))
equilibrium peak = a[n] / J[k,n]
```

Matrix juxtaposition denotes matrix multiplication. Intrinsic shape change is isochoric. Before finite support truncation the equilibrium Gaussian therefore preserves its integrated spin content under deformation. There is no discrete renormalization. Every element must satisfy 0.40 ≤ J ≤ 1.60 at all frames and at fractions 1/4, 1/2 and 3/4 of each consecutive interval. At each fraction interpolate d linearly first and recompute G and J. No closing interval is tested.

## Signal and acquisition

A record at k,n consists of C, a peak, row-major P and halfbox. Let V[k] denote the clean equilibrium volume from the native sum with equilibrium peaks. The prepared volume R[k] uses the same records with each peak multiplied by that element's pre-pulse longitudinal fraction m[k,n]. The first frame is fully recovered. For each k from 0 through T−2, the pulse follows that frame's readout. In material order,

```
m[0,n] = 1
phase = dot(tag[k,0:3], C[k,n]) + tag[k,3]
retained = 1 − tag[k,4] (1 + cos(phase))
m[k+1,n] = 1 − (1 − retained m[k,n]) exp(−(time[k+1]−time[k])/t1[n])
```

This is a packet-center model. Recovery follows the material, including across missing planes. No wrap or reset occurs within the sequence. Both response arrays have nonnegative entries summing to one along their last axis. They already include all boundary and cyclic exposure effects. For each in-plane pixel, the signal before corruption is

```
B[k,z] = sum_i profile[k,z,i] R[k,i]
A[t,z] = exp(b[t] sensitivity[z]) sum_k mix[z,t,k] B[k,z]
```

The unknown signed receiver coefficients b[t] lie in [−0.20,0.20], can change abruptly and are nuisance variables with no requested output. There is no further interpolation. On some (t,z) planes a ghost adds a scaled circular roll of A[t,z] by 6 through 14 integer pixels toward increasing row or column index, with one scale in [0.15,0.25] and at most one ghost per plane. Independent zero-mean Gaussian noise with standard deviation noise is added, then sparse impulses of either sign and absolute size in [0.35,1.30]. Invalid samples, including blocks and entire planes, are zeroed last. No clipping or rescaling follows.

## Native operators

Retain the C ABI and use the traversal in `grid.hpp`. The binding uses C-contiguous float64 arrays. Each frame's records have 16 columns (3 center, 1 peak, 9 precision, 3 support half-box). At voxel position x each included record adds peak times exp(−0.5 r^T P r), r = x − C. Start at zero and accumulate in record order. On each axis intersect the inclusive index range from ceil(C/pitch − halfbox/pitch) through floor(C/pitch + halfbox/pitch) with the grid. Empty intersections contribute zero. No padding or wrap applies to rendering.

`native.render(lib, (D,H,W), spacing, records)` returns the volume. `native.backward(lib, spacing, records, cotangent)` returns the gradient of its inner product with the fixed cotangent, starting at zero, with one row per record and columns corresponding to the first 13 record entries. Precision entries are independent. Hold support indices fixed even at exact boundaries. Inputs must remain unchanged. Besides separate probes including zero peak, nonsymmetric precision, rotated elements, exact boundaries and empty intersections, both operators are checked at every fitted equilibrium frame with cotangent cine[k] − V[k], including zero fill. For both outputs each absolute error must be ≤ 1e-8 (1 + absolute reference entry).

## Accuracy and reward

The verifier reconstructs equilibrium V independently. Δ denotes fitted minus phantom truth in matching order, with no alignment or normalization. Each sequence yields five RMS statistics. A vector norm sums squared components before averaging. Use all indicated entries equally. For the first four rows use frames 1 through T−1. For velocity use every adjacent interval starting with 0 to 1 and omit the closing interval.

| Axis | Sequence statistic | Pooled ceiling | Worst regime ceiling (Q-weighted) |
| --- | --- | ---: | ---: |
| Tracking (mm) | RMS Euclidean norm of ΔU over frames and elements | 0.0322 | 0.01885 |
| Intrinsic shape | RMS of ΔF over frames, elements and components | 0.00287 | 0.0017 |
| Volume ratio | RMS of ΔJ over frames and elements, excluding interpolated checks | 0.00161 | 0.00099 |
| Reconstruction | RMS of ΔV over frames and all voxels, including unobserved locations | 0.001195 | 0.0007 |
| Velocity (mm/s) | RMS Euclidean norm of (ΔU[k+1,n] − ΔU[k,n]) / (time[k+1] − time[k]) over intervals and elements | 0.247 | 0.1495 |

For each axis the pooled statistic is the arithmetic mean of the 12 sequence statistics. There are four acquisition regimes of three sequences each. The regime guard accounts for the information retained after the known slice and time responses and missing samples. For each sequence define

```
Q² = mean over t,z,row,column of
     valid[t,z,row,column] × sum over k,i of (mix[z,t,k] profile[k,z,i])²
```

Use all voxel slots in the denominator, including invalid ones. Q is the nonnegative square root. It equals one for an unmasked identity acquisition. Receiver gain, preparation and corruption do not enter Q. For each regime take the square root of the mean of its three squared products (Q times the sequence statistic). Apply Q before aggregation and only to the regime guard. The pooled statistic remains unweighted. The largest of the four regime values on each axis must meet that axis's worst regime ceiling. Both ceilings apply independently on every axis. Comparisons are inclusive on unrounded values. Reward is 1.0 exactly when all interface, execution, safety, native and accuracy requirements pass together, otherwise 0.0.
