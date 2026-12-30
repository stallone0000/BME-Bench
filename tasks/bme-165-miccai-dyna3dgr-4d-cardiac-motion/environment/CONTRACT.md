# Material tracking in interleaved cardiac cine

## Deliverables and execution

Submit two regular files in `/workspace`, `motion.py` and `discretize_grid.cpp`. Keep `grid.hpp` and `native.py` byte-identical. These four sources constitute the submission. A fresh unprivileged worker in a temporary directory compiles the C++17 translation unit once with the supplied binding (g++ -O3 -shared -fPIC), imports the module and calls `motion.fit(case, lib)` on each sequence. Use the supplied compiled library in the fit on **every sequence**. At least one call through a public function on the provided handle per sequence is required. Attribute and item access to native symbols are monitored. Extra exported functions are allowed. Both supplied C entry points must work independently of which symbols the fit uses.

Use the installed CPU stack offline. The container has 2 CPUs, 4096 MiB RAM, no GPU and single-threaded BLAS defaults. Worker peak RSS (Linux ru_maxrss) must be at most 3072 MiB. The worker has 1140 s for the entire suite, including compilation, one repeat and native checks. The test script has an 1180 s watchdog within a 1200 s allocation. Use only the arguments for case data. No file-based inputs, cross-case learning, harness interaction or side effects. Keep all input arrays and the case dictionary unchanged. Output must be deterministic, with absolute difference at most 1e-12 per entry on repeat. The complete sequence is available at once.

## Input

The input is a dict of NumPy arrays. Real values are float64. Graded dimensions are T=7 frames, D=12 slices, H=32 rows, W=32 columns, N=120 elements and M=18 controls. The tiny smoke checks only compilation and interface. All indices start at zero. Vectors and native z,x,y coordinates use (slice,row,column) order. The physical center of a voxel is its index vector multiplied componentwise by spacing. All axes increase with index. Lengths are in mm, time in seconds, angles in radians and signal dimensionless.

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
| power | scalar | Dimensionless systolic timing exponent in [0.65,0.80] |
| relax | M | Positive local shape relaxation times |
| t1 | N | Uncoupled free-pool longitudinal relaxation times, already accounted for in recovery |
| recovery | T−1,N,2,2 | Propagator of deviations from equilibrium over each interval, output pool first |
| bound | N | Bound-pool saturation coefficient in [1,2] |
| tag | T−1,5 | Preparation wave vector (three entries in rad/mm), phase offset, nominal pulse depth in [0,0.42] |
| profile | T,D,D | Through-plane response indexed by latent time, output slice, source slice |
| mix, alternate | each D,T,T | Even and odd row-frequency temporal responses indexed by output slice, acquired time, latent time |
| folding | D | Signed leakage response of each receiving slice, absolute value at most 1 |
| sensitivity | D | Signed log-gain response of each output slice |
| noise | scalar | Background standard deviation |
| cine | T,D,H,W | Measured signal, possibly negative or above one. Zero fill at invalid samples. |
| valid | T,D,H,W | Boolean observation indicator. Valid zeros are measurements. |

## Mechanical model of the phantom

An unknown activation delay δ[m] in [0,0.14] s varies across the wall. The sampled activation and delayed intrinsic response are

```
u[k,m] = max(0, (time[k] − δ[m]) / (1 second))
A[k,m] = sin(π u[k,m]^power)^2
S[0,m] = 0
S[k,m] = A[k,m] + (S[k−1,m] − A[k,m]) exp(−(time[k]−time[k−1])/relax[m])   for k>0
```

Phantom displacements are A[k,m] times a fixed unknown vector per control plus an unknown translation per frame shared by all controls (zero at ED). Phantom log shape multipliers are S[k,m] times a fixed unknown zero-sum three-vector per control. The motion includes regional weak contraction, torsion and long-axis motion. These equations describe the phantom. Only the returned arrays, their safety and their accuracy are graded. No activation, translation or receiver parameters are requested.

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

Matrix juxtaposition denotes matrix multiplication. Intrinsic shape change is isochoric. Before finite support truncation the equilibrium Gaussian therefore preserves its integrated spin content under deformation. There is no discrete renormalization. Every element must satisfy 0.40 ≤ J ≤ 1.60 at every frame and at every fraction x in [0,1] on each interval, including the last frame to ED. Use (1−x)d[k] + x d[(k+1) mod T] and recompute G and J. This includes all interior stationary values of the cubic determinant. Shape interpolation along a segment is linear in log space, preserving unit product. These path conventions apply only to safety.

## Signal and acquisition

A record at k,n consists of C, a peak, row-major P and halfbox. V[k] is the clean equilibrium volume from the native sum with the equilibrium peaks. R[k] is the prepared volume using the same records with peaks multiplied by the pre-pulse free longitudinal fraction m[k,n,0]. Pool order is free, bound. Both fractions are normalized to their own equilibrium. Only the free pool is visible. Every readout except the last is followed by a pulse. The pulse averages its spatial pattern over the current full Gaussian, before truncation. A shared unknown log transmit error r[k] in [−0.12,0.12] applies to both pools and can change at every pulse.

```
m[0,n] = (1,1)
q = tag[k,0:3]
phase = dot(q,C[k,n]) + tag[k,3]
visibility = exp(−0.5 q^T Sigma[k,n] q)
depth = tag[k,4] exp(r[k])
retained = (1 − depth (1 + visibility cos(phase)), 1 − depth bound[n])
m[k+1,n] = ones + recovery[k,n] (retained ⊙ m[k,n] − ones)
```

Here ones is a two-vector, ⊙ is elementwise multiplication and the last line uses a matrix-vector product. The supplied propagator incorporates longitudinal recovery and exchange. Apply it once per interval. The state follows the material through missing data and never wraps or resets.

For each in-plane pixel the slice profile and temporal exposures are

```
B[k,z] = sum_i profile[k,z,i] R[k,i]
E[t,z] = sum_k mix[z,t,k] B[k,z]
O[t,z] = sum_k alternate[z,t,k] B[k,z]
```

The three response arrays are nonnegative with unit sums on the last axis. They include any wrap of exposure across the cycle. Take the length H discrete Fourier transform of each column of E and O along the row axis, using unshifted frequency indices 0 through H−1 and the negative exponential sign. Form a spectrum from the even indices of E and the odd indices of O. Let I[t,z] be the real part of its inverse transform (inverse normalization 1/H). Apply receiver gain and residual leakage from simultaneously excited slices in that order.

```
D0[t,z] = exp(b[t] sensitivity[z]) I[t,z]
partner = (z + D/2) mod D
D1[t,z] = D0[t,z] + l[t] folding[z] roll_column(D0[t,partner], W/2)
```

The unknown frame coefficients b[t] in [−0.20,0.20] and l[t] in [−0.24,0.24] can jump and reverse sign. All rolls are circular toward increasing indices. Some (t,z) planes have one additional ghost. It adds a copy of D1[t,z] rolled by 6 through 14 integer pixels along either rows or columns and scaled by a factor in [0.15,0.25]. Independent zero-mean Gaussian noise with standard deviation noise is added, then sparse impulses of either sign and absolute size in [0.35,1.30]. Invalid samples, including blocks and entire planes, are zeroed last. No clipping or rescaling follows.

## Native operators

Retain the C ABI and use the traversal in `grid.hpp`. The binding uses C-contiguous float64 arrays. Each frame's records have 16 columns (3 center, 1 peak, 9 precision, 3 support half-box). At voxel position x each included record adds peak times exp(−0.5 r^T P r), r = x − C. Start at zero and accumulate in record order. On each axis intersect the inclusive index range from ceil(C/pitch − halfbox/pitch) through floor(C/pitch + halfbox/pitch) with the grid. Empty intersections contribute zero. No padding or wrap applies to rendering.

`native.render(lib, (D,H,W), spacing, records)` returns the volume. `native.backward(lib, spacing, records, cotangent)` returns the gradient of its inner product with the fixed cotangent, starting at zero, with one row per record and columns corresponding to the first 13 record entries. Precision entries are independent. Hold support indices fixed even at exact boundaries. Inputs must remain unchanged. Besides separate probes including zero peak, nonsymmetric precision, rotated elements, exact boundaries and empty intersections, both operators are checked at every fitted equilibrium frame with cotangent cine[k] − V[k], including zero fill. For both outputs each absolute error must be ≤ 1e-8 (1 + absolute reference entry).

## Accuracy and reward

The verifier reconstructs equilibrium V independently. Δ denotes fitted minus phantom truth in matching order, with no alignment or normalization. Each sequence yields five RMS statistics. A vector norm sums squared components before averaging. Use all indicated entries equally. For the first four rows use frames 1 through T−1. For velocity use every adjacent interval starting with 0 to 1 and omit the closing interval.

| Axis | Sequence statistic | Pooled | Exchange | Interleaving | Leakage | Dropout |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tracking (mm) | RMS Euclidean norm of ΔU over frames and elements | 0.0293 | 0.0164 | 0.0148 | 0.0171 | 0.017 |
| Intrinsic shape | RMS of ΔF over frames, elements and components | 0.00233 | 0.00127 | 0.00122 | 0.00136 | 0.00134 |
| Volume ratio | RMS of ΔJ over frames and elements, excluding interpolated checks | 0.00108 | 0.000595 | 0.00054 | 0.00064 | 0.00064 |
| Reconstruction | RMS of ΔV over frames and all voxels, including unobserved locations | 0.00118 | 0.00065 | 0.000585 | 0.00070 | 0.00068 |
| Velocity (mm/s) | RMS Euclidean norm of (ΔU[k+1,n] − ΔU[k,n]) / (time[k+1] − time[k]) over intervals and elements | 0.199 | 0.107 | 0.110 | 0.118 | 0.109 |

There are four acquisition regimes of six sequences each. Their respective stresses are strong exchange and wide slice profiles, severe line-dependent temporal mixing, large paired-slice leakage with ghosts and impulses, and missing planes with delayed regional contraction. Every regime includes the full signal model. No regime label is provided to the fit.

On each axis the pooled statistic is the unweighted arithmetic mean of the 24 sequence statistics. Each regime separately has a ceiling on the root mean square of its six Q-weighted sequence statistics. For a sequence define

```
Q² = mean over t,z,row,column of
     valid[t,z,row,column] × sum over k,i of
     0.5 (mix[z,t,k]² + alternate[z,t,k]²) profile[k,z,i]²
```

Use all slots including invalid samples in the denominator. Q is the nonnegative square root. This measures the row energy of the known masked line and slice response, excluding preparation, gain, leakage and corruption. Multiply each sequence statistic by its Q before squaring for the regime check only. The largest ratio of regime statistic to its corresponding ceiling must be at most one on each axis. The pooled statistic must also meet its ceiling on every axis. All comparisons are inclusive on unrounded values. Reward is 1.0 exactly when all execution, interface, native, safety and accuracy requirements pass together, otherwise 0.0.
