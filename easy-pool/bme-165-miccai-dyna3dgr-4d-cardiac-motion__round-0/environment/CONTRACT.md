# Myocardial cine tracking

## Delivery and execution

Submit the implementations in `discretize_grid.cpp` and `motion.py`, regular files in `/workspace`. Only these two files and the unchanged `grid.hpp` and `native.py` are copied into a temporary working directory. The binding compiles the C++17 unit there with g++ -O3 -shared -fPIC and loads it once. Python imports your module and calls `motion.fit(case, lib)` once per sequence with this library handle. Use the installed CPU stack. Execution is offline with two CPUs, a 3 GiB working budget, single-threaded BLAS defaults and a 580 s total test script watchdog inside the 600 s verifier allocation. The numerical worker runs without privileges. Use only the arguments as data, with no external files, cross-case adaptation, verifier interaction or side effects on the harness. Make results deterministic. The full sequence is available at once.

## Data and clocks

The input is a dict of NumPy arrays. All real values are float64. The graded series have T=7 times, D=15, H=36, W=38, N=144 material elements and M=24 controls. The single build smoke uses smaller sizes. Indices start at zero. Spatial vectors have order (slice, row, column), including components of displacements. All three physical axes increase with their corresponding array index. The names z,x,y in the native source mean slice,row,column respectively. Distances are millimetres, times seconds and contrast dimensionless.

| Key | Shape | Meaning |
| --- | --- | --- |
| time | T | Strictly increasing times in one 1 s cycle. Frame 0 at 0 s is end diastole (ED). There is no duplicate closing frame. |
| spacing | 3 | Positive voxel pitches. Index (0,0,0) has physical center (0,0,0). Multiply indices by pitches, with no half-voxel shift. |
| cine | T,D,H,W | Acquired myocardial contrast with zero fill at invalid samples. Values may be negative or exceed one. |
| valid | T,D,H,W | Boolean. False means missing, including whole planes. True zeros are measurements. |
| mix | D,T,T | Nonnegative exposure fractions. For slice z and acquired frame t, row mix[z,t,:] sums to one and acts on ideal intensities in increasing frame order. This includes all wraparound and timing effects. |
| noise | scalar | Background noise standard deviation before gross corruption. |
| center | N,3 | Canonical ED centers. Row identities persist through the series. |
| width | N,3 | Positive ED principal standard deviations. |
| basis | N,3,3 | Orthonormal principal axes as columns in world coordinates, in radial, circumferential, longitudinal order. Fixed over time. |
| peak | N | Calibrated ED peak estimates, positive with roughly 12% relative uncertainty. |
| nodes, radius | M,3 and M | Canonical control positions and positive influence radii. |
| weights | N,M | Calibrated control response at each ED center. Rows are nonnegative and sum to one. |
| spatial | N,M,3 | Spatial derivatives of those response coefficients at ED in inverse mm, with the control positions held fixed. |

Each sequence depicts a short-axis myocardial wall with spatially varying texture. Motion can include longitudinal shortening, wall thickening, torsion, respiratory translation and regional delays or attenuation. Local size and center motion need not be isotropic or synchronous. The clean signal is the supplied renderer's output for the unknown parameters below. The acquisition is a slice-wise weighted sum of those clean frames, with no spatial interpolation. It includes additive Gaussian noise, sparse impulsive contamination and occasional ghost replicas within individual planes. A ghost adds a weaker copy shifted by an integer along one in-plane axis, circularly within that plane. Missing values are zeroed last. No normalization, background subtraction or clipping is applied to the delivered array. No masks or truth parameters are provided beyond the stated inputs.

## Output and physical meaning

Return three finite float64 NumPy arrays `(d, s, a)` in input order.

* `d[T,M,3]` is absolute displacement from ED in world millimetres. Every component lies in [-14,14]. Frame zero must be exactly zero.
* `s[T,M,3]` is a dimensionless width multiplier in principal axis order, in [0.55,1.60]. Frame zero must be exactly one.
* `a[N]` is the estimated time-independent central contrast of each element in [0.04,1]. There is no determinant-dependent peak normalization.

At time t the material displacements U and width factors F are the response matrix `weights` applied to `d[t]` and `s[t]` respectively. Apply U additively to center and F multiplicatively to width component by component. Each element's physical covariance has the supplied eigenvectors and the squared resulting widths as eigenvalues. Its precision is the inverse covariance. Its support half-box along each world axis is 3.75 times the square root of the corresponding covariance diagonal entry.

The local volume ratio J at each material center is the determinant of the 3 by 3 matrix whose entry (i,j) is the identity entry plus the dot product of `d[t,:,i]` with `spatial[n,:,j]`. Every J at every frame must lie in [0.40,1.60]. This is a sampled orientation and volume guard for this phantom, with the local image widths scored separately.

## Native interface

Retain the given C ABI. Extend the supplied traversal in `discretize_grid.cpp`. The binding uses C-contiguous float64 arrays. A record is a row of 16 doubles containing the displaced center (3), fitted peak (1), row-major precision (9), then support half-box (3). A call covers one frame. `native.render(lib, (D,H,W), spacing, records)` returns the clean volume. The header defines the response, with all overlapping contributions added in record order, zero background and no padding or wrap at the FOV boundary. The lower inclusive index on each axis is ceil(center/pitch − halfbox/pitch), the upper inclusive index is floor(center/pitch + halfbox/pitch), intersected with the grid. Empty intersections contribute zero.

`native.backward(lib, spacing, records, cotangent)` must return the derivative of the sum over voxels of rendered intensity times the supplied fixed cotangent. The output is N by 13 in the same order as the first 13 record columns. Treat all nine precision entries as independent variables. Hold the support index sets fixed, including at exact boundaries. Gradients start at zero. Do not modify inputs. The forward and backward tests use every frame of your returned fit. The cotangent is the stored cine plane stack at that frame (including zero fill) minus the rendered frame, without exposure mixing. For both outputs the independent reference requires absolute error at most 1e-8 times (1 + absolute reference entry) per entry.

## Accuracy and reward

For each sequence let errors be predicted minus phantom truth at matching indices. The reference reconstructs your clean volumes from the returned arrays independently. The following are five separate RMS errors. The mean inside each square root uses equal weights over all indicated entries. Vector norms sum squared components. For the first four rows use frames 1 through T−1, with no ED contribution. For velocity use every adjacent pair, including 0 to 1 and excluding last to first. No registration, scale fitting or temporal realignment is performed before scoring.

| Axis | Per-sequence statistic | Mean ceiling | Individual ceiling |
| --- | --- | ---: | ---: |
| Material tracking (mm) | Square root of mean squared Euclidean U error over times and centers | 0.1065 | 0.140 |
| Width | Square root of mean squared F error over times, centers and components | 0.00745 | 0.0091 |
| Volume ratio | Square root of mean squared J error over times and centers | 0.00690 | 0.00955 |
| Reconstruction | Square root of mean squared clean intensity error over times and **all** voxels, before mixing, noise and dropout | 0.00183 | 0.00225 |
| Velocity (mm/s) | Square root of mean squared Euclidean velocity error over intervals and centers. Velocity is the later U minus earlier U divided by elapsed seconds | 0.640 | 0.795 |

The individual ceilings above are absolute caps. An additional limit accounts for the amount of temporal mixing and missing data in each sequence. Let Q be the square root of the mean, over **all** acquired voxel slots (t,z,row,column), of the validity indicator times the sum over k of `mix[z,t,k]` squared (square each coefficient separately). Thus a completely sampled series with identity exposure has Q=1. This quantity is positive on all cases. In the table's axis order, each sequence must also satisfy

```
Q × per-sequence statistic ≤ (0.097, 0.0064, 0.00623, 0.00155, 0.558)
```

This tightens the individual limits where the acquisition preserves more signal. The effective individual ceiling is the smaller of the absolute cap and the corresponding extra limit divided by Q. Use the original statistics for pooling.

The pooled result for each axis is the arithmetic mean of its 12 per-sequence statistics. Every mean and every individual statistic must be at or below its own ceiling. Limits are inclusive on unrounded values. Reward is 1.0 only if all numerical, native, safety and interface checks pass in one run. Otherwise it is 0.0.
