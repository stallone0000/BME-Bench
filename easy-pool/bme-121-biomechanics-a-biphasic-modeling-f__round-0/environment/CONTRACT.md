# Arterial inflation bench

All measurements are synthetic. Each state represents steady radial flow through a saturated, axisymmetric, single-layer cylinder at unit axial stretch. The experiment is a mechanics test and carries no diagnostic interpretation.

## Deliverables and execution

Only two regular files are submitted, each at most 1 MiB.

* In `src/NewtonSolver/NewtonSolver.cpp`, complete the supplied `Solver` class. Its constructor signature and the declaration of `NewtonMethod` are fixed. The method receives a mutable vessel, an iteration allowance of 60, a requested tolerance of 1e-10 and unit relaxation. Return true with a converged state committed to the vessel or false on failure. The acceptance tolerances below govern certification. The first call starts at reference radii, zero displacement and zero flux. Further calls on the same vessel receive the preceding state with a new prescribed pressure. There is no path dependence.
* In `fit.py`, implement `identify(case)`. Return a one-dimensional sequence of eight finite numbers for the production mesh. The effective parameters may differ from the latent physical parameters. Only predictions are evaluated. No console output on stdout. This function receives one specimen in a fresh process. The verifier invokes the compiled solver separately with the returned vector. The verifier calls no other submission entry points. You may define and call your own helpers within these files, including library symbols in the compiled solver.

The two-frame smoke case is exempt from the grading acquisition protocol and requires only finite output of the specified shape. Keep the supplied element kernels, global assembly, headers, bridge and Python binding unchanged. They are checked by content and rebuilt with the flags in `build.sh`. Only these sources and the two submissions enter the clean build. Use C++17, Eigen, Python 3, NumPy and SciPy as available. Code runs offline, unprivileged, with read-only sources, single-threaded numerical libraries and a 2600 MiB per-process address-space limit. Keep total use below 3 GiB. The full verification allowance is 565 seconds including build and reference generation, within a 600 second harness. Use deterministic computation. Do not access verifier files, other processes, or external data.

`wall.sweep(case, material, pressure)` accepts a positive pressure sequence in kPa and returns a float64 matrix with one row per requested load, in order. Failure of any step raises ArithmeticError. Column layout for n elements is

| Indices in Python | Meaning |
|---|---|
| 0 through n | nodal radial displacement u, mm |
| n+1 | signed internal q, mm²/s |
| n+2, n+3 | current inner radius a and outer radius b, mm |
| n+4 | mid-wall pore pressure divided by imposed pressure |

The first n+4 entries follow `DofLayout`. The extra measurement is produced by the bridge. Sweep needs only the geometry keys of the case. A smoke run checks shapes and can report an unconverged starter.

## Material and physical conventions

The eight numbers, in order, have these closed domains.

| Symbol | Domain | Meaning |
|---|---|---|
| C | 140–280 kPa | distortion energy scale |
| K | 6–22 kPa | volume energy scale |
| beta | 0.8–3 | expansion coefficient |
| gamma | 3–7.5 | expansion exponent |
| s | 0.025–0.15 | circumferential pre-stretch slope |
| phi0 | 0.30–0.52 | reference fluid fraction |
| k0 | 0.0013–0.005 mm⁴/(N s) | reference permeability |
| mode | 0 or 1 | transverse coupling |

The same parameter domains apply to the latent and production vessels. The discrete response defined by the supplied C++ kernels is authoritative. The current interval [a,b] has n equal two-node elements. Node i lies at fractional distance i/n from the inner boundary. Its reference position is current radius minus u[i]. The endpoint reference positions are a0 and b0. The nodal circumferential pre-stretch is one at mid-wall and varies linearly with fractional distance, increasing by s across the wall. Mode 0 uses unit radial pre-stretch. Mode 1 uses the nodal reciprocal. The cached two-point profiles and their interpolation inside the kernels are part of this discrete definition. Skeleton stresses use total stretches. Fluid fraction uses the elastic volume change alone.

All stresses and pressures are in kPa. The bridge converts k0 by 0.001 to match these units. Positive imposed pressure P is lumen minus bath, with zero bath gauge pressure. Both faces are free of effective traction. Radially outward flow per unit axial length Q is positive and equals −2πq. For a pressure profile, the drop across an element is −q times that element's `inverse_kr`. Pore pressure at a node is the summed drop from there to the outer face. Stress means effective skeleton Cauchy stress, tensile positive. The two integration points per element have equal weight. Use the same stress evaluation as in the element residual, including the through-thickness pre-stretch profile.

## Specimen dictionary

Calibration uses the latent material on the n-element mesh. The given a0, b0 and n also define the production mesh.

* `a0` and `b0` are exact reference radii in mm. Inner radii are 0.25–0.40, thicknesses 0.08–0.16. `n` is even, 16–24 in grading.
* `pressure` contains 15 positive gauge readings in acquisition order. Actual steady calibration loads lie between 0.8 and 19 kPa. Order can include reversals. `p_std` is the pressure noise scale in kPa, between 0.04 and 0.10. Gauge reading equals actual load plus additive error clipped at ±2.8 scales. Sort the true loads in ascending order and divide each by a single unknown factor in [0.96,1.015]. Each result lies within 0.35 kPa of the corresponding point on a 15-point linear ramp from 1.35 through 18.45 kPa inclusive. The ramp can be permuted in acquisition order.
* `readings` has one row of five simultaneous values per pressure, ordered as below. A missing value is Python None. Only channels 2–4 can be missing, at most one cell per row and at most five cells in total.
* `sigma` gives five nominal instrument error scales in recorded coordinates. Grading uses [0.00040, 0.00085, 0.005, 0.000090, 0.00043]. All logs are natural.

| Channel | Ideal reading |
|---|---|
| 0 | log(a/a0) |
| 1 | log((b−a)/(b0−a0)) |
| 2 | log(Q in mm²/s) |
| 3 | (u[n/2] − (u[0]+u[n])/2)/(b−a) |
| 4 | pore pressure at node n/2 divided by actual P |

Channels 0 and 1 share an additive log-scale error d + e t. Row j (zero based) has t = j/7 − 1. Row zero starts the acquisition clock. Reversals and missing cells never reset or advance it by extra steps. All channels use the same row’s actual load, with no lag, padding or temporal averaging. All rows are available together. Equal gauge readings represent separate frames. Unknown specimen constants satisfy |d| ≤ 0.012 and |e| ≤ 0.010.

All six instruments, including the gauge, have additive sinusoidal interference from a shared clock whose speed drifts. In units of the corresponding scale (p_std for the gauge), the interference in channel k at row j is

`A sin(phase[k] + direction × 2π j / T + B (j − 7)²)`.

Angles are radians. Unknowns shared across all channels and frames are amplitude A in [1.38,1.45], direction ±1, central period T in [5,11] frames and curvature B in [−0.025,0.025] radians per frame squared. Each phase is arbitrary and constant modulo 2π. Independent zero-mean Gaussian perturbations with standard deviation 0.00004 scales represent residual numerical readout jitter in this synthetic calibration. The coherent interference dominates. Gauge clipping applies to the sum of interference and jitter only, before adding the true pressure.

Four rows additionally have coherent registration disturbances in all five measurement channels. Each disturbance component has magnitude between 10 and 19 corresponding scales, with consistent sign within each channel across these rows. Disturbances can cluster in different load bands. The affected rows and offsets are unknown. The gauge is unaffected by those disturbances. Values in missing cells carry no information. A specimen's material and coupling are constant across all its readings and validation loads.

## Certification

Twelve hidden specimens are scored. For each, the separate validation sweep uses exact pressures [0.8, 2, 4.7, 8.1, 12.5, 16.3, 19.6, 22] kPa in that order. The second is the comparison load. The following checks apply at every validation load on each mesh. All entries must be finite.

* 0 < a < b, q < 0, strictly increasing reference positions, positive total volume ratio and strictly interior fluid fraction (0,1) at each integration point. Each elemental pressure drop is positive.
* Maximum absolute assembled residual ≤ 1e−7 in native units (kPa mm for nodal forces, kPa for pressure closure, mm for endpoint equations). Endpoint position errors must also be ≤ 1e−8 mm. The bridge mid-wall fraction must agree with the integrated pressure fraction within 1e−7.
* Relative error in solid cross-sectional area ≤ 1e−6. Current area is the two-point quadrature of 2πr times the solid fraction over the wall. Reference area is π(b0²−a0²)(1−phi0).

### Mesh transfer and errors

For the same reference radii and validation loads, the verifier computes two independent sweeps with the latent parameters. The target uses 2n elements. The uncorrected response uses n elements. Both regenerate the pre-stretch at their own nodes. Your production response uses n elements and the single returned vector. No sensor effects enter validation.

Use fractional current wall depth from 0 at the lumen to 1 at the bath on each mesh. Compare interior pressure node i on the production mesh to node 2i on the target mesh for i = 1,…,n−1. For porosity and stresses, compare cell averages. Cell i (zero based) uses the arithmetic mean over both quadrature points in element i of the n mesh and the arithmetic mean over all four points in elements 2i and 2i+1 of the 2n mesh. Average before taking absolute differences. No other interpolation or boundary samples enter these fields.

For geometry the three quantities b−a, b+a and b²−a² are each divided by their own value at 2 kPa, separately in each sweep. For each axis let D(X) be the arithmetic mean of the indicated entry errors comparing response X with the target. Relative means |X/target − 1| and absolute means |X − target|. Each listed entry has equal weight.

The dimensionless specimen score on each axis is **D(production) / max(D(uncorrected), 10⁻¹²)** with the floor in that axis’s units. Thus a score of 1 normally means the same error as using the exact latent parameters on the production mesh. Each axis has its own denominator for each specimen. No rounding precedes comparison.

| Axis | Entries and error | Mean ceiling | Individual ceiling |
|---|---|---:|---:|
| Geometry | Relative, last six loads, three apparent ratios | 0.450 | 0.627 |
| Flux | Relative Q, all loads | 0.389 | 0.592 |
| Porosity | Absolute fluid fraction, all loads and cells | 0.392 | 0.598 |
| Pressure | Absolute pore pressure in kPa, all loads and interior nodes | 1.01 | 1.24 |
| Radial | Absolute radial stress in kPa, all loads and cells | 1.26 | 1.28 |
| Hoop | Absolute circumferential stress in kPa, all loads and cells | 1.23 | 1.51 |

The mean is the unweighted arithmetic average of the twelve specimen scores, computed after normalization. Every mean and every individual ceiling is inclusive. All checks must pass for reward 1.0. A missing result or any failure gives 0.0. There is no ranking or tie-break.
