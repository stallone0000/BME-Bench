# Arterial inflation and pulse perfusion bench

All measurements are synthetic. Each state represents steady radial flow through a saturated, axisymmetric, single-layer cylinder at unit axial stretch. The protocol couples quasi-static mechanics to an irreversible two-region binding experiment. The binding law and instrumentation are synthetic bench models without diagnostic interpretation.

## Deliverables and execution

Only two regular files are submitted, each at most 1 MiB.

* In `src/NewtonSolver/NewtonSolver.cpp`, complete the supplied `Solver` class. Its constructor signature and the declaration of `NewtonMethod` are fixed. The method receives a mutable vessel, an iteration allowance of 60, a requested tolerance of 1e-10 and unit relaxation. Return true with a converged state committed to the vessel or false on failure. The acceptance tolerances below govern certification. The first call starts at reference radii, zero displacement and zero flux. Further calls on the same vessel receive the preceding state with a new prescribed pressure. At fixed material each equilibrium is path independent. Conditioning changes the material between holds.
* In `fit.py`, implement `identify(case)`. Return a one-dimensional sequence of eleven finite real numbers for the production mesh. A mechanical-only vector of eight numbers is also valid and selects nominal binding parameters (0.012, 0.012, 1.2). The effective parameters may differ from the latent physical parameters. Only predictions are evaluated. Leave stdout to the binding in both processes. This function receives one specimen in a fresh process. The verifier invokes the compiled solver separately with the returned vector. The verifier calls no other submission entry points. You may define and call your own helpers within these files, including library symbols in the compiled solver.

The two-frame smoke case is exempt from the grading acquisition protocol and requires only finite output of the specified shape. Keep the supplied element kernels, global assembly, headers, bridge and Python binding unchanged. They are checked by content and rebuilt with the flags in `build.sh`. Only these sources and the two submissions enter the clean build. Use C++17, Eigen, Python 3, NumPy and SciPy as available. Code runs offline, unprivileged, with read-only sources, single-threaded numerical libraries and a 2600 MiB per-process address-space limit. The clean build and submissions run with a 64 MiB file-size limit and core dumps disabled. Sampled aggregate resident memory of unprivileged processes must stay strictly below 3 GiB. Samples are taken while monitoring the child, roughly every 25 ms or on output. A bridge response is limited to 100000 bytes. The container has two CPU cores and 4096 MiB memory. The full verification allowance is 565 seconds including the clean build and scoring against precomputed references, within a 600 second harness. Use deterministic computation. Do not access verifier files, other processes, or external data.

`wall.sweep(case, material, pressure)` accepts the eight instantaneous mechanical parameters and a positive pressure sequence in kPa. It returns a float64 matrix with one row per requested load, in order. Failure of any step raises ArithmeticError. Column layout for n elements is

| Indices in Python | Meaning |
|---|---|
| 0 through n | nodal radial displacement u, mm |
| n+1 | signed internal q, mm²/s |
| n+2, n+3 | current inner radius a and outer radius b, mm |
| n+4 | mid-wall pore pressure divided by imposed pressure |

The first n+4 entries follow `DofLayout`. The extra measurement is produced by the bridge. Sweep needs only the geometry keys of the case. A smoke run checks shapes and can report an unconverged starter.

## Material and physical conventions

The eleven initial parameters, in order, have these closed domains.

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
| kI | 0.003–0.028 | inner binding rate per second per unit concentration |
| kO | 0.003–0.028 | outer binding rate in the same units |
| chi | 0.65–1.7 | log permeability sensitivity to occupancy |

The same parameter domains apply to the latent and production vessels. The discrete response defined by the supplied C++ kernels is authoritative. The current interval [a,b] has n equal two-node elements. Node i lies at fractional distance i/n from the inner boundary. Its reference position is current radius minus u[i]. The endpoint reference positions are a0 and b0. The nodal circumferential pre-stretch is one at mid-wall and varies linearly with fractional distance, increasing by s across the wall. Mode 0 uses unit radial pre-stretch. Mode 1 uses the nodal reciprocal. The cached two-point profiles and their interpolation inside the kernels are part of this discrete definition. Skeleton stresses use total stretches. Fluid fraction uses the elastic volume change alone.

All stresses and pressures are in kPa. The bridge converts k0 by 0.001 to match these units. Positive imposed pressure P is lumen minus bath, with zero bath gauge pressure. Both faces are free of effective traction. Radially outward flow per unit axial length Q is positive and equals −2πq. For a pressure profile, the drop across an element is −q times that element's `inverse_kr`. Pore pressure at a node is the summed drop from there to the outer face. Stress means effective skeleton Cauchy stress, tensile positive. The two integration points per element have equal weight. Use the same stress evaluation as in the element residual, including the through-thickness pre-stretch profile.

### Discrete equilibrium

On an element of current width h use local fractions t = (1 ± 1/√3)/2, shape functions N = (1−t,t), derivatives N′ = (−1,1)/h and quadrature weights h/2. Radius r and displacement u are linearly interpolated, with u′ = (u_right−u_left)/h. Each nodal pre-stretch profile is interpolated at both fractions to give the two cached values. The mechanical kernel interpolates that cached pair again with N to give pr and pt. The original nodal hoop profile at node i is 1 + s(i/n − 1/2).

In radial, circumferential and axial order, the point quantities are

```text
lr = 1/(1−u′)                     lt = 1/(1−u/r)
phi = 1 − (1−phi0)/(lr lt)
k = 0.001 k0 ((1−phi0)/(1−phi))² (phi/phi0)³
lambda = (pr lr, pt lt, 1)         J = product(lambda)
S = (lambda J^(−1/3))²             E = (S−1)/2
G = [[0.0089, 0.0193, 0.0295],
     [0.0193, 0.9925, 0.0749],
     [0.0295, 0.0749, 0.4180]]
v_i = S_i (G E)_i
stress_i = (C/J) exp(Eᵀ G E) (v_i − mean(v)) + K W
```

Squares of vectors are componentwise. For J ≤ 1, W = (J − 1/J)/2. Otherwise with d = J−1 and l = d+1e−12, W = (beta gamma l^(gamma−1) + d) exp(beta l^gamma + d²/2).

The elemental `inverse_kr` is the quadrature integral of 1/(k r). The assembled residual at each displacement node is the negative sum of adjacent element integrals of `stress_r r N′ + stress_theta N + (q/k) N` for that node. The other three residuals in order are −(P + q Σ inverse_kr), a−a0−u[0] and b−b0−u[n]. Equilibrium requires all residuals to vanish within the stated tolerances.

## Specimen dictionary

Each case is a dictionary of numeric scalars, strings and nested lists with None for missing entries. Three matched runs start from the same untreated parameters and reference geometry. Each run starts with zero tracer. Both calibration records and the exact validation commands are available together. All indices are zero based. Pressure and sensor rows are paired by index. Preserve acquisition order for repeated values. All command rows are used exactly once in order, with no extrapolation or padding beyond the specified zero initial conditions.

### Untreated calibration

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

Four rows additionally have coherent registration disturbances in all five measurement channels. Each disturbance component has magnitude between 10 and 19 corresponding scales, with consistent sign within each channel across these rows. Disturbances can cluster in different load bands. The affected rows and offsets are unknown. The gauge is unaffected by those disturbances. Values in missing cells carry no information. No tracer enters the untreated calibration. The same initial vector governs both the conditioning assay and the validation protocol.

### Conditioning assay and validation commands

The two additional command arrays are `pulses` (14 assay holds) and `protocol` (16 validation holds). Each row is [P in kPa, duration in seconds, inlet concentration command]. The pressure is exact and lies in [1.5,22], the duration in [18,60] and the dimensionless command in [0,1]. A hold is a new steady mechanical equilibrium followed by one tracer update. Repeated pressures, zero commands, reversals and unobserved holds all advance the state. Carrier fluid may exchange during mechanical equilibration. All tracer stays in its material region until the tracer update.

* In the assay only, inlet concentration at hold j equals the command at j−L, zero for a negative index. L is an unknown fixed 0 or 1. Pressure and duration always use row j. There is no extra hold to deliver a queued command.
* The assay uses the latent vector and n elements. The raw detector pair for each hold is [log(Q in mm²/s), outer outlet concentration at the end of the update]. At every hold the filter state becomes `alpha * previous + (1−alpha) * raw` starting from [0,0]. The unknown common alpha lies in [0.14,0.47].
* `detector` contains eight rows of the filtered pairs, in order from holds 0, 2, 4, 5, 7, 9, 11 and 13. Each channel has its own constant additive offset in [−0.006,0.006] and independent additive zero-mean Gaussian jitter of standard deviation 2e−9 in recorded coordinates. Exactly two recorded pairs have an additional additive error in both entries, each with magnitude in [0.014,0.035] and either sign. These effects are applied after filtering and never enter subsequent filter states. No other sensor errors from the untreated calibration apply.
* Validation uses the commanded concentrations directly, with no detector or measurement effects. Its first pressure is 2 kPa. The assay and validation start separately. State is never copied between runs or meshes.
* `regime` describes the latent rates only. Call a rate fast at or above 0.013. The strings `luminal_capture`, `outer_capture`, `rapid_fixation` and `slow_washout` mean respectively only kI fast, only kO fast, both fast and neither fast. This label selects the grading limits. It imposes no additional restriction on the effective vector.

## Coupled state of a hold

Areas and amounts are per unit axial length. Concentration is measured relative to a fixed inlet standard, so mobile and bound amounts have units of mm² times that standard. Let A = π(b0²−a0²). Each of the two material regions has binding capacity H = 0.12 A. Write M and B for the two mobile and two bound amounts. Use the pre-hold occupancies fI = BI/H and fO = BO/H and their mean z = (fI+fO)/2.

The instantaneous eight-parameter wall law is the initial mechanical vector with the following replacements. They always refer to the initial values and have no clipping, even when they leave the initial domains.

| Parameter | Instantaneous value |
|---|---|
| C | C (1 + 0.55 z) |
| K | K (1 + 0.90 z) |
| s | s + 0.06 (fI − fO) |
| k0 | k0 exp(−chi z) |

At pressure P let r[i] be the current radii and R[i] = r[i]−u[i]. The material interface has fixed reference radius sqrt((a0²+b0²)/2). Its current position w is defined by piecewise linear interpolation of r against R at that reference radius. The inner and outer pore areas V are π(w²−a²) and π(b²−w²), respectively, each less (1−phi0) A/2. The same solid amount is conserved in each region. Pore volumes change with the new deformation. The pre-hold mobile **amounts** stay unchanged by this change in volume.

For duration D let F = Q D be the volume transported per unit length. Each region is well mixed with one end-of-hold concentration c, the nonnegative solution of the following simultaneous balances. The inner region receives the actual inlet concentration g. The outer region receives the new inner c as g in the same hold. Use kI or kO for k according to region.

```text
ΔB = (H − B) k D c / (1 + k D c)
M + F g = (V + F) c + ΔB
M_new = V c
B_new = B + ΔB
```

The collected amount for this hold is F times the new outer c. Use the new B and M at the next hold. There is no desorption, subdivision in time or other evolution. Tracer does not displace the solid.

## Certification

Sixteen hidden specimens are scored, four per kinetic regime. Matched walls may recur under different schedules. Each specimen defines a distinct combination of wall, clock, assay and pressure history. The verifier processes up to two specimens concurrently and runs identification once per specimen. Each process must keep its own working data independent. It then calls the submitted solver in a separate process. For each validation hold it creates a fresh vessel with the instantaneous eight parameters and calls the bridge with [P/3, 2P/3, P]. All three solves must succeed with finite assembled residual of maximum absolute value ≤ 1e−7. The first two are numerical loads of zero duration. Only the last state is independently audited, measured and used to advance the verifier's tracer state. The verifier derives each subsequent material from the actual returned states. Checks below apply to each physical hold on each validation mesh. All values must be finite.

* 0 < a < b, q < 0, strictly increasing R, positive total volume ratio and 0 < fluid fraction < 1 at both integration points. Each elemental pressure drop must be positive.
* Maximum absolute assembled residual ≤ 1e−7 in native units (kPa mm for nodal forces, kPa for pressure closure, mm for endpoint equations). Both endpoint errors must be ≤ 1e−8 mm. The returned mid-wall pressure fraction must agree with the integrated fraction within 1e−7.
* Relative error in solid cross-sectional area ≤ 1e−6. Current solid area is the two-point quadrature of 2πr times the solid fraction through the wall. Reference solid area is A(1−phi0).
* Both V strictly positive, mobile amounts nonnegative, and each bound amount nondecreasing and ≤ H. At every prefix, cumulative inlet amount (sum of F times actual inlet concentration) minus cumulative collected amount minus all four stored amounts must have absolute value ≤ 1e−10 in the stated amount units.

### Mesh transfer and errors

All three validation histories use the same commands and initial geometry. The target uses the latent parameters on 2n elements. The uncorrected response uses the latent parameters on n elements. Production uses the submitted vector on n elements. Each mesh regenerates pre-stretch at its own nodes and evolves its own history.

For each axis D(X) is the arithmetic mean of all listed entry errors between response X and the target. Relative means |X/target − 1| and absolute means |X − target|. All entries within an axis have equal weight. Except where specified, include every hold.

| Axis | Entries and errors |
|---|---|
| Geometry | Relative, holds 1 through 15. Use b−a, b+a and b²−a² each divided by its own value at hold 0, separately in each history. |
| Flux | Relative Q. |
| Uptake | Absolute, the three end-of-hold values BI_new/H, BO_new/H and outer c. |
| Pressure | Absolute pore pressure in kPa, interior nodes i = 1,…,n−1 compared to target node 2i. |
| Radial | Absolute radial effective stress in kPa at every cell. |
| Hoop | Absolute circumferential effective stress in kPa at every cell. |

For the stress axes use fractional current wall depth. Compare the mean of both Gauss points in cell i to the mean of all four points in target cells 2i and 2i+1, for i = 0,…,n−1. Average before differencing. Pressure and stress refer to the equilibrium preceding the hold's tracer update.

### Normalization and acceptance

First form a dimensionless raw score on each axis as D(production) / max(D(uncorrected), 1e−12), with the floor in the units of D. Radial stress uses this score directly. For the other five axes divide the raw score by the same positive specimen constant ρ. This accounts for differences in how well one material vector can simultaneously correct the five fields on a given wall and schedule. The radial stress error is dominated by spatial resolution and is assessed independently.

The following defines ρ for grading. It depends only on the latent specimen and validation protocol. In geometry, flux, uptake, pressure and hoop order use weights w = (0.66, 0.54, 0.62, 1.04, 0.93). For each such axis i let r_i(m) be the vector of **signed** entry discrepancies on the n mesh with initial vector m against the fixed target, using X/target − 1 or X − target as applicable. Divide each entry by w_i times max(D_i(uncorrected), 1e−12). Both denominator and target stay fixed. Each evaluation starts a full new history, including its own geometry normalization.

At the latent initial vector m₀ define J_i with one column for each of the ten continuous coordinates in parameter order. Column k is (r_i(m₀ with coordinate k multiplied by 1.00001) − r_i(m₀)) / 0.00001. Mode stays fixed. These reference perturbations have no clipping. Then

`ρ = min over v in R¹⁰ of max over i of mean(abs(r_i(m₀) + J_i v))`.

Only the minimum value matters, including in a tie. This scale is precomputed independently. All submitted scores use the full nonlinear response and the stated parameter bounds.

The pooled statistic is the arithmetic mean of the sixteen final specimen scores. For each of the four kinetic regimes separately, the regime statistic is the maximum of its four specimen scores on that axis. All thirty upper bounds are inclusive. No rounding precedes comparison.

| Statistic | Geometry | Flux | Uptake | Pressure | Radial | Hoop |
|---|---:|---:|---:|---:|---:|---:|
| Pooled mean | 0.810 | 0.670 | 0.775 | 1.285 | 1.220 | 1.140 |
| Maximum within each regime | 0.835 | 0.685 | 0.795 | 1.320 | 1.255 | 1.175 |

Reward is 1.0 exactly when all checks and limits pass. Any failure, timeout or missing result gives 0.0. There is no ranking or tie-break.
