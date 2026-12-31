# Single-snapshot calibration contract

## Integration

Use Python 3 in /workspace. Edit both existing modules below their respective `    # Extension point` lines. Keep each marker and all preceding bytes intact. Keep scan.py unchanged. Additional local modules are allowed. The worker uses a fresh process with /workspace first on the import path and calls, for each subject in shuffled order,

```python
pde = glioma.PDE(d)
loss = losses.Losses(d)
theta = loss.infer(pde)
frames = pde.forecast(theta)
```

Both outputs must convert with NumPy to finite real numeric arrays of the specified shapes. The worker passes a separate float64 copy of the parameter vector to forecast. Use the existing instance methods pde.ic and pde.pde3d for the initial field and spatial dynamics, and loss.fseg1loss and loss.fseg2loss for both image terms in calibration. The worker monitors all four calls per subject across both entry points. Each method must affect the result. On an isolated interior probe the worker scales the initial field by 0.5, scales diffusion by 1.35 and proliferation by 0.75 together, or shifts one internal cutoff (lower −0.08 or upper +0.08), in separate trials. For each trial the maximum absolute change must exceed 1e−4 in theta or, for the physical methods, in theta or frames. Forecast must leave its argument unchanged and replay a changed parameter vector on the same instance (including a frame change above 1e−3 when both rates are switched on this probe). For the switched-rate trial, swap D and R if D is in [8,14] and |D−R| ≥ 0.8. Otherwise set D to 16 if its old value is below 12 and 7 otherwise, and R to 9 if its old value exceeds 11.5 and 13 otherwise. All other entries stay fixed. Additional operators and numerical backends are allowed. Do not replace those methods or use dummy calls. No command-line submission or files of predictions are read.

Treat each subject independently. Use only d and fixed code or constants. No network, GPU, additional datasets, cross-subject fitting, grader inspection or modification, process manipulation or case-specific lookups. No randomness unless locally seeded and reproducible. Repeat and reordered calls must match within 1e−8 absolute per element. Allow 590 s for the full verifier including generation, imports, probes and replay inside the 600 s outer window, with two CPU cores and at most 3 GiB total memory. Use at most two compute threads. Timing has no quality score.

## Scan object

The scored volume shape is (17,17,15) in **x,y,z** order. Indices start at zero and increase along the corresponding positive axes. For shape n the voxel center with index i is at 2.5 times (i − (n−1)/2) mm componentwise. All volumes use this lattice. There are no implicit transpositions or rescalings. All images are from normalized time 1. No additional temporal samples are available. The public smoke shape is smaller and tests interface only.

| d attribute | Shape and meaning |
|---|---|
| xyz | volume shape plus a final axis of length 3, float64 centers in mm |
| phi | float64 diffuse tissue fraction in [0.005,1] |
| P | float64 relative diffusivity in [0.1,1], including the white and grey mixture |
| flair, core | boolean lower and upper visibility masks, respectively |
| pet, valid | normalized float64 uptake in [0,1] and boolean observed flag. Missing entries store 0. A measured zero is valid |
| sigma | known isotropic instrument blur standard deviation in [0.45,1.05] voxels |

The supplied column views phi_dat, u1_dat, u2_dat, pet_dat and petseg_dat flatten phi, flair, core, pet and (valid AND pet>0) respectively in C order to (N,1). N counts all voxels. For the segmentation hooks set loss.upredxdat to a candidate visible density column and loss.param keys th1, th2 to candidate cutoffs. The supplied loss weights are available for calibration only. They do not define the grade.

The model has L=DW=RHO=1, M=1. The ic interface takes rows (time,x,y,z), using pde.ix as the physical source vector. The residual accepts arrays for the estimated field, time derivative, tissue fraction, diffusivity, coefficient gradients, first and pure second spatial derivatives in axis order. Its rD and rRHO factors scale diffusion and growth. The continuous product rule and the required conservative lattice operator differ at tissue interfaces. Face contributions can be evaluated separately, including with unit coefficients for operator assembly. No specific inverse algorithm is required.

## Physical state and outputs

Return theta with shape (7,) in this order. Bounds are inclusive and apply both to latent truth and estimates.

| Entries | Meaning | Bounds |
|---|---|---|
| 0, 1 | D in mm² per normalized time, R per normalized time | [5,19], [8,14] |
| 2 through 4 | continuous source c in mm, x then y then z | [−12,12] each |
| 5, 6 | lower and upper cutoffs | [0.2,0.5], [0.5,0.8] |

Only products of physical rates with unknown elapsed time can be identified. Do not report rates per day. The frame array has shape (3,*d.phi.shape), **raw density** u in [0,1] at times 0.8, 1.0 and 1.2 in that order, including voxels with low phi.

The following discrete balance defines physical consistency. At time zero the field is 0.1 exp(−0.1 ‖xyz−c‖²) with distances in mm. There is no mask multiplication in the initial condition. For a step of duration h=0.025, the tissue-weighted change at voxel i must satisfy

```
phi_i (u_i(new) − u_i) / h =
    D sum_j [min(phi_i,phi_j) (P_i+P_j)/2 (u_j−u_i) / 2.5²]
    + R phi_i u_i (1−u_i).
```

The sum includes only in-bounds face neighbours. All right-hand values are at the same old time. The box has zero external flux. There is no interior threshold, clipping, extrapolation, interpolation between times or resetting at imaging. Frames are steps 32, 40 and 48. The range check allows 1e−7 absolute roundoff at either endpoint. Each submitted value must be within 1e−7 absolute of float64 replay from the returned parameters. Scores use replay, eliminating differences from roundoff near contours.

## Measurement domain

The scored scans use a diffuse ellipsoidal tissue envelope with local depressions or barriers. Write T for phi ≥ 0.5. T covers 20–65% of the box. The nearest voxel to c (round half to even in index space) has phi ≥ 0.75. P is the relative mixture 0.1 + 0.9 times the white fraction. Across T its population mean is in [0.30,0.82] and population standard deviation in [0.025,0.32]. Maps include both gradual variations and abrupt interfaces. At least 75% of subjects have mean P in [0.48,0.74]. Each clean lower mask has at least 90 voxels and each clean upper mask at least 40. Peak visible density at imaging is at least 0.85. These support conditions exclude the small interface check.

The clean visible quantity is w=phi times u. Structural positives require phi ≥ 0.5 and w strictly above the corresponding subject cutoff at time 1. Observations use this same strict test on w plus additive noise inside T. For a subject scale in [0.04,0.09] density units, the shared component has standard deviation 0.58 times this scale and each independent component 0.81 times this scale. Components mix white and spatially correlated innovations as described below, with correlated variance fractions 0.4–0.55 and smoothing width 0.6 voxel. Innovations are standard normal or Student t with 4.5 degrees of freedom. Within T and less than 0.25 density units from each cutoff in clean w, that label may additionally flip independently with probability up to 0.006. Nesting can break.

The tracer channel has a different measurement process. Activity before blurring is w(1 − α w^p) at time 1 throughout the box. The subject-specific exponent p is in [1,8] and α is in [0,0.96]. It can produce a central void. The scanner applies a separable Gaussian of the reported sigma with radius floor(3 sigma + 0.5) per axis, weights proportional to exp(−k²/(2 sigma²)) at integer offsets from negative to positive radius inclusive and normalized to unit sum before boundary truncation, then a translation of less than 0.8 voxel per axis. A positive displacement shifts features toward larger indices. Sampling is trilinear at output index minus displacement. Each operation uses zero exterior samples without edge renormalization.

After sampling, multiply by the affine gain evaluated at each output center in mm, with intercept 0.8–1.2 at the grid center and gradient norm up to 0.018 per mm. Background subtraction removes a constant in [0.02,0.17]. Then add Gaussian noise with subject-specific standard deviation in [0.010,0.015], correlated variance fraction 0.35 and smoothing width 0.55 voxel. Clip to [0,1] before marking missing samples. Missingness may affect whole planes or individual voxels independently of uptake. At least 70% of locations are valid and at least 70 valid measurements are positive. Both saturation endpoints are valid data when observed. Unknown acquisition parameters need not be returned.

For each noise component draw two independent white volumes. Smooth only the second by a unit-sum separable Gaussian, using the stated width as standard deviation, radius floor(4 width + 0.5) and half-sample reflection (indices −1 and n reflect to 0 and n−1). Divide each resulting volume by its own population standard deviation over the full box. For correlated fraction f combine them with weights √(1−f) and √f respectively and rescale to the stated population standard deviation, without subtracting a sample mean. Draw components independently except for the shared structural field, which enters both channels with the same sign. Outside T both structural masks are false. Noise smoothing and scanner blur have distinct boundary conditions.

## Grading

There are 12 hidden groups of 24 independent subjects each. The acquisition and anatomy ranges describe individual subjects. The ceilings apply to means over the benchmark cohort and its groups, with no individual error ceiling. No group identifier is available. All metrics are losses. For each subject use hats for estimates and unhatted symbols for clean latent values. A norm of a volume means the Euclidean norm over all voxels without voxel-volume factors. Define set error E(A,B) as the size of the symmetric difference divided by |A|+|B|, with 0 for two empty sets. There is no smoothing or distance tolerance. The clean early density norm is positive.

| Metric | One subject | Pooled ceiling | Ceiling in every group |
|---|---|---:|---:|
| Spread balance | absolute difference between ln(D̂/R̂) and ln(D/R) | 0.0613 | 0.106 |
| Origin | Euclidean distance between ĉ and c in mm | 0.121 | 0.155 |
| Early density | ‖ŵ(0.8)−w(0.8)‖ / ‖w(0.8)‖ | 0.0287 | 0.039 |
| Visibility | mean of E for the lower and upper masks at time 1 | 0.0098 | 0.0130 |
| Infiltration | E for the two sets with w(1.2) strictly above 0.01 | 0.00786 | 0.0151 |

Visibility compares the clean threshold masks built from each solution with its own cutoffs, including the phi ≥ 0.5 requirement, against the corresponding clean truth. Infiltration uses the entire box with no additional tissue cutoff. Equality to a density threshold is negative. No ranking or tie resolution is needed.

Average subject losses arithmetically in each group. Average the 12 group values arithmetically for each pooled loss. Compare unrounded float64 values, allowing equality to a ceiling. Reward is 1.0 exactly when all interfaces, bounds, physical consistency checks and all pooled and group ceilings pass. Otherwise it is 0.0. These are synthetic research endpoints only.

The group lock is equivalent to requiring that the largest ratio of group loss to its corresponding group ceiling, across all 60 comparisons, be at most one. No strong group can compensate for another.
