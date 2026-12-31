# Single-snapshot calibration contract

## Integration

Use Python 3 in /workspace. Edit both existing modules below their respective `    # Extension point` lines. Keep each marker and all preceding bytes intact. Keep scan.py unchanged. Additional local modules are allowed. The worker uses a fresh process with /workspace first on the import path and calls, for each subject in shuffled order,

```python
pde = glioma.PDE(d)
loss = losses.Losses(d)
theta = loss.infer(pde)
frames = pde.forecast(theta)
```

Both outputs must convert with NumPy to finite real floating arrays of the specified shapes. The worker passes a separate float64 copy of the parameter vector to forecast. Use the existing instance methods pde.ic and pde.pde3d for the initial field and spatial dynamics, and loss.fseg1loss and loss.fseg2loss for both image terms in calibration. These four calls are monitored on each subject across the two entry points. They must participate in the computation. Additional operators and numerical backends are allowed. Do not replace those methods or use dummy calls. No command-line submission or files of predictions are read.

Treat each subject independently. Use only d and fixed code or constants. No network, GPU, additional datasets, cross-subject fitting, grader inspection or modification, process manipulation or case-specific lookups. No randomness unless locally seeded and reproducible. Run within the 600 s verification window for the entire suite with two CPU cores and at most 3 GiB total memory. Use at most two compute threads. Timing has no quality score.

## Scan object

The scored volume shape is (17,17,15) in **x,y,z** order. Indices start at zero and increase along the corresponding positive axes. For shape n the voxel center with index i is at 2.5 times (i − (n−1)/2) mm componentwise. All volumes use this lattice. There are no implicit transpositions or rescalings. All images are from normalized time 1. No additional temporal samples are available. The public smoke shape is smaller and tests interface only.

| d attribute | Shape and meaning |
|---|---|
| xyz | volume shape plus a final axis of length 3, float64 centers in mm |
| phi | float64 diffuse tissue fraction in [0.005,1] |
| P | float64 relative diffusivity in [0.1,1], including the white and grey mixture |
| flair, core | boolean lower and upper visibility masks, respectively |
| pet, valid | normalized float64 uptake in [0,1] and boolean observed flag. Missing entries store 0. A measured zero is valid |
| sigma | known isotropic instrument blur standard deviation in voxels |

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

The sum includes only in-bounds face neighbours. All right-hand values are at the same old time. The box has zero external flux. There is no interior threshold, clipping, extrapolation, interpolation between times or resetting at imaging. Frames are steps 32, 40 and 48. Each submitted value must be within 1e−7 absolute of float64 replay from the returned parameters. Scores use replay, eliminating differences from roundoff near contours.

## Measurement domain

The clean visible quantity is w=phi times u. Structural positives require phi ≥ 0.5 and w strictly above the corresponding subject cutoff at time 1. Observations threshold perturbed w. The two channels have shared and independent spatially correlated errors of combined RMS roughly 0.04–0.09 density units on a scale of about one voxel. Nesting can break. Neither channel is a clean contour.

The tracer channel has a different measurement process. Before imaging, activity is proportional to w with a possible fractional loss in dense tissue. The loss fraction increases as a subject-dependent power of w, with exponent between 1 and 8 and maximum fraction between 0 and 0.96. It can produce a central void. The scanner applies a separable Gaussian of the reported sigma with radius floor(3 sigma + 0.5) per axis, unit sum before boundary truncation, then a translation of less than 0.8 voxel per axis. A positive displacement shifts features toward larger indices. Sampling is trilinear at output index minus displacement. Each operation uses zero exterior samples without edge renormalization.

After sampling, sensitivity is an affine spatial gain with intercept 0.8–1.2 at the grid center and gradient norm up to 0.018 per mm. Background subtraction removes a constant in [0.02,0.17]. Additive noise includes independent and spatially correlated components with combined RMS around 0.01–0.015. Measurements saturate at 0 and 1 before missing samples are marked. Acquisition biases and nuisance parameters are unknown and need not be returned. The observation family allows variation in distributions and single-voxel errors.

## Grading

There are 12 hidden groups of 24 independent subjects each. No group identifier is available. All metrics are losses. For each subject use hats for estimates and unhatted symbols for clean latent values. A norm of a volume means the Euclidean norm over all voxels without voxel-volume factors. Define set error E(A,B) as the size of the symmetric difference divided by |A|+|B|, with 0 for two empty sets. There is no smoothing or distance tolerance. The clean early density norm is positive.

| Metric | One subject | Pooled ceiling | Ceiling in every group |
|---|---|---:|---:|
| Spread balance | absolute difference between ln(D̂/R̂) and ln(D/R) | 0.0423 | 0.061 |
| Origin | Euclidean distance between ĉ and c in mm | 0.096 | 0.144 |
| Early density | ‖ŵ(0.8)−w(0.8)‖ / ‖w(0.8)‖ | 0.021 | 0.02755 |
| Visibility | mean of E for the lower and upper masks at time 1 | 0.010 | 0.0118 |
| Infiltration | E for the two sets with w(1.2) strictly above 0.01 | 0.00405 | 0.00565 |

Visibility compares the clean threshold masks built from each solution with its own cutoffs, including the phi ≥ 0.5 requirement, against the corresponding clean truth. Infiltration uses the entire box with no additional tissue cutoff. Equality to a density threshold is negative. No ranking or tie resolution is needed.

Average subject losses arithmetically in each group. Average the 12 group values arithmetically for each pooled loss. Compare unrounded float64 values, allowing equality to a ceiling. Reward is 1.0 exactly when all interfaces, bounds, physical consistency checks and all pooled and group ceilings pass. Otherwise it is 0.0. These are synthetic research endpoints only.

The group lock is equivalent to requiring that the largest ratio of group loss to its corresponding group ceiling, across all 60 comparisons, be at most one. No strong group can compensate for another.
