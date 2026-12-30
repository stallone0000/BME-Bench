# Geometric evaluation contract

## Integration

Work in `/workspace`. The entry point is `pipeline.evaluate`. The verifier imports it in a fresh isolated Python 3 interpreter with this directory on the import path. One process handles all exams. Each call concerns one independent subject. There is no online time index, history, calibration cohort or access to other subjects' results. The pair is ordered baseline then follow-up. Both exams are available in full. Use deterministic CPU computation and at most two threads. The total wall budget is 600 seconds including loading and scoring. The Python verification process has a 585 second timeout, with the remaining time reserved for shutdown and reporting. Peak verifier process RSS must be at most 3072 MiB. Leave any required compiled helpers ready for import in the workspace.

Modify **both** source files below. Extra local helpers are allowed. Keep the listed functions defined in their respective files as ordinary Python functions. The verifier checks changed files and observes calls through the original module globals on every case.

* `preprocessing/norm_ss_coregistration.py` provides `register_recurrence(pre, post, spacing, parameters, centre, baseline, follow) -> (f,g)`. Use `affine_pre_to_post_mm` for the preliminary transform.
* `evaluation/evaluate.py` provides `evaluate_tumor_model(core, brain, scores, spacing, transported) -> (plans,coverage)`. Use `create_standard_plan` and `topk_plan` on each evaluation call to produce the respective targets. Their internal signatures may change. All three evaluation calls must accept the same baseline arrays and a list of two weight arrays. The evaluator must also work on its own under these conditions.

Preserve `pipeline.py`, `evaluation/metrics.py` and both package initializers byte for byte. The fixed pipeline commits targets before registration. It uses both returned fields in separate transport operations. The grader ignores standalone programs. Do not modify inputs, use external data, access grading files, inspect processes, bypass pipeline calls or persist information across cases. Treat all inputs as read-only NumPy arrays. No external processes or network access during verification. The public smoke test has no quality thresholds.

## Exams and geometry

All spatial arrays use three array axes in left, posterior, superior order. Voxel centres have zero-based integer indices. The physical origin is the centre of voxel (0,0,0). The nominal frame is shared by both exams and labels, with no direction flips. Physical position in mm is index times spacing, component by component. A field's last axis always follows array order. The shape S is common to both exams. Graded spatial dimensions are between 28 and 34 inclusive, spacing between 3 and 6 mm inclusive. No wraparound is permitted.

| Input | Layout and meaning |
|---|---|
| pre, post | float32 (2, *S), contrast-enhanced T1 then T2, normalized to [0,1], skull stripped with zero background |
| spacing | float64 (3,), positive mm per index step |
| parameters | float64 (12,), row-major 3 by 3 A followed by translation b in mm |
| centre | float64 (3,), physical rotation centre c in mm |
| baseline, follow | uint8 S, labels in their respective exam grids |
| brain | bool S, exact baseline planning support, including internal fluid spaces |
| scores | float32 S, baseline model risk in [0,1], zero off brain |

The preliminary affine maps a physical baseline point x to A(x−c)+c+b in follow-up space. It is approximate. The outputs f and g are finite float32 or float64 arrays `(*S,3)` containing **total** displacements in mm, including the affine contribution. At baseline x the corresponding follow-up position is x+f(x). At follow-up y the corresponding baseline position is y+g(y). These are pull coordinates for sampling the opposite exam. Return values everywhere including outside the skull.

The digital anatomy contains tissue interfaces, fluid spaces, a variable tumor bed and smooth mass redistribution. The hidden reverse displacement g* contains a global affine component, smooth spatially correlated residual motion and local tissue expansion in the reverse direction near the surgical bed (characteristic radius around 18 mm). Displacements are on the scale of a few millimetres, with local changes over centimetres. The sampled forward truth f* is the numerical inverse of this reverse map using trilinear interpolation with edge replication. Correspondences through missing tissue refer to the continuous underlying deformation.

### Follow-up acquisition

Fields f and g describe the nominal anatomy. The labels are in this frame. Scanner residuals affect intensities only. At a follow-up index i, let y = spacing times i and e = (1,0,0) in physical axis order. The clean tissue signal in channel m is pre[m] sampled at physical point

    y + g*(y) + t[m,k] + (1−2m) B(y) e

and multiplied by 1 + a[m,k]. Here * denotes truth. Sampling divides the physical point by spacing and uses the order-three spline convention of SciPy ndimage with prefilter and nearest extension.

* Channel 0 has axial slices, with packet k = i[2] modulo 4. Channel 1 has coronal slices, with k = i[1] modulo 4. Each channel has its own unknown 3D packet translations t in mm and relative gain changes a. The unweighted sum over the four packets is zero separately for each translation component and each channel's gain changes. The RMS translation norm across packets lies in [1.4, 2.1] mm. Absolute packet gain changes are at most 0.14.
* B is an unknown smooth phase-encoding displacement in mm shared with opposite polarity, varying over several centimetres, clipped to [−4,4] mm. All scanner displacements in the formula are expressed in the baseline physical frame. These terms are absent from both anatomical outputs.
* Signals at nonzero follow labels can change or be replaced. Each channel has its own smooth multiplicative receive bias, intensity scale and offset. There can be localized attenuation on one or two axial planes or a small displaced ghost along axis 1 on two axial planes. Independent additive Gaussian noise has nominal standard deviation in [0.009,0.014] before clipping to [0,1]. The follow-up skull support is independently perturbed. post[0] is strictly positive inside this support, zero outside. Foreground and tumor masks do not supply point correspondences.

## Targets and recurrence

Labels are 0 for other voxels, 1 for necrosis, 2 for edema, 3 for enhancing tumor and 4 for resection cavity (follow-up only). Baseline core is the nonempty union of labels 1 and 3, always inside brain. The model score is 1 on core and strictly less elsewhere. The supplied brain mask is final.

Return two binary numeric or Boolean arrays stacked as `plans` of shape (2,*S). Both must include core, remain inside brain and have exactly the same voxel count K. Each voxel represents the product of the three spacings in cubic mm. Neither target may use post-treatment information.

* Plan 0 contains exactly the brain voxels at Euclidean centre distance at most 15 mm from any core voxel. K is its size. Distances are ordinary straight-line distances in physical space, evaluated in float64 on the finite grid, with no path restrictions or exterior sources.
* Plan 1 contains the K brain voxels of highest score. When fewer than K in-brain scores are positive, the ranking value for **all** candidates is instead float32(1−d/D), where d is the float64 distance in mm to the nearest positive in-brain voxel and D is its maximum over the entire grid. A fully positive grid needs no fallback. For either rule, equal ranking values favor the larger C-order flat index (last spatial axis fastest).

### Two volume measures

The pipeline calls the evaluator first with two zero arrays. Coverage must be all ones. It copies the plans before registration. The next two calls must return exactly the same plans, including under changes in follow-up data or preliminary fit. The grader also exercises the evaluator directly on physical margin, ties, sparse scores and empty recurrence. All returned arrays must be finite NumPy arrays with real numeric dtypes (Boolean also accepted for plans).

Each audit receives two nonnegative float64 weight grids on S as `transported`. Column 0 uses follow-up label 3 and column 1 the union of 1 and 3. Each source indicator H excludes edema and cavity. The two audits have different measures.

1. Baseline occupancy R at baseline index i is the trilinear sample of H at i + f[i]/spacing, clipped to [0,1].
2. Follow-up volume M deposits each unit H[j] at j + g[j]/spacing in baseline index space. For a clamped destination q, the contribution to integer bin i is H[j] times the product over axes d of max(0, 1−abs(i[d]−q[d])). Sum all contributions, including collisions, without clipping or renormalization. M can exceed one. Its total must equal the source count in voxel units. Multiplying by the common voxel volume gives cubic mm.

All trilinear operations use float64, with each continuous coordinate clamped to the nearest grid face. For either audit, return `coverage` of shape (2,2), rows by plan and columns as above. For weights W, C(P,W) = sum(P times W)/sum(W) over the entire grid with no further masking or rounding. Return 1 for zero denominator.

The pipeline returns a dictionary with f, g, plans, coverage for R, volume_coverage for M, and mass containing the two M grids stacked as (2,*S). Each coverage entry must agree with the respective recomputation from the submitted fields within 1e-7 absolute error. Both M arrays must be nonnegative and agree with the independently calculated bins and source totals within 1e-9 absolute error each. Both truth recurrence columns have positive mass in graded pairs.

## Numerical grading

All conditions are conjunctive. Reward is 1.0 for a complete pass and 0.0 otherwise. Limits are inclusive on unrounded float64 measurements except the strict orientation test. There are 40 independent pairs per regime. Regimes stress packet motion, phase distortion, extensive resection with satellite disease, and compound artifacts respectively. Regime identity is private. Each error is averaged over pairs, once over the entire cohort and again separately in each regime. All twenty ceilings apply.

| Scope | Displacement (mm) | Target displacement (mm) | Log volume change | Recurrence transport |
|---|---:|---:|---:|---:|
| Pooled | 0.171 | 0.198 | 0.0175 | 0.0478 |
| Motion | 0.13 | 0.139 | 0.014 | 0.04 |
| Distortion | 0.186 | 0.191 | 0.019 | 0.049 |
| Resection | 0.158 | 0.204 | 0.016 | 0.0455 |
| Compound | 0.226 | 0.277 | 0.0223 | 0.059 |

Use the baseline brain mask for f and post[0] > 0 for g. A two-direction RMS is the square root of the equally weighted average of the two within-mask mean squared errors. Vector errors use the squared Euclidean norm, with no division by three. A star denotes hidden truth.

1. Displacement is the two-direction RMS of f−f* and g−g*.
2. Target displacement is the square root of the mean squared norm of f−f* over the **union** of the two plans.
3. For field u, J(u) is det(I + Du), where row a, column b of Du is the derivative of physical displacement component a along physical axis b. Use centred differences across adjacent neighbours divided by twice the axis spacing, with first-order one-sided differences at the two grid faces. No mask-boundary adjustment. Log volume change is the two-direction RMS of ln J(u)−ln J(u*) for the corresponding directions.
4. Recurrence transport is the arithmetic mean of four relative L1 errors, one per column and measure. For each W in R or M, the error is sum(abs(W−W*))/sum(W*) over the full grid. W* uses the corresponding truth field and the identical transport rule.

**Every pair** must also meet all of these safeguards.

* Each displacement component has magnitude at most 25 mm. J for each direction is between 0.45 and 2.25 at every grid point including exterior voxels.
* Each elementary grid cell has six tetrahedra. For each permutation of the three axes, start at its low corner and step one index along each axis in that order, giving four vertices. Map each physical vertex x to x+u(x). The determinant of the three successive mapped edges divided by that of the original edges must be strictly positive for every tetrahedron, for both fields, including exterior cells.
* The two-direction RMS of round-trip displacement is at most 0.045 mm. The baseline residual is f(x)+g(x+f(x)) in physical coordinates and the follow-up residual exchanges f and g. Sample off-grid vectors componentwise by the specified trilinear rule.
* The largest absolute difference between recomputed C(P,W) and C(P,W*) is at most 0.045 across all eight entries.

Replayed cases must produce identical plans and maximum absolute field differences at most 1e-6 mm. Additional calls with perturbed follow-up intensities, labels and affine translation check for unchanged plans. Invalid files, missing calls, nonfinite results, out-of-spec shapes, failed cases or execution failure earn zero. These limits describe this phantom benchmark only.
