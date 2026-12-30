# Geometric evaluation contract

## Integration

Work in `/workspace`. The entry point is `pipeline.evaluate`. The verifier imports it in a fresh isolated Python 3 interpreter with this directory on the import path. One process handles all exams. Each call concerns one independent subject. There is no online time index, history, calibration cohort or access to other subjects' results. The pair is ordered baseline then follow-up. Both exams are available in full. Use deterministic CPU computation and at most two threads. Budget 600 seconds total including loading and scoring, and 3 GiB total working memory. Leave any required compiled helpers ready for import in the workspace.

Modify **both** source files below. Extra local helpers are allowed. Keep the listed functions defined in their respective files as ordinary Python functions. The verifier checks changed files and observes calls through the original module globals on every case.

* `preprocessing/norm_ss_coregistration.py` provides `register_recurrence(pre, post, spacing, parameters, centre, baseline, follow) -> (f,g)`. Use `affine_pre_to_post_mm` for the preliminary transform.
* `evaluation/evaluate.py` provides `evaluate_tumor_model(core, brain, scores, spacing, transported) -> (plans,coverage)`. Use `create_standard_plan` and `topk_plan` to produce the respective targets. Their internal signatures may change. The original module assumes unit voxel size.

Preserve `pipeline.py`, `evaluation/metrics.py` and both package initializers byte for byte. The pipeline passes the returned forward field into the recurrence transport operation between these stages. The grader ignores standalone programs. Do not modify inputs, use external data, access grading files, inspect processes, bypass pipeline calls or persist information across cases. The inputs are read-only NumPy arrays. The public smoke test has no quality thresholds.

## Exams and geometry

All spatial arrays use three array axes in left, posterior, superior order. Voxel centres have zero-based integer indices. The physical origin is the centre of voxel (0,0,0). The frame is shared by both exams, with no direction flips. Physical position in mm is index times spacing, component by component. A field's last axis always follows array order. The shape S is common to both exams. Graded spatial dimensions are between 28 and 48 inclusive, spacing between 3 and 6 mm inclusive. No wraparound is permitted.

| Input | Layout and meaning |
|---|---|
| pre, post | float32 (2, *S), contrast-enhanced T1 then T2, normalized to [0,1], skull stripped with zero background |
| spacing | float64 (3,), positive mm per index step |
| parameters | float64 (12,), row-major 3 by 3 A followed by translation b in mm |
| centre | float64 (3,), physical rotation centre c in mm |
| baseline, follow | uint8 S, labels in their respective exam grids |
| brain | bool S, exact baseline planning support, including internal fluid spaces |
| scores | float32 S, baseline model risk in [0,1], zero off brain |

The preliminary affine maps a physical baseline point x to A(x−c)+c+b in follow-up space. It is approximate. The outputs f and g are finite float32 or float64 arrays (*S,3) containing **total** displacements in mm, including the affine contribution. At baseline x the corresponding follow-up position is x+f(x). At follow-up y the corresponding baseline position is y+g(y). These are pull coordinates for sampling the opposite exam. Return values everywhere including outside the skull.

The digital anatomy contains tissue interfaces, fluid spaces, a variable tumor bed and smooth mass redistribution. The hidden reverse displacement g* contains a global affine component, smooth spatially correlated residual motion and local tissue expansion in the reverse direction near the surgical bed. Displacements are on the scale of a few millimetres, with local changes over centimetres. The sampled forward truth f* is the numerical inverse of this reverse map using trilinear interpolation with edge replication. Correspondences through missing tissue refer to the continuous underlying deformation.

In unchanged tissue the clean post signal is the pre signal sampled at the true reverse coordinates by order-three spline interpolation (SciPy ndimage convention with prefilter and nearest extension). The two channels share geometry. The post exam has its own skull support, spatially varying multiplicative receive fields, independent additive Gaussian noise and clipping to [0,1]. It can contain intensity drift, displaced ghost signal or slice attenuation. Local disease, edema and surgery can change or replace tissue signal. Neither foreground masks nor tumor labels are exact point correspondences. These are acquisition assumptions, with no requirement on the internal similarity measure or parameterization.

## Targets and recurrence

Labels are 0 for other voxels, 1 for necrosis, 2 for edema, 3 for enhancing tumor and 4 for resection cavity (follow-up only). Baseline core is the nonempty union of labels 1 and 3, always inside brain. The model score is 1 on core and strictly less elsewhere. The supplied brain mask is final.

Return two binary numeric or Boolean arrays stacked as `plans` of shape (2,*S). Both must include core, remain inside brain and have exactly the same voxel count K. Each voxel represents the product of the three spacings in cubic mm. Neither target may use post-treatment information.

* Plan 0 contains exactly the brain voxels at Euclidean centre distance at most 15 mm from any core voxel. K is its size. Distances are ordinary straight-line distances in physical space, evaluated in float64 on the finite grid, with no path restrictions or exterior sources.
* Plan 1 contains the K brain voxels of highest score. When fewer than K in-brain scores are positive, the ranking value for **all** candidates is instead float32(1−d/D), where d is the float64 distance in mm to the nearest positive in-brain voxel and D is its maximum over the entire grid. A fully positive grid needs no fallback. For either rule, equal ranking values favor the larger C-order flat index (last spatial axis fastest).

The pipeline supplies `transported` as two float64 occupancy arrays R on S. Column 0 represents follow-up label 3, column 1 the union of 1 and 3. Neither includes edema or cavity. For each column the occupancy is the trilinearly interpolated binary indicator at baseline index i plus f[i]/spacing. Clamp continuous sample coordinates to the nearest grid face before interpolation, with no padding by zeros. Clip roundoff to [0,1]. All interpolations specified for grading use float64 and this same boundary rule.

Return finite numeric `coverage` of shape (2,2), rows by plan and columns as above. Each entry C(P,R) is sum(P times R)/sum(R), summed over the entire baseline grid without further masking, weighting or rounding. If the denominator vanishes the value is 1. Return fractions. The grader independently checks both masks exactly and each entry to absolute tolerance 1e-7 against the submitted f. Ground truth recurrence mass is positive for both columns.

## Numerical grading

All conditions are conjunctive. The reward is 1.0 for a complete pass and 0.0 otherwise. All limits are inclusive and use unrounded float64 values. There are 12 hidden acquisition and pathology regimes with 6 independent pairs each. The limits below apply to arithmetic means of **per-pair** metrics, first over all pairs, and also separately within every regime. Low noise means nominal additive standard deviation at most 0.008 normalized intensity units before clipping. Higher noise uses the other column. This designation is a property of a whole regime and is not an input.

| Error | Pooled maximum | Low noise maximum per regime | Higher noise maximum per regime |
|---|---:|---:|---:|
| Displacement (mm) | 0.174 | 0.183 | 0.270 |
| Target displacement (mm) | 0.175 | 0.189 | 0.322 |
| Log volume change | 0.0189 | 0.0191 | 0.028 |
| Recurrence transport | 0.0427 | 0.044 | 0.074 |

Use the baseline brain mask for f and post[0] > 0 for g. A two-direction RMS is the square root of the equally weighted average of the two within-mask mean squared errors. Vector errors use the squared Euclidean norm, with no division by three. A star denotes hidden truth.

1. Displacement is the two-direction RMS of f−f* and g−g*.
2. Target displacement is the square root of the mean squared norm of f−f* over the **union** of the two plans.
3. For field u, J(u) is det(I + Du), where row a, column b of Du is the derivative of physical displacement component a along physical axis b. Use centred differences across adjacent neighbours divided by twice the axis spacing, with first-order one-sided differences at the two grid faces. No mask-boundary adjustment. Log volume change is the two-direction RMS of ln J(u)−ln J(u*) for the corresponding directions.
4. Recurrence transport is the arithmetic mean over the two recurrence columns of sum(abs(R−R*))/sum(R*), over the full grid. R* uses f* with identical interpolation.

**Every pair** must also meet all of these safeguards.

* Each displacement component has magnitude at most 25 mm. J for each direction is between 0.30 and 2.85 at every grid point including exterior voxels.
* The two-direction RMS of the round-trip displacement is at most 0.085 mm. The baseline residual is f(x)+g(x+f(x)) in physical coordinates and the follow-up residual exchanges f and g. Sample off-grid vectors componentwise by the specified trilinear rule.
* The largest absolute difference between C(P,R) recomputed from f and C(P,R*) is at most 0.04 across all four entries.

Invalid files, missing calls, nonfinite results, out-of-spec shapes, failed cases or execution failure earn zero. The limits describe this phantom benchmark only.
