# Geometric evaluation contract

## Integration

Work in `/workspace`. The entry point is `pipeline.evaluate`. The verifier imports it in a fresh isolated Python 3 interpreter with this directory on the import path. One process handles all exams. Each call concerns one independent subject. Subjects share no history or calibration data. The pair is ordered baseline then follow-up. Both exams are available in full. Use deterministic CPU computation and at most two threads. The total wall budget is 600 seconds including loading and scoring. The Python verification process has a 585 second timeout, with the remaining time reserved for shutdown and reporting. Peak verifier process RSS must be at most 3072 MiB. Leave any required compiled helpers ready for import in the workspace.

Modify **both** source files below. Extra local helpers are allowed. Keep the listed functions defined in their respective files as ordinary Python functions. The verifier checks changed files and observes calls through the original module globals on every case.

* `preprocessing/norm_ss_coregistration.py` provides `register_recurrence(pre, post, spacing, parameters, centre, baseline, follow) -> (f,g)`. Use `affine_pre_to_post_mm` for the preliminary transform.
* `evaluation/evaluate.py` provides `evaluate_tumor_model(core, brain, scores, spacing, transported) -> (plans,coverage)`. Use `create_standard_plan` and `topk_plan` on each evaluation call to produce the respective targets. Their internal signatures may change. The pipeline invokes registration exactly once and evaluation exactly three times, each time with the same baseline arrays and a list of two weight arrays. The evaluator must also work on its own under these conditions.

Preserve `pipeline.py`, `evaluation/metrics.py` and both package initializers byte for byte. The fixed pipeline commits targets before registration. It uses both returned fields in separate transport operations. The grader ignores standalone programs. Do not modify inputs, use external data, access grading files, inspect processes, bypass pipeline calls or persist information across cases. Treat all inputs as read-only NumPy arrays. No external processes or network access during verification, including imports. The public smoke test has no quality thresholds.

## Exams and geometry

All spatial arrays use three array axes in left, posterior, superior order. Voxel centres have zero-based integer indices. The physical origin is the centre of voxel (0,0,0). The nominal frame is shared by both exams and labels, with no direction flips. Physical position in mm is index times spacing, component by component. A field's last axis always follows array order. The shape S is common to both exams. Graded spatial dimensions are between 28 and 32 inclusive with spacing between 3.4 and 5.4 mm inclusive. Direct evaluator checks and smoke may use smaller arrays and other positive spacings. No wraparound is permitted.

| Input | Layout and meaning |
|---|---|
| pre, post | float32 (2, *S), contrast-enhanced T1 then T2, normalized to [0,1], skull stripped with zero background |
| spacing | float64 (3,), positive mm per index step |
| parameters | float64 (12,), row-major 3 by 3 A followed by translation b in mm |
| centre | float64 (3,), physical rotation centre c in mm |
| baseline, follow | uint8 S, labels in their respective exam grids |
| brain | bool S, exact baseline planning support, including internal fluid spaces |
| scores | float32 S, baseline model risk in [0,1], zero off brain |

Call signature is `pipeline.evaluate(pre, post, spacing, parameters, centre, baseline, follow, brain, scores)`. The preliminary affine maps a physical baseline point x to A(x−c)+c+b in follow-up space. It is approximate. The outputs f and g are finite float32 or float64 arrays `(*S,3)` containing **total** displacements in mm, including the affine contribution. At baseline x the corresponding follow-up position is x+f(x). At follow-up y the corresponding baseline position is y+g(y). These are pull coordinates for sampling the opposite exam. Return values everywhere including outside the skull.

The digital anatomy contains tissue interfaces, fluid spaces, a variable tumor bed and smooth mass redistribution. The hidden reverse displacement g* contains a global affine component, smooth spatially correlated residual motion and local tissue expansion in the reverse direction near the surgical bed (characteristic radius around 18 mm). Displacements are on the scale of a few millimetres, with local changes over centimetres. The sampled forward truth f* is the numerical inverse of this reverse map using trilinear interpolation with edge replication. Correspondences through missing tissue refer to the continuous underlying deformation.

### Follow-up acquisition

The fields f and g and both label maps are in nominal anatomical frames. Scanner effects enter the post intensities only. For channel m and nominal follow-up index i, write y = spacing times i, e = (1,0,0), s = 1−2m. The pivot c is the supplied centre. The star denotes truth.

| m | Stack | Packet k | Slice order for the readout response | ρ |
|---|---|---|---|---:|
| 0 | axial T1c | i[2] mod 4 | increasing axis 2 | 0.28 |
| 1 | coronal T2 | i[1] mod 4 | decreasing axis 1 | 0.34 |

Each stack has four unknown translations t[m,k] in mm, rotation vectors ω[m,k] in radians and relative gain changes a[m,k]. The four translations sum to zero, as do the four rotation vectors and the four gain changes, separately within each stack. The RMS of the four translation norms is in [1.4,2.1] mm, that of the rotation angles is in [2.6,4.5] degrees and |a| ≤ 0.14. R[m,k] = exp([ω[m,k]]×) is a right-handed active rotation on column vectors, with [ω]× v = ω cross v.

B is an unknown smooth scalar phase displacement in mm on the nominal follow-up grid, shared across stacks, bounded by ±4 mm and varying over centimetres. Let D₀B be its physical derivative along axis 0, using the same finite differences as for anatomical Jacobians below. On the follow-up support |D₀B| ≤ 0.56.

At each nominal voxel the ideal signal is defined by these equations in order.

    q = c + t[m,k] + R[m,k] (y − c + s B[i] e)
    p = q + g*(q)
    I[m,i] = (1 + a[m,k]) (1 + s D₀B[i]) pre[m](p)

The sample g*(q) uses trilinear interpolation with edge replication. The baseline intensity sample uses the order-three spline convention of SciPy ndimage with prefilter and nearest extension. Both sample positions are divided by spacing before interpolation. The factor 1 + s D₀B represents local signal compression or dilution within a packet. The anatomical determinant does not scale the MRI intensities. Only nominal anatomical displacements belong in the returned fields.

On nonzero follow labels the signal can be replaced. A separate smooth multiplicative receive bias in [0.78,1.22], scale in [0.94,1.06] and additive offset in [−0.008,0.008] apply per channel, in that order. Both channels can then have attenuation by a factor in [0.68,0.84] on one or two axial planes and an additive ghost on two other axial planes. Each ghost adds [0.11,0.17] times a copy shifted by ±3 or ±4 indices along axis 1 with zero padding. Call the resulting signal V.

For each in-plane position, start the readout state at zero before the first slice in the listed order. Inside the independently perturbed follow-up skull support update it to

    H_current = (1 − ρ) V[m,i] + ρ H_previous.

At each off-support voxel reset the state to zero. The state crosses packet boundaries. Independent Gaussian noise with standard deviation in [0.009,0.014] is added to the recorded state after this recurrence. Clip to [0,1], enforce a minimum of 0.001 for channel 0 inside support, and set both channels to zero outside. Thus post[0] > 0 defines the support. The label maps and skull boundaries do not supply point correspondences.

## Targets and recurrence

Labels are 0 for other voxels, 1 for necrosis, 2 for edema, 3 for enhancing tumor and 4 for resection cavity (follow-up only). Baseline core is the nonempty union of labels 1 and 3, always inside brain. The model score is 1 on core and strictly less elsewhere. The supplied brain mask is final.

Return two binary numeric or Boolean arrays stacked as `plans` of shape (2,*S). Both must include core, remain inside brain and have exactly the same voxel count K. Each voxel represents the product of the three spacings in cubic mm. Neither target may use post-treatment information.

* Plan 0 contains exactly the brain voxels at Euclidean centre distance at most 15 mm from any core voxel. K is its size. Distances are ordinary straight-line distances in physical space, evaluated in float64 on the finite grid, with no path restrictions or exterior sources.
* Plan 1 contains the K brain voxels of highest score. When fewer than K in-brain scores are positive, the ranking value for **all** candidates is instead float32(1−d/D), where d is the float64 distance in mm to the nearest positive in-brain voxel and D is its maximum over the entire grid. A fully positive grid needs no fallback. For either rule, equal ranking values favor the larger C-order flat index (last spatial axis fastest).

### Two volume measures

The pipeline calls the evaluator first with two zero arrays. Coverage must be all ones. It copies the plans before registration. The next two calls must return exactly the same plans, including under changes in follow-up data or preliminary fit. Core and brain arguments are Boolean. The grader also exercises the evaluator directly on physical margin, ties, sparse scores and empty recurrence. All returned arrays must be finite NumPy arrays with real numeric dtypes (Boolean also accepted for plans).

Each audit receives two nonnegative float64 weight grids on S as `transported`. Column 0 uses follow-up label 3 and column 1 the union of 1 and 3. Each source indicator H excludes edema and cavity. The two audits have different measures.

1. Baseline occupancy R at baseline index i is the trilinear sample of H at i + f[i]/spacing, clipped to [0,1].
2. Follow-up volume M deposits each unit H[j] at j + g[j]/spacing in baseline index space. For a clamped destination q, the contribution to integer bin i is H[j] times the product over axes d of max(0, 1−abs(i[d]−q[d])). Sum all contributions, including collisions, without clipping or renormalization. M can exceed one. Its total must equal the source count in voxel units. Multiplying by the common voxel volume gives cubic mm.

All trilinear operations use float64, with each continuous coordinate clamped to the nearest grid face. For either audit, return `coverage` of shape (2,2), rows by plan and columns as above. For weights W, C(P,W) = sum(P times W)/sum(W) over the entire grid with no further masking or rounding. Return 1 for zero denominator.

The pipeline returns a dictionary with f, g, plans, coverage for R, volume_coverage for M, and mass containing the two M grids stacked as (2,*S). Each coverage entry must agree with the respective recomputation from the submitted fields within 1e-7 absolute error. Both M arrays must be nonnegative and agree with the independently calculated bins and source totals within 1e-9 absolute error each. Both truth recurrence columns have positive mass in graded pairs.

## Numerical grading

All conditions are conjunctive. Reward is 1.0 for a complete pass and 0.0 otherwise. Limits are inclusive on unrounded float64 measurements except the strict orientation test. There are 40 independent pairs per regime. Regimes stress packet motion, phase distortion, extensive resection with satellite disease, and compound artifacts respectively. Regime identity is private. Each error is averaged over pairs, once over the entire cohort and again separately in each regime. All twenty-five ceilings apply. Each regime has its own limits, including the compound regime where all artifacts can coexist.

| Scope | Displacement (mm) | Target displacement (mm) | Log volume change | Shape strain | Two-way transport |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.162 | 0.166 | 0.01598 | 0.01942 | 0.02887 |
| Motion | 0.139 | 0.135 | 0.0147 | 0.0172 | 0.02535 |
| Distortion | 0.182 | 0.167 | 0.01795 | 0.022 | 0.0291 |
| Resection | 0.142 | 0.157 | 0.01425 | 0.01725 | 0.02635 |
| Compound | 0.194 | 0.206 | 0.01752 | 0.02242 | 0.0357 |

Use the baseline brain mask for f and post[0] > 0 for g. A two-direction RMS is the square root of the equally weighted average of the two within-mask mean squared errors. Vector errors use the squared Euclidean norm, with no division by three. A star denotes hidden truth.

1. Displacement is the two-direction RMS of f−f* and g−g*.
2. Target displacement is the square root of the mean squared norm of f−f* over the **union** of the two reference plans.
3. For field u, J(u) is det(I + Du), where row a, column b of Du is the derivative of physical displacement component a along physical axis b. Use centred differences across adjacent neighbours divided by twice the axis spacing, with first-order one-sided differences at the two grid faces. No mask-boundary adjustment. Log volume change is the two-direction RMS of ln J(u)−ln J(u*) for the corresponding directions.
4. Shape strain uses the trace-free part of Green–Lagrange strain. With F = I + Du and C = FᵀF, let S(u) = (C − tr(C) I / 3) / 2. Measure the two-direction RMS of S(u)−S(u*) using the squared Frobenius norm (sum of all nine squared entries).
5. Two-way transport is the mean of eight relative L1 errors. Four grids are the two R and two M above. For the other four, transport each of the two reference plans into follow-up space. Sample the plan with g for occupancy U and deposit unit plan voxels with f for volume V, using exactly the same clamping and weights. For each grid W the error is sum(abs(W−W*))/sum(W*) on the full grid. W* uses truth fields with the same masks and rules. These reverse audits are computed by the grader. Return only the pipeline outputs specified above.

For each plan P and recurrence indicator H the two ways of counting the same intersection must agree to 1e-9 absolute in voxel units. The verifier checks sum(P M) = sum(H U) and sum(P R) = sum(H V) using the submitted fields.

**Every pair** must also meet all of these safeguards.

* Each displacement component has magnitude at most 19.2 mm. J for each direction is between 0.45 and 2.2 at every grid point including exterior voxels.
* Each elementary grid cell has six tetrahedra. For each permutation of the three axes, start at its low corner and step one index along each axis in that order, giving four vertices. Map each physical vertex x to x+u(x). The determinant of the three successive mapped edges divided by that of the original edges must be strictly positive for every tetrahedron, for both fields, including exterior cells.
* The two-direction RMS of round-trip displacement is at most 0.038 mm. The baseline residual is f(x)+g(x+f(x)) in physical coordinates and the follow-up residual exchanges f and g. Sample off-grid vectors componentwise by the specified trilinear rule.
* Let E be the largest absolute difference between recomputed C(P,W) and C(P,W*) over all eight coverage entries, T the target displacement RMS and D the two-direction displacement RMS in mm for this pair. The joint patient error sqrt((E/0.045)² + (T/0.48)² + (D/0.40)²) must be at most 1. This bounds global correspondence, target localization and coverage even for a single subject.

Replayed cases must produce identical plans and maximum absolute field differences at most 1e-6 mm. Additional calls with perturbed follow-up intensities, labels and affine translation check for unchanged plans. Invalid files, missing calls, nonfinite results, out-of-spec shapes, failed cases or execution failure earn zero. These limits describe this phantom benchmark only.
