# Dose engine acceptance contract

## Execution boundary

Work in `/workspace` in Python 3. Both modules are called by import. In each file preserve every byte through the line ending of `# Extension point`, including the marker and its indentation. Replace the implementation below it. You may add importable Python helpers in the workspace. Leave the package initializer empty. Only the two specified entry points are evaluated.

The verifier uses the fixed framework for initial factor generation and independent constraint and dose evaluation. Calibration and planning run in separate isolated Python processes, each serving multiple cases. Each call must be determined solely by its arguments and fixed code. Use deterministic computation, seed any random choices and make no assumptions about ordering across calls. Do not transfer state via files, global caches of cases, encoded side channels, background processes or external services. Do not inspect or alter verification data or infrastructure. The only information from calibration available to the planner is the numerical model. Ordinary imports and diagnostic prints are supported. Workers run without write access to the engine. Keep your source readable by all users.

Full verification has a 550 second internal deadline, two CPU cores, single-threaded numerical libraries by default and a working budget of 3 GiB for all processes combined. No GPU or downloads. Verification has no speed score. Failures, timeouts, invalid outputs and nonfinite measurements fail the suite.

## Case and coordinates

`case` is a dictionary, identical in meaning at both stages. Dimensions below include the small interface example. Lengths, grid sizes and limits are authoritative in each call.

| Key | Meaning |
|---|---|
| `shape` | Python tuple (number of fields b, rows h, columns w), each at least 2. n = b h w, at most 400 beamlets. |
| `region` | Integer array of length m, at most 2000 voxels. Disjoint labels 0 target, 1 and 2 organs at risk, 3 remaining tissue. All four occur. |
| `xyz` | Float array (m,3) of voxel sample centers in mm in a right-handed Cartesian frame centered on the nominal target. Axes increase in the order lateral, anterior, superior. |
| `cc` | Positive float array (m,) of represented volumes in cubic centimeters. All represented volume is in the calculation box. |
| `fractions`, `rx` | Positive integer F of identical treatment fractions and positive float R in Gy for the entire target course. Define u = R/F. |
| `cap` | Positive float upper bound on each per-fraction intensity, in machine fluence units. |
| `max_gy` | Positive float vector (4,) of course maxima indexed by region. |
| `mean_gy` | Positive float vector (2,) of course mean limits for organs 1, 2 respectively. |
| `rank` | Positive integer r at most 12. |
| `threshold_perc` | Positive float in percent of the largest full coefficient. Equality is outside the sparse pattern. |

All indices are zero based. Voxel rows correspond directly to the metadata, with no implicit spatial grid. Column index `(field * h + row) * w + column` uses C order, with columns increasing to the right and rows down in each field's own view. There is no connection between fields, no wrap, no padding, no temporal filtering and no interpolation. Geometry and any field-specific variation are already present in the influence coefficients. One vector is repeated unchanged F times. There is no extra normalization, leaf sequencing or timing correction.

## Required interfaces

1. `engine.factors.calibrate(case, S, H, W, residual)` returns a triple `(data, left, right)`. S is the initial SciPy CSR matrix (m,n) with sorted indices, no duplicates or explicit zeros. H and W are dense arrays (m,r) and (r,n). The dense (m,n) residual is the full influence A minus the initial combined influence. A is nonnegative. Influence is measured in Gy per unit of per-fraction fluence. Real inputs use double precision.

   `data` has shape (S.nnz,) in the **original** CSR storage order and must be nonnegative. `left` and `right` have exactly the shapes of H and W and may be signed. All three arrays must have absolute entries at most 10000. The verifier replaces only the stored values of S and the two dense arrays. The original indices and row pointers remain fixed, including slots whose replacement value is zero. No other storage is transmitted. For any triple of this form the combined influence is the sparse array plus the matrix product of the two dense arrays. Write B for the calibrated combined influence. Individual B entries may be signed.
2. `engine.optimization.Optimization(case).plan(S, H, W)` receives the replacement CSR matrix and factors. Metadata are in `self.case`. Return a real vector x of shape (n,) in per-fraction fluence units. The supplied `create_problem` helper, if used, appends terms to that instance and expresses doses per fraction. Its reserve is a course dose. Its weights are free design choices and are not grading parameters.

Arguments are positional. Each returned array must convert with NumPy to a real integer or floating array of the specified shape. All entries must be finite after conversion to float64. Inputs are private copies. Mutations are ignored outside each call.

## Hard checks on every case

* Require 0 ≤ x ≤ cap elementwise and at least one strictly positive element. No clipping or tolerance on these bounds.
* The dimensionless reference dose is d = A x / u. Predicted dose is e = B x / u. The latter is evaluated as separate sparse and factored products. For both vectors, each voxel in region k must be at most max_gy[k]/R. For k in {1,2} the mean over that region with weights cc must be at most mean_gy[k−1]/R. Each upper bound allows an additive 10⁻⁷ in normalized units. Require min(e) ≥ −10⁻⁷.
* In the target, every d must be at least 0.75, and at least 90% of the target voxel **count** must have d ≥ 0.90. Use exact inclusive comparisons without percentile interpolation. No other dose tolerances apply.

## Response measurements

All norms below use the square root of the sum of squares of all entries. Means are unweighted arithmetic means unless explicitly marked. Let E = A − B.

The field response matrix P has size n by 4b. Each field contributes four columns supported on that field, zero elsewhere. At row i and column j use local coordinates y = 2i/(h−1) − 1 and z = 2j/(w−1) − 1. The four profiles in order are 1, exp(−1.8(z²+y²)), z, y. Normalize each column separately to Euclidean length one. Signed profiles represent differential adjustments.

The organ sensitivity matrix G has size m by 16. Each region in label order contributes four columns. Let v be cc on that region and zero elsewhere. Let a be the centroid of xyz with weights v. The columns are v and, for each of the three axes l in order, v multiplied elementwise by (xyz[:,l] − a[l]). Normalize each column separately to Euclidean length one. The input regions have nonzero spread along each axis. Neither bank is orthogonalized.

For any label k let M(k) be the mean of d² in that region. Let X and Y be the mean squared first differences of x/u between horizontally and vertically adjacent beamlets respectively. Count each undirected pair once. Take each mean over all pairs of that direction across all fields. No edge terms outside a field.

## Binary grading

The hidden suite comprises 12 equally weighted cases. Each row must meet **both** ceilings. Pooled is the arithmetic mean of the twelve individual ratios or values, after any square root. Worst is their maximum. Use float64, inclusive limits and no rounding or extra tolerance.

| Measurement | Per-case definition | Pooled ≤ | Worst ≤ |
|---|---|---:|---:|
| Kernel | ‖E‖ / ‖A‖ | 0.0367 | 0.0385 |
| Fields | ‖E P‖ / ‖A P‖ | 0.0108 | 0.0122 |
| Sensitivity | ‖Eᵀ G‖ / ‖Aᵀ G‖ | 0.00351 | 0.00405 |
| Plan discrepancy | ‖e − d‖ / ‖d‖ | 0.000543 | 0.000622 |
| Target | square root of mean (d − 1)² over target | 0.0466 | 0.065 |
| Burden | √(0.40 M(1) + 0.32 M(2) + 0.28 M(3) + 2(0.6 X + 0.4 Y)) | 0.402 | 0.438 |

All checks must pass for reward 1.0. Any failure earns 0.0. The smoke fixture checks import and output structure only.
