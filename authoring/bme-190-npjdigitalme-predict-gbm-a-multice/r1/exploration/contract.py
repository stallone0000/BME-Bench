from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s.replace('Budget 600 seconds total including loading and scoring, and 3 GiB total working memory.', 'The total wall budget is 600 seconds including loading and scoring. The Python verification process has a 585 second timeout, with the remaining time reserved for shutdown and reporting. Peak verifier process RSS must be at most 3072 MiB.').replace('The pipeline passes the returned forward field into the recurrence transport operation between these stages.', 'The fixed pipeline commits targets before registration. It uses both returned fields in separate transport operations.').replace('Use `create_standard_plan` and `topk_plan` to produce the respective targets.', 'Use `create_standard_plan` and `topk_plan` on each evaluation call to produce the respective targets.').replace('The original module assumes unit voxel size.', 'All three evaluation calls must accept the same baseline arrays and a list of two weight arrays. The evaluator must also work on its own under these conditions.')
s=s.replace('The inputs are read-only NumPy arrays.', 'Treat all inputs as read-only NumPy arrays. No external processes or network access during verification.').replace('between 28 and 48 inclusive','between 28 and 34 inclusive')
s=s.replace('The frame is shared by both exams, with no direction flips.', 'The nominal frame is shared by both exams and labels, with no direction flips.').replace('smooth spatially correlated residual motion and local tissue expansion in the reverse direction near the surgical bed.', 'smooth spatially correlated residual motion and local tissue expansion in the reverse direction near the surgical bed (characteristic radius around 18 mm).')
s=s[:s.index('In unchanged tissue')]+'''### Follow-up acquisition

Fields f and g describe the nominal anatomy. The labels are in this frame. Scanner residuals affect intensities only. At a follow-up index i, let y = spacing times i and e = (1,0,0) in physical axis order. The clean tissue signal in channel m is pre[m] sampled at physical point

    y + g*(y) + t[m,k] + (1−2m) B(y) e

and multiplied by 1 + a[m,k]. Here * denotes truth. Sampling divides the physical point by spacing and uses the order-three spline convention of SciPy ndimage with prefilter and nearest extension.

* Channel 0 has axial slices, with packet k = i[2] modulo 4. Channel 1 has coronal slices, with k = i[1] modulo 4. Each channel has its own unknown 3D packet translations t in mm and relative gain changes a. The unweighted sum over the four packets is zero separately for each translation component and each channel's gain changes. The RMS translation norm across packets lies in [1.4, 2.1] mm. Absolute packet gain changes are at most 0.14.
* B is an unknown smooth phase-encoding displacement in mm shared with opposite polarity, varying over several centimetres, clipped to [−4,4] mm. All scanner displacements in the formula are expressed in the baseline physical frame. These terms are absent from both anatomical outputs.
* Signals at nonzero follow labels can change or be replaced. Each channel has its own smooth multiplicative receive bias, intensity scale and offset. There can be localized attenuation on one or two axial planes or a small displaced ghost along axis 1 on two axial planes. Independent additive Gaussian noise has nominal standard deviation in [0.009,0.014] before clipping to [0,1]. The follow-up skull support is independently perturbed. post[0] is strictly positive inside this support, zero outside. Foreground and tumor masks do not supply point correspondences.

'''+s[s.index('## Targets'):]
s=s[:s.index('The pipeline supplies')]+'''### Two volume measures

The pipeline calls the evaluator first with two zero arrays. Coverage must be all ones. It copies the plans before registration. The next two calls must return exactly the same plans, including under changes in follow-up data or preliminary fit. The grader also exercises the evaluator directly on physical margin, ties, sparse scores and empty recurrence. All returned arrays must be finite NumPy arrays with real numeric dtypes (Boolean also accepted for plans).

Each audit receives two nonnegative float64 weight grids on S as `transported`. Column 0 uses follow-up label 3 and column 1 the union of 1 and 3. Each source indicator H excludes edema and cavity. The two audits have different measures.

1. Baseline occupancy R at baseline index i is the trilinear sample of H at i + f[i]/spacing, clipped to [0,1].
2. Follow-up volume M deposits each unit H[j] at j + g[j]/spacing in baseline index space. For a clamped destination q, the contribution to integer bin i is H[j] times the product over axes d of max(0, 1−abs(i[d]−q[d])). Sum all contributions, including collisions, without clipping or renormalization. M can exceed one. Its total must equal the source count in voxel units. Multiplying by the common voxel volume gives cubic mm.

All trilinear operations use float64, with each continuous coordinate clamped to the nearest grid face. For either audit, return `coverage` of shape (2,2), rows by plan and columns as above. For weights W, C(P,W) = sum(P times W)/sum(W) over the entire grid with no further masking or rounding. Return 1 for zero denominator.

The pipeline returns a dictionary with f, g, plans, coverage for R, volume_coverage for M, and mass containing the two M grids stacked as (2,*S). Each coverage entry must agree with the respective recomputation from the submitted fields within 1e-7 absolute error. Both M arrays must be nonnegative and agree with the independently calculated bins and source totals within 1e-9 absolute error each. Both truth recurrence columns have positive mass in graded pairs.

## Numerical grading

All conditions are conjunctive. Reward is 1.0 for a complete pass and 0.0 otherwise. Limits are inclusive on unrounded float64 measurements except the strict orientation test. There are 40 independent pairs per regime. Regimes stress packet motion, phase distortion, extensive resection with satellite disease, and compound artifacts respectively. Regime identity is private. Each error is averaged over pairs, once over the entire cohort and again separately in each regime. All twenty ceilings apply.

CAP_TABLE

'''+s[s.index('Use the baseline brain'):]
s=s[:s.index('4. Recurrence transport')]+'''4. Recurrence transport is the arithmetic mean of four relative L1 errors, one per column and measure. For each W in R or M, the error is sum(abs(W−W*))/sum(W*) over the full grid. W* uses the corresponding truth field and the identical transport rule.

**Every pair** must also meet all of these safeguards.

* Each displacement component has magnitude at most 25 mm. J for each direction is between 0.30 and 2.85 at every grid point including exterior voxels.
* Each elementary grid cell has six tetrahedra. For each permutation of the three axes, start at its low corner and step one index along each axis in that order, giving four vertices. Map each physical vertex x to x+u(x). The determinant of the three successive mapped edges divided by that of the original edges must be strictly positive for every tetrahedron, for both fields, including exterior cells.
* The two-direction RMS of round-trip displacement is at most 0.085 mm. The baseline residual is f(x)+g(x+f(x)) in physical coordinates and the follow-up residual exchanges f and g. Sample off-grid vectors componentwise by the specified trilinear rule.
* The largest absolute difference between recomputed C(P,W) and C(P,W*) is at most 0.04 across all eight entries.

Replayed cases must produce identical plans and maximum absolute field differences at most 1e-6 mm. Additional calls with perturbed follow-up intensities, labels and affine translation check for unchanged plans. Invalid files, missing calls, nonfinite results, out-of-spec shapes, failed cases or execution failure earn zero. These limits describe this phantom benchmark only.
'''
p.write_text(s)
