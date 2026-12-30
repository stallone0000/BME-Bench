# Adaptive photon dose engine

## Execution and isolation

Work offline in Python 3 in `/workspace`. Keep both engine modules byte-identical through the newline of each `# Extension point` marker, including indentation. Leave `engine/__init__.py` empty. Replace the implementations below the markers. Additional readable Python source files are allowed. The verifier snapshots regular, non-symlink `.py` files under the workspace and makes them available for import in isolated, unprivileged workers. Only the two entry points below are called. Diagnostic prints are ignored.

Calibration runs once per course in a separate process from planning. The only submission data passed from calibration to planning are the three numerical arrays of the compressed model. Each planning call uses a new instance. Workers can serve multiple calls and courses. Each answer must be deterministic given only its arguments and fixed code. Seed any random choices. No retained case state, file communication, encoded side channels, background processes, external services or access to verification data or infrastructure. Do not modify the framework or verifier. Inputs are private copies.

The suite has two CPU cores, no GPU and a 3 GiB aggregate resident memory budget sampled every 100 ms across visible processes. Numerical libraries default to one thread. The verifier sends TERM at 548 seconds and KILL two seconds later, within the 600 second outer timeout. Workers must exit within 15 seconds of input closing. Errors, invalid shapes or types, nonfinite results, missed deadlines and incomplete suites fail verification. There is no speed score.

## Commissioning data

Indices start at zero. All real inputs and calculations use float64. A course has F successive fractions. `case` is a dictionary with the following static entries, available at both stages. The supplied dimensions, schedules and limits govern that course.

| Key | Meaning |
|---|---|
| `shape` | Tuple (b,h,w) of fields, rows and columns, each at least 2. n = b h w ≤ 400 beamlets. |
| `region` | Integer vector (m,), m ≤ 2000. Disjoint material voxels labeled 0 for target, 1 and 2 for organs at risk, 3 for remaining tissue. All occur. |
| `xyz` | Array (m,3) of nominal voxel centers in mm in a target-centered right-handed frame, in lateral, anterior, superior order. |
| `cc` | Positive vector (m,) of represented volumes in cubic centimeters. |
| `fractions`, `rx` | Integer F from 2 to 8 and positive course prescription R in Gy. Define u = R/F. |
| `cap` | Positive upper bound on each commanded intensity in machine fluence units. |
| `windows` | Positive (F,b) array of commissioned row sweep limits in fluence units divided by u. Known for the entire course. |
| `max_gy` | Positive vector (4,) of course voxel dose limits in Gy, indexed by region. |
| `mean_gy` | Positive vector (2,) of course mean dose limits in Gy, for organs 1 and 2 in order. |
| `ab`, `hot` | Positive vectors (2,) of organ α/β in Gy and dimensionless hot-volume limits, in the same order. |
| `rank`, `threshold_perc` | Integer r from 1 to 12 with r < min(m,n), and positive threshold as a percentage of the maximum full coefficient. |

Column index (j h + i) w + l denotes field j, row i downwards and column l to the right. All reshaping uses C order. There are no edges across fields, wraparound or implicit voxel grid. The same material rows persist through all fractions.

## Required interfaces

1. `engine.factors.calibrate(case, S, H, W, residual)` returns the triple `(data, left, right)`. The fixed `split` supplies a sorted SciPy CSR matrix S of shape (m,n), without duplicates or explicit zeros, containing the entries of the full nonnegative influence A strictly above the threshold. H and W have shapes (m,r) and (r,n). The dense residual is A − S − H W. A maps registered fluence to Gy. Every course has nonempty support.

   Return nonnegative `data` of shape (S.nnz,) in the original CSR storage order, and possibly signed `left` and `right` with the shapes of H and W respectively. Absolute values must be ≤ 10000. The verifier replaces only CSR values and the two factor arrays. Original row pointers and column indices stay fixed even when a replacement is zero. Denote the resulting arrays again by S, H and W and their combined influence by B = S + H W. Individual entries of B may be signed. This model is fixed for the course.
2. `engine.optimization.Optimization(case).plan(S, H, W)` receives that replacement model. Read the current dictionary from `self.case`. Return a vector x of shape (n,) in machine fluence units for the current fraction only. The optional `create_problem` helper represents a nominal single fraction with course limits divided by F and optional reserve in course Gy. It appends to the instance. Its weights are free choices. Only the checks below determine acceptance.

Arguments are positional. Each returned array must convert via NumPy to the specified shape and a real integer or floating dtype with finite entries after float64 conversion. No boolean, object or complex arrays.

## Live delivery and feedback

The planner also receives the following entries. Calibration receives none of these.

* `step` is the current integer t from 0 to F−1. Calls within one course are chronological. Each returned command is committed before the next observation. No subsequent command can replace it.
* `transfer` is the current nonnegative (n,n) array T. It includes field output changes and registration in the field plane. Each field block redistributes a column to at most four cells of the same field and preserves its sum up to a common field gain in [0.7,1.2]. T is authoritative, including boundary handling. No future transfer is available.
* Define registered intensity z = T x, normalized full dose d = A z / u and normalized predicted dose e = (S z + H (W z)) / u. The verifier assigns z and W z to the fixed lifted expression. There is no additional rescaling, clipping or interpolation. A subscript t identifies the fraction.
* `delivered` and `predicted` are vectors (m,) equal to the sums of d and e respectively over fractions **strictly before** t. `squares` and `predicted_squares` are the corresponding sums of elementwise squares. All four start at zero. Histories are in normalized units. Full dose feedback comes only from completed deliveries.

## Mandatory physical checks

* Every fraction must have 0 ≤ x ≤ cap elementwise and at least one positive element. The comparison uses the returned float64 values in machine units, including at the exact cap. No tolerance applies. The cap and row checks are on commanded fluence before T.
* Let q = x/u. In each row of field j, write q₀,…,q_{w−1} for its entries and set q₋₁ = 0. The sum over l = 0,…,w−1 of max(q_l − q_{l−1}, 0) must be ≤ windows[t,j] + 10⁻⁷. Rows sweep concurrently. There is no terminal charge or inter-row carry.
* Every voxel in every fraction must have e ≥ −10⁻⁷. Apply all of the following upper bounds separately with y = d and y = e. Each permits an additive 10⁻⁷ in normalized units. Each y_t must be ≤ 1.28 elementwise. Define Y = (Σ_t y_t)/F. In region k every Y must be ≤ max_gy[k]/R. In organ k = 1,2 the cc-weighted mean of Y must be ≤ mean_gy[k−1]/R.
* For each of those organs let a = ab[k−1]. For both dose paths the voxel's normalized biological exposure is L = Σ_t y_t (a + u y_t) / (F (a + u)). This uses a quadratic fraction-size term with complete repair between fractions. Order organ voxels by decreasing L. Take exactly 10% of the organ's total cc, splitting the last voxel's represented volume as needed. The mean of L over this volume, weighted by included cc, must be ≤ hot[k−1] + 10⁻⁷. Ties give the same value.
* For full course dose D = (Σ_t d_t)/F require D ≥ 0.90 at every target voxel and D ≥ 0.95 at ≥ 95% of the target voxel **count**. Comparisons are inclusive without interpolation or tolerance.

## Measurements

Norms are square roots of sums of squared entries. Means are arithmetic and unweighted unless indicated. Write E = A − B.

The (n,4b) matrix P contains four profiles per field supported only on that field. With y = 2i/(h−1) − 1 and s = 2l/(w−1) − 1, the profiles are 1, exp(−1.8(s²+y²)), s, y in that order. Normalize each column separately to Euclidean length one.

The (m,16) matrix G contains four columns per region in label order. Let v equal cc in that region and zero elsewhere. Let p be the centroid of xyz weighted by v. Use v and, for each axis l in order, v multiplied elementwise by (xyz[:,l] − p[l]). Normalize columns separately to Euclidean length one. Each region has nonzero spread along each axis. Neither bank is orthogonalized.

The (n,Fb) matrix Z has column t b + j equal to z_t / u on field j and zero elsewhere. Dose errors for different deliveries or fields do not cancel in its norm. All denominators below are positive for nonempty valid deliveries. A zero full dose fails. If the delivery denominator vanishes, its course ratio and the pooled Delivery value are omitted and reward is zero.

Define C as the mean of (D−1)² over target voxels. Let V be the mean over fractions of the within-target population variance of d_t. Let J be the mean of (d_t−1)² over all fraction and target voxel pairs. M(k) is the mean of d_t² over all fraction and region-k voxel pairs. X and Yg are the mean squared horizontal and vertical first differences respectively of q over all fractions and all adjacent pairs within fields. Each direction has its own denominator. Count each pair once with no boundary padding.

## Binary grading

There are twelve equally weighted courses in six regimes with two courses each. For every measurement the pooled value is the mean of the twelve course values **after** any square root. In each regime the worse of its two courses must also satisfy the individual ceiling. Equivalently the maximum across all twelve must meet that ceiling. Both columns apply simultaneously without rounding or added tolerances.

| Measurement | Course value | Pooled ≤ | Each regime maximum ≤ |
|---|---|---:|---:|
| Kernel | ‖E‖ / ‖A‖ | 0.0163 | 0.0193 |
| Fields | ‖E P‖ / ‖A P‖ | 0.00208 | 0.0025 |
| Sensitivity | ‖Eᵀ G‖ / ‖Aᵀ G‖ | 0.00084 | 0.001155 |
| Delivery | ‖E Z‖ / ‖A Z‖ | 0.00074 | 0.00092 |
| Target | √(C + 0.05 V + 0.002 J) | 0.0134 | 0.0181 |
| Burden | √(0.40 M(1) + 0.32 M(2) + 0.28 M(3) + 2(0.6 X + 0.4 Yg)) | 0.548 | 0.555 |

All requirements must pass for reward 1.0. Any failure earns 0.0. The public smoke checks import and output structure only. All physical limits are synthetic benchmark specifications.
