# Cardiac study interface

## Scope and order

Each block is an independent paired calibration set (320 subjects), a query set (512 other subjects), and a gallery containing exactly one echo study per query in a hidden permutation. There are 12 regimes with two independent blocks per regime. No identities recur across blocks. A single Python process handles the blocks. Treat them independently, with no carryover, external data or hidden file access. All computations are offline within a call. Entire batches, including future samples within each beat, are available. Only the specified arrays may be used. No external entry point is called.

Edit the body of `EchoViewAggregator.project(self, views, pad)` and the body of `processing.encode(cal, rr, study, query, query_rr)`. Keep their signatures. You may append helpers to those files or add imported local Python modules. Preserve all supplied imports, other definitions and initialization, including the normalization and attention operations. The verifier checks the fixed code. Do not change the worker, pipeline or layers, monkey-patch the runtime, read ahead, write to stdout, mutate inputs or exchange state between calls. All returns are finite NumPy float32 or float64 arrays. The system casts outputs to float64 for scoring.

1. The worker calls `project` on calibration studies. Masked attention pools your tokens to supply `study`.
2. It calls `encode` on the calibration ECGs, their RR intervals, their paired pooled volumes and the query ECGs and intervals. Return a (512,2) array in query order. Each row is EDV and ESV in mL, the left ventricular cavity volumes at end diastole and end systole.
3. Only after receiving those predictions does the verifier supply gallery observations to `project`. The same projection must apply to either set. The verifier pools both sets independently from your tokens.

The smoke example uses smaller batch counts. No signal quality or score is implied by that example.

## Electrical observations

For B subjects, ECG arrays have shape (B,12,5,192) with leads I, II, III, aVR, aVL, aVF, V1 through V6 in that order. Each of five clips is a separately extracted beat window, with simultaneous leads. Clip order has no timing significance. Sample j, zero based, is at (j−56)/250 seconds relative to a noisy ventricular fiducial, from −224 through +540 ms inclusive. RR arrays are float64 (B,5) in seconds for the preceding cycle of each clip, in [0.76,1.23]. No time padding, circular wrap or inter-clip continuity is implied. There is no phase correspondence with echo clips.

The worker uses the supplied normalization on float32 mV recordings, independently per subject. Within each of the three consecutive lead groups of sizes 3, 3 and 6, subtract the joint mean and divide by the square root of the joint population variance plus 1e−12 over leads, clips and time. The arrays passed to you are dimensionless float32. An absent electrode was electrically flat before normalization. There is no separate lead mask.

These are synthetic multilead projections with distinct atrial, depolarization and repolarization components. The phantom population has repeatable statistical associations between ventricular electrical morphology, timing and pump geometry. Those associations are deliberately stronger than can be assumed in patients. Rate, heart axis, gain, interval variability, premature complexes, lead loss, motion, noise, repolarization polarity and cohort mix can change between acquisitions. The fiducial can be displaced by up to 30 ms from the nominal central ventricular deflection. Calibration gives the only paired evidence for the transfer. No clinical diagnosis is implied.

## Mechanical observations

`views` is float64 (B,10,6). `pad` is bool (B,10), true for missing slots. Missing rows contain six zeros and have no physical meaning. Each study contains five to ten unordered valid slots. Columns in order are

| Index | Meaning |
|---|---|
| 0 | Long-axis plane azimuth in radians, [0,π), measured in a common transverse frame within the study. Planes differing by π coincide. The unknown principal axis can rotate between subjects. |
| 1 | Dimensionless image quality in [0,1]. Higher is generally better. |
| 2, 3 | End-diastolic long-axis apex-to-base length in mm and cavity section area in mm² |
| 4, 5 | End-systolic length and area in the same plane and units |

The reference cavity at either phase is a triaxial ellipsoid. Nominal central sections contain the long axis. Lengths are full diameters. Measured positive lengths and areas can reflect foreshortening, contour errors, or correlated bias at both phases. View coverage and quality can shift. The reference volumes always describe the full uncorrupted cavity. `study` is float64 (320,2), ordered like `cal` and containing pooled estimates in mL.

Return (B,10,3) in original slot order. Each valid token contains a dimensionless logit in [−30,30] and two contextual volume contributions in [−500,500] mL in EDV, ESV order. Context can include other slots of that study. Return exactly three zeros in padded slots. The fixed attention gives each valid slot weight exp(logit) divided by the sum of exp(logit) over valid slots of that study. Its two volume outputs are the weighted means of the corresponding contributions. Padded slots receive zero weight.

Every pooled pair and every ECG output (D,S) must meet all these inclusive physical limits in mL. D is in [40,300], S in [5,255], and 0.1D ≤ S ≤ 0.9D. Checks apply to unrounded float64 values with no extra tolerance.

## Verification

For any volume pair the phenotype vector is h = (D,S,D−S,100(1−S/D)). Its third component is stroke volume in mL, its fourth ejection fraction in percent. For alignment and retrieval use the unit L2 normalization of the five-vector formed by appending a constant 3 to (h−c)/s, with elementwise division, c = (145,70,75,53) and s = (32,26,20,11).

The following six lower-is-better scores are computed within each block.

* **Echo** is the mean absolute error in mL against the latent EDV and ESV, averaged equally over both coordinates and subjects within each set. Average the calibration and gallery results with equal weight.
* **EDV**, **EF** and **SV** are three separate mean absolute errors of query ECG phenotypes against their latent values, in mL, percentage points and mL respectively.
* **Alignment** uses a 512 by 512 matrix L of unit ECG versus unit pooled gallery dot products divided by 0.003. Reorder columns into true pair order for this score. Average log(sum over j of exp(Lij)) − Lii over rows i. Repeat on the transpose and take the arithmetic mean of both directions. Logs are natural.
* **Retrieval** selects the gallery row with greatest unit dot product for each ECG, breaking exact ties by lowest original zero-based gallery index. The paired study is eligible. For each selection compare the true h of the query to the true h of the selected subject. Divide the four absolute differences by s and average over all coordinates and queries.

Average the two block scores within each regime, then average regimes equally for pooled scores. Both columns of limits apply independently to every metric. A violation of any limit, physical invariant, required interface or fixed code check yields zero. All comparisons use full precision and accept equality.

| Score | Pooled maximum | Maximum per regime |
|---|---:|---:|
| Echo | 1.86 | 2.48 |
| EDV | 3.55 | 4.22 |
| EF | 1.26 | 1.47 |
| SV | 2.78 | 3.56 |
| Alignment | 4.00 | 4.70 |
| Retrieval | 0.129 | 0.154 |

Budget for the full verification including generation and all 24 blocks is 540 seconds inside a 600-second verifier. Use CPU only, at most two threads and at most 3 GiB total resident memory including the harness. There is no speed bonus. The worker starts with NumPy and tensor random seeds set to zero. Any additional randomness must be deterministic.
