# Paired laboratory reconstruction

## Integration

Implement `LabModel.reconstruct(self, batch)` and `LabModel.simulate(self, batch, edits)` between the two extension markers in `model.py`. Preserve both marker lines exactly once, every byte outside them and all of `panel.npz`. These bytes are verified. You may put imports and additional methods inside the region and add local Python modules in `/workspace`. The verifier imports `model` from there and uses one instance from `load_model()` throughout the study. No command-line submission is needed.

Use this frozen CPU instance in float64 evaluation mode with gradients disabled on parameters. Each simulation must use its `inference_edit` for every predicted visit. A hook on its rate activation must observe at least N times T rows during each simulation. Both branches are independently replayed. Leave the model, hooks and all inputs intact. Use only released data and the supplied model. Do not read verifier files, infer hidden randomness from generator details, communicate with other processes or alter library or verifier behavior.

Work offline with two CPUs, no GPU, at most 3 GiB (3072 MiB) working memory and 600 seconds for the entire verification. Peak worker RSS is checked. Numerical libraries start with two threads. Functions must be deterministic. The verifier repeats a small two-visit release on the same instance and compares all four outputs with absolute tolerance 1e−10. The public smoke check only tests the interface.

## Release clock and immutable decisions

There are ten scored cohorts of N = 144 patients each. Patient indices (0,1), (2,3), … are paired on a two-port instrument. Pairs are independent. Each cohort starts a new study. Retain no patient information between studies.

* The verifier calls `reconstruct` once per release with the complete prefix available at that instant. Each of three successive releases adds four visits, twenty assay rows per patient and forty-eight calibration coordinates per pair. Thus (T,M,K) is (4,20,48), (8,40,96), then (12,60,144). All measurements in one release are simultaneous for reporting purposes.
* No later data are available until return. The verifier copies the last four visits of your edit estimates and the last forty-eight calibration coordinates of each patient at each return. These decisions are final. Earlier parts of later estimates may differ and still must have valid shapes, types and ranges. They cannot revise committed values.
* The verifier concatenates the three committed blocks in order into v and s. It calls `simulate` on the final batch with v and again with keep × v. Both paths start from the original history and continue across release boundaries. The true patient trajectory evolves independently of the estimates.
* Smaller interface and replay probes can use a single complete release with even N from 2 through 8, T from 2 through 4, M from 4 through 20 and K divisible by four from 4 through 48. All returned entries count as committed in such a release. Probes carry no statistical error limits.

## Layout

Each field of `batch` is a NumPy array with **leading dimension N** in addition to the shapes below. All indices start at zero. Calendar and channel are int64. All other fields are float64. No padding is used.

| Field | Per-patient shape | Meaning |
|---|---|---|
| history | (6,8) | Six completed draws in order. NaN is missing. Last draw complete. |
| calendar | (6+T,4) | History then destination times in strictly increasing order. UTC year, month 1–12, day 1–31, hour 0–23 with zero minutes and seconds. |
| condition | (T,4) | Signed context features at destination draws. |
| keep | (T,3) | Binary retention mask for the alternate branch. |
| factor | (3T,3T) | Lower triangular Gaussian covariance factor for log edits. |
| mix | (M,T) | Nonnegative fractions of visits in a pooled sample, row sums one. |
| channel | (M,) | Measured lab 0–7, equal at paired ports for each row. |
| retain | (M,) | Fraction of chamber fluid left from the last use of that channel. |
| exchange | (M,) | Fraction exchanged between matched outputs. Equal at paired ports. |
| bias | (M,K) | Signed calibration coefficients at unit ratio. |
| slope | (M,K) | Change in these coefficients per unit log ratio. |
| sigma | (M,) | Positive analytical standard deviations in natural log units. |
| log_reading | (M,) | Observed log ratios after calibration and noise. |

Rows already released are unchanged. Old mix rows and old bias and slope rows acquire only trailing zeros as their column counts grow. Old covariance factors remain the leading principal block.

All eight lab values in history, network inputs and simulated outputs are dimensionless ratios to the following fixed scales in column order.

| Index | Lab | Scale |
|---|---|---|
| 0 | Glucose | 120 mg/dL |
| 1 | White blood cells | 8 × 10⁹/L |
| 2 | Lactate | 1.6 mmol/L |
| 3 | Creatinine | 1 mg/dL |
| 4 | Sodium | 139 mmol/L |
| 5 | Potassium | 4.1 mmol/L |
| 6 | Bicarbonate | 24 mmol/L |
| 7 | Blood urea nitrogen | 16 mg/dL |

These scales are for simulation only. All logs are natural. Do not round any intermediate visit to assay precision.

## Forward definition

For future index t the destination is calendar row 6+t. Its input is precisely the six preceding rows t through t+5 in the concatenation of history and that branch's generated draws. A long clock gap has no intermediate rows. Conditions apply at the destination only. The history is never revised, including missing entries.

The canonical unedited panel is the first return value of the fixed `inference_edit` with these arguments.

* `edit` is an all-NaN array of shape (N,8) in this call. The network's native override argument denotes absolute rates.
* `x` has shape (N,6,8) with every missing entry represented by zero. `x_mask` is Boolean with true exactly at those entries. The encoder sees the zero-filled values. The decoder anchor is the per-channel mean excluding missing entries over this window as implemented in the supplied model.
* `dates` and `next_date` are dictionaries with keys `year`, `month`, `day`, `time` in calendar column order. Each holds int64 tensors shaped (N,6) and (N,1) respectively. The model's internal position indexing is authoritative.
* `next_condition` is the (N,4) row for t. `src_mask` is True. Device is CPU. All floating arguments are torch.float64.

The requested `edits` are **relative** log changes to the model's own rates. For channels 0–2 the resulting panel entry equals the unedited entry times exp(edits[t,j]). For 3–7 it equals the unedited entry. Only these newly generated panels enter later windows. A zero edit leaves the current rate unchanged without suppressing propagation from prior edits. No clipping or replacement of model outputs is part of the simulator.

Write Y(u) for this T by 8 trajectory under edits u. The alternate branch is Y(keep × u), with elementwise multiplication. Both start from the same original history with identical times and conditions. Neither sees measurements or generated rows from the other branch.

## Observation law

Conditional on the design, each patient's true edit array U is centered Gaussian with covariance factor times its transpose. The flattened index is 3t+j for visit t and channel j. Innovations are independent between patients. All true study paths meet the output envelopes below. Only the original branch Y = Y(U) produces samples.

Let i denote a patient and p its paired neighbor. Assay row m is a physical processing index, starting at zero and continuing across releases. Index c = channel[i,m] is common to both lanes. Let H[i,c] be the concentration ratio in that lane's chamber for lab c. Every chamber starts at one before the first row of the study. For each matched row the definitions are

```
F[i,m] = sum_t mix[i,m,t] * Y[i,t,c]
H_new[i,c] = retain[i,m] * H[i,c] + (1 - retain[i,m]) * F[i,m]
R[i,m] = (1 - exchange[i,m]) * H_new[i,c] + exchange[i,m] * H_new[p,c]
L[i,m] = log(R[i,m])
```

Both outlets use the two **updated** concentrations. The two equal-volume outputs conserve their sum. H becomes H_new only for c. Other chambers persist unchanged. Port exchange is downstream and never affects the stored fluid. Neither a time gap nor a release resets any chamber.

A pair shares one true length-K calibration vector S. Consecutive nonoverlapping groups of four coordinates, starting at index zero, are balanced bridges. Each quartet independently takes one of the six equally probable permutations of (+1,+1,−1,−1). States are independent of U. Each coordinate remains fixed wherever it contributes, even on later releases. Define

```
D[i,m,k] = bias[i,m,k] + L[i,m] * slope[i,m,k]
O[i,m] = sum_k D[i,m,k] * S[k]
log_reading[i,m] = L[i,m] + O[i,m] + noise[i,m]
```

Noise terms are independent zero-mean Gaussians with standard deviations sigma, independent of edits and bridges. All logs are natural. Neither calibration nor noise feeds back into the chambers or the patient.

## Study instrument

The following specifications describe scored inputs. All designs and standard deviations needed to interpret a reading are supplied. Times, contexts, withholding schedules, missingness and assay settings can change across the study.

* Visits are 1–48 hours apart. Historical ratios are in [0.61,1.62] when measured. Each edit channel follows a correlated Gaussian process. Initial standard deviations are 0.070–0.081. Each later visit has a common persistence coefficient in [0.60,0.76] multiplying that patient's preceding three edits, plus a fresh Gaussian innovation with common standard deviation in [0.070,0.081] times the square root of one minus squared persistence. Innovation correlations have magnitudes 0.39, 0.53 and 0.23 for pairs (0,1), (0,2) and (1,2). Both correlations involving channel 1 may reverse sign together. The supplied factor is authoritative.
* Each visit contributes five consecutive assay rows, one each for labs 0,1,2, another on 0–2 and one on 3–7. Each pool takes 46–78% from this visit and the rest from one visit zero to four positions back, including possible reuse of the same visit. Retention ranges from 0.08 to 0.42 and exchange from 0.07 to 0.315. Analytical noise scales are 0.004–0.010.
* A release adds 12 bridges per pair. Ten have nominal response 0.022 and two have 0.0045. For each new coordinate, five distinct positions among the 40 new port readings have a signed bias of magnitude 0.76–1.24 times nominal and a signed slope of magnitude at most 1.3 times nominal. In each bank of six consecutive bridges, all nominal 0.022 bridges also share an additive signed reference response on six distinct positions on labs 3–7. This is a common six-by-four bias pattern with entries ±0.043. Contributions add even when positions coincide. After the first release each new row also has one bias coefficient of ±0.009 on a coordinate from the preceding release. All remaining coefficients are zero.

## Outputs and hard checks

* `reconstruct(batch)` returns a Python tuple of two finite NumPy float64 arrays of shapes (N,T,3) and (N,K). Edits must be in [−0.55,0.55] and estimated states in [−1,1] with 1e−10 tolerance on the latter bounds. Fractional estimates are allowed. The balance constraint describes the true states. Estimates need not be balanced or identical across a pair. Both ports are scored using their own returned rows. No tie breaking is required.
* `simulate(batch, edits)` returns only future draws, a finite NumPy float64 array of shape (N,T,8). All entries must lie in [0.20,4.00] and agree within absolute error 1e−7 per entry with independent replay of the supplied edits.
* A failed hard check, incomplete output or execution failure yields zero for the entire study.

## Scoring

Let A = Y(keep × U). Let P and Q denote the submitted original and alternate simulations from the committed estimates. Each cohort score is the square root of the arithmetic mean of squared entries of the indicated error array. Every patient, indicated time and indicated channel or assay counts equally. Differences include the two boundaries between releases, with no leading difference, wraparound or division by elapsed time. Contrast includes all eight channels, including entries before divergence. Calibration uses D evaluated at the **true** physical concentrations and the committed s, including coordinates from prior releases.

| Error array | Pooled maximum | Standard cohort maximum | High carryover cohort maximum |
|---|---:|---:|---:|
| First differences of v−U across visits, later minus earlier, all three channels | 0.02770 | 0.02790 | 0.02955 |
| log(P/Y) on channels 0–2 | 0.01860 | 0.01875 | 0.01990 |
| log(P/Y) on channels 3–7 | 0.00150 | 0.00153 | 0.00164 |
| log(P/Q) − log(Y/A) | 0.00860 | 0.00880 | 0.00922 |
| sum over k of D[i,m,k] × s[i,k], minus O[i,m] | 0.00408 | 0.00418 | 0.00418 |

A cohort is high carryover if any retain value exceeds 0.30 or any exchange value exceeds 0.23. Otherwise it is standard. When the arithmetic mean of all keep entries in a cohort is below 0.45, its contrast maximum is 0.00932 in either class. The pooled column always applies unchanged.

Each pooled score is the root mean square of the ten cohort scores for that metric. Limits are inclusive with no rounding. Reward is 1.0 exactly when all hard checks and all five pooled and fifty cohort inequalities hold. Otherwise reward is 0.0. Evaluation may stop early after a hard failure or a score over five times its cohort limit.
