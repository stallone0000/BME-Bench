# Laboratory trajectory reconstruction

## Integration and execution

Implement `LabModel.reconstruct(self, batch)` and `LabModel.simulate(self, batch, edits)` between the two extension markers in `model.py`. Keep the marker lines, every byte outside them and `panel.npz` intact. The verifier checks these bytes. You can put imports and additional methods in the region and add local Python modules in `/workspace`. The verifier imports `model` from there, calls `load_model()` once, and invokes the two methods directly. There is no command-line entry point to submit.

Use the supplied frozen CPU network in double precision and evaluation mode. The simulator must use this instance's `inference_edit` for every predicted visit. The verifier observes the number of rows through its rate activation during each simulation and requires at least one per patient per predicted visit. It also independently recomputes both trajectories. Leave the network, inputs and hooks intact. Do not access verifier files, infer hidden randomness from the generator, patch library behavior or communicate across processes. Use only the supplied measurements and model. Each patient is an independent retrospective inference problem. All its assays are available at once. Simulation itself is causal.

Work offline with two CPUs, no GPU, at most 3 GiB total working memory and a 600 s whole-verification timeout. The process starts with one thread per numerical library. The same model handles successive cohorts. Do not carry patient information between them. Use deterministic computations. The single small smoke check tests the interface only.

## Data layout

`batch` is a dictionary of NumPy arrays. Every shape below has an additional leading patient dimension N. Arrays are float64 except the two integer fields (int64). All indices start at zero. T counts future draws, M counts scalar assays and K counts uncertain calibration sources. Infer dimensions from the input. The graded study has 12 equally sized cohorts with N up to 96, T up to 18, M up to 96 and K up to 90. T is at least two. There is no sequence padding.

| Field | Per-patient shape | Meaning |
|---|---|---|
| history | (6,8) | Six completed draws, oldest first. NaN means unmeasured. The last draw is complete. |
| calendar | (6+T,4) | Calendar for history followed by all requested draws in strictly increasing order. Integer UTC year, month 1–12, day 1–31, hour 0–23. Minutes and seconds are zero. |
| condition | (T,4) | Dimensionless, signed context features at each destination draw. |
| keep | (T,3) | Binary retention mask for the second simulation. |
| factor | (3T,3T) | Factor of the prior covariance of the hidden log edits. |
| mix | (M,T) | Nonnegative aliquot fractions, each row summing to one. |
| channel | (M,) | Lab index 0–7 of each assay. |
| bias | (M,K) | Signed log response to the high state of each calibration source. A zero means no contribution. |
| sigma | (M,) | Positive standard deviation of independent analytical noise in natural log units. |
| log_reading | (M,) | Measured natural log of a dimensionless concentration ratio, including calibration and noise. |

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

These are simulation scales, not clinical targets. All logs are natural. Do not round any intermediate visit to assay precision.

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

Conditional on the supplied design, the hidden edit field U is centered Gaussian. Its covariance is factor times its transpose, with flattening index 3t+j for visit t and editable channel j. Calibration source states S are independent equiprobable −1 or +1, independent of U. A source has the same state across all its nonzero rows. Several sources can affect one reading. The log offset O is the matrix product bias times S.

For assay m its noiseless ratio is the sum over all future draws t of mix[m,t] times Y(U)[t,channel[m]]. The reading is the log of that sum plus O[m] plus independent centered Gaussian noise of standard deviation sigma[m]. Noise is independent of U and S. Mixing happens in concentration space before the log. Assay rows need no sorting. They can observe overlapping sets of visits and their order has no time semantics. There are no assays from the alternate branch. The provided factor, response and uncertainty arrays are specific to each patient.

## Output and hard checks

* `reconstruct(batch)` returns a Python tuple `(v,s)` of finite NumPy float64 arrays shaped (N,T,3) and (N,K). Submit log edits in [−0.55,0.55] and estimated source states in [−1,1] with 1e−10 tolerance on the latter bounds. Fractional state estimates are allowed. There is no required tie breaking.
* `simulate(batch, edits)` returns a finite NumPy float64 array shaped (N,T,8) containing only the future draws. The verifier calls it with v and with keep × v. Every entry must be in [0.20,4.00] and agree with independent replay to absolute error at most 1e−7 per entry. These limits are simulator validity checks.
* A failed hard check, incomplete output or execution failure yields zero for the entire study.

## Scoring

Let Y and A be the true original and alternate trajectories. Let P and Q be the corresponding submitted simulations. Each score is the square root of the arithmetic mean of squared entries of its error array, including every patient and every indicated time and channel with equal weight. The contrast includes zero entries before branch divergence. No observed or missing channel is excluded. The difference score has T−1 increments, with no leading or wraparound difference. It is per visit, without division by elapsed hours.

| Error array | Pooled maximum | Maximum in each cohort |
|---|---:|---:|
| First differences of v−U along time, later minus earlier, all three channels | 0.0352 | 0.0398 |
| log(P/Y) on channels 0–2 | 0.0240 | 0.0272 |
| log(P/Y) on channels 3–7 | 0.00216 | 0.00255 |
| log(P/Q) − log(Y/A) on all eight channels | 0.0114 | 0.01295 |
| bias times s minus O, all M assays | 0.00755 | 0.00965 |

Pooling uses the root mean square of the twelve cohort scores for each column of errors. Reward is 1.0 exactly when all hard checks and all five pooled and sixty cohort inequalities hold. Limits are inclusive with no rounding. Otherwise reward is 0.0.
