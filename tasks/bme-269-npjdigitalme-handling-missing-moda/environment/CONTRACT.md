# Paired transfer audit for a frozen survival service

## Scope

The inputs are compact, dimensionless descriptor vectors at treatment start in synthetic unresectable stage II–III lung cancer cohorts. Clinical indices summarize physiological reserve, comorbidities and disease extent. Planning CT indices capture macroscopic burden and texture. Biopsy slide indices summarize microscopic phenotype. Each stream has its own 16 continuous coordinates, standardized in a central measurement system. These correlated summaries have no pixel grid or discrete coding. Equal column numbers in different streams have no correspondence. Larger values on average indicate more adverse profiles, but individual channel responses vary.

For a given center, central and local measurements describe the same biology. The local pipeline can introduce channel biases, correlated shifts within a specimen, moderate measurement noise and large errors in individual readings. Acquisition conditions and the case mix can change between and within batches. The paired panel samples the same instrument family as the patients but need not match the frequency or strength of artifacts. Both paired and patient measurements can suffer local errors. A patient's unobserved central descriptors exist only for audit. There are no patient matches to the panel. Biological factors can drive several streams and also affect what gets recorded. Missingness is potentially informative. The clinical stream is always represented. Whole imaging streams can be absent.

## Two entry points

Edit `survival.py`. Local Python helper modules are allowed. The evaluator imports the functions directly. It does not execute command-line entry points. All array inputs are separately allocated, C-contiguous NumPy float64 arrays. Treat them as read-only. Use only the given arguments and fixed public code for each call. Keep no information across calls. Outputs must be deterministic. No files containing answers, network, external data, device acceleration, verifier access or changes to the frozen model are allowed. Imports and execution must fit the 600 s verifier budget on two CPU cores and stay below 3 GiB total. The evaluator supplies its own copy of the original input to the audit. A changed `backbone.py` fails its integrity check.

### Measurement transfer

`restore(central, local, x) -> y` is called independently for each stream. Both panel arrays have shape (512,16), are complete, and align exactly by row and channel. Panel rows are independent quality-control profiles. `central` gives reference readings and `local` the corresponding site readings. `x` has shape (2560,16). The first 1024 rows are a historical cohort and the remaining 1536 are a disjoint evaluation cohort. Within either cohort all baseline measurements are available together, with no temporal meaning to row order. You may use their unlabeled joint distribution. No outcomes are available at this stage. Column and row indices start at zero. No padding, resampling, spatial transforms or temporal windows apply.

Return corrected central-scale measurements as a float64 ndarray of exactly the same shape and order as `x`. NaN means unavailable. The entire NaN mask must match exactly, including fully absent rows. Every other output must be finite in [-12,12]. Never fill gaps, remove patients, or transfer information between streams. The three results are stacked in clinical, CT, slide order on axis 1. The frozen `MultimodalSurvivalLearner.scores` in `backbone.py` maps this (patients,3,16) array to a scalar log-risk index per patient. Missing entries are excluded from interactions. An absent stream has a zero representation. Higher score means greater modeled hazard.

### Site survival calibration

`CoxLoss().calibrate(score, labels) -> (b, h)` receives only the historical fused scores (1024,) and aligned (1024,2) labels. Column 0 is 1 for observed death and 0 for right censoring. Column 1 is elapsed time from treatment start in months, rounded up to the next integer for noninteger times. Records lie in months 1 through 72 inclusive. At least one death occurs by month 12. Entry is simultaneous at month zero. There is no left truncation or competing event. Follow-up terminates at death, loss to follow-up or administrative closure, whichever comes first. Status is recorded before rounding. At a recorded month all deaths share one risk set, including everyone censored or dying that month. No interpolation between records applies.

Return a real scalar slope b in [0.25,2] and a real vector h of shape (3,) containing baseline cumulative hazards at exactly 12, 36 and 60 months. Require 0 < h[0] ≤ h[1] ≤ h[2] ≤ 20. The baseline corresponds to an uncentered index of zero. With index s, survival at horizon k is exp(−h[k] exp(b s)). All curves must be finite, nonincreasing and within [0,1]. No per-patient cutoffs or thresholded predictions are used.

## Audit reference

The audit replays the identical missingness pattern using ideal central measurements of the same historical and evaluation subjects. Let r be the resulting frozen index and s your corresponding index. Let E be the set of historical death rows and t their recorded follow-up clock, defined for censored rows as well. The reference slope B minimizes the supplied partial likelihood loss on the central historical indices over [0.25,2]. Explicitly its objective is the mean over i in E of

    log(sum over historical j with t[j] >= t[i] of exp(B r[j])) − B r[i].

Select the smaller minimizer in a tie. The reference cumulative hazard H[k] is the sum, over i in E with t[i] at or before horizon k, of the reciprocal of that same risk-set sum at B. The labels are shared. There are no held-out outcome labels to predict directly. The target is agreement with this paired central service, including the effects of calibration error. The central measurements, B and H are withheld.

## Five lower-is-better errors

All means are arithmetic. For evaluation patient i, define e[i,k] as survival using (s,b,h) minus survival using (r,B,H). Positive values underestimate mortality. Brackets with subscript + denote max(value,0).

1. **Transfer** is mean absolute descriptor error over all observed cells of the stacked historical and evaluation arrays together. Pool individual cells, without equalizing streams.
2. **Early** is mean |e| + [e]₊ over all evaluation patients and the 12 and 36 month horizons, averaging the entire expression. It penalizes missed early mortality twice.
3. **Late** is mean |e| + [−e]₊ over all evaluation patients and the 36 and 60 month horizons, averaging the entire expression. It penalizes late overestimation of mortality twice.
4. **Order** measures disagreement on censor-comparable historical pairs. Include exactly ordered pairs (i,j) with i in E and t[i] < t[j], regardless of j's status. Average the squared error (0.5 × (sign(s[i]−s[j]) − sign(r[i]−r[j])))². A zero difference has sign zero, with no tolerance. Equal follow-up times are excluded.
5. **Withdrawal** measures loss of prognostic signal after a stream disappears. For each stream m, take evaluation patients with at least one observed coordinate in m and one elsewhere. Remove the entire stream after correction on both sides. Recompute the indices s⁻ and r⁻ with that branch absent, leaving all other inputs and calibration fixed. Compute the mean of |b(s−s⁻) − B(r−r⁻)| for those patients. Average the three stream means equally.

The evaluation guarantees nonempty averaging sets. There are 12 hidden regimes with three independent center draws each. Each draw has its own panel, patients, labels and calibration. For each regime take the unweighted mean of the three draw errors on each axis. For Order take the square root of this regime mean to report RMS disagreement. The other four axes retain the original units. Pooled results average the 12 regime vectors equally. The second lock applies to the coordinatewise maximum over regime results. No rounding before comparisons.

| Error | Pooled ≤ | Every regime ≤ |
|---|---:|---:|
| Transfer | 0.08300 | 0.09300 |
| Early | 0.01945 | 0.02700 |
| Late | 0.02245 | 0.02845 |
| Order | 0.18300 | 0.21500 |
| Withdrawal | 0.03630 | 0.04780 |

Reward is 1.0 only if every pooled limit, every regime limit and all interface, integrity and safety constraints hold. A violation or execution failure gives 0.0. The public smoke check uses smaller arrays and tests the interface only.
