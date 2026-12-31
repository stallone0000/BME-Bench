# Clinical chart reconciliation contract

## Deployment boundary

Complete both methods called in `run.repair` in the workspace. The evaluator uses the original runner with the workspace modules. It loads the decoder once and calls the methods in order for each site. Only the bodies of these two methods, their imports and new helpers are editable.

* `UnifiedSeqEHRDataset.reconcile(self, panel)` receives a dictionary of NumPy arrays for one site. Its return type is your choice.
* `GPT.scenarios(self, panel, evidence)` receives the same panel and that result. Return two NumPy arrays `first, mass` in that order. The GPT instance has frozen parameters.

Both stages must participate. Do not replace the entry point, change the visit operators, parameters or data, or use other sites, evaluation files, process state or external data as evidence. No patient occurs twice. You may use the entire history through the last visit, including later evidence when dating an earlier event. The site can share calibration information. Nothing after the last visit is observed. Inference must be deterministic, offline and CPU-only. Use at most two threads and 3 GiB total memory. The verifier timeout is 600 seconds for all 12 sites together.

## Reference record and observations

All indices in arrays and channel descriptions start at zero. The visit **numbers** in the output start at one. There are N patients, T follow-up visits and three chronic chart flags in fixed order, relating to glycemic, renal and cardiac disease. These are stylized administrative phenotypes. Each patient has a known clear visit at elapsed day 0. Each flag can first appear at one follow-up visit and remains on the adjudicated problem list thereafter. The first documentation date is the visit date, regardless of when the underlying process began. A transient perturbation alone does not add a chronic flag. The baseline and all follow-up visits are free of the three downstream complications. There is no censoring inside the supplied visit window.

Each hidden site has N = 5120 and T = 9. The interface also accepts smaller smoke panels. All integer fields are int64 and all real fields float64. An empty shape means a zero-dimensional array. Only lab readings can be nonfinite.

| Field | Shape | Meaning |
|---|---|---|
| day | N,T | Strictly increasing elapsed days, each gap 16–60 days including from baseline. Actual final day is the anchor. |
| tier | N | Baseline clinical risk tier 0, 1 or 2. |
| annual | N,3 | Individual first-documentation rates per 365 days at risk. Includes tier effects. A rate is a hazard, not an annual probability. |
| claim | N,T,3 | Binary billing indicators, including zeros. No missing entries. |
| lab | N,T,4 | Measured standardized panel in local instrument coordinates. NaN means unobserved. |
| lot | N,T | Instrument lot in 0 through L−1. The same lot applies to all four channels of the specimen. |
| reference, qc | each L,48,4 | Paired transfer standards. The former is in reference coordinates, the latter in local coordinates, paired by lot and row. |
| sigma | 4 | Typical within-lot analytical standard deviations in local units for patient panels. |
| signature | 4,4 | Reference shifts for transient profiles. Row 0 denotes quiet, rows 1–3 distinct stresses. |
| burden | T,3 | Site fractions for profiles 1–3 among newly drawn profiles by follow-up visit, including the initial draw. The balance is quiet. |
| persist | scalar | Probability that the same episode continues over 38 days. |
| copy | scalar | Probability of carrying the previous billing entry forward instead of a new assessment, per flag and follow-up after visit 1. |
| sens, fp | each 3 | Fresh billing positivity for documented flags and background false positivity without a mimic, respectively. |

The laboratory coordinates are dimensionless. In reference units each active chronic flag adds one unit on its own axis starting at its first visit. The fourth axis is a stress indicator with no chronic increment. One transient profile affects the whole visit, adding its signed signature to the reference panel. The episode can persist across adjacent visits, with constant exit hazard on the day clock. On renewal even the previous profile can be drawn again. The chronic rates are constant within person and condition, independent conditional on the supplied rates. The stress process is separate. Neither the chronic status nor the profile is observed.

Each lot has its own stable affine instrument response, including offset, scale and cross-channel interference. It applies equally to patients and standards. The latter have typical local scatter about 0.1 units. Patient measurement scatter is approximately Gaussian with independent channels conditional on the response. Both sources contain sporadic gross errors, including individual damaged standard readings. Assay absence, including whole missing panels, is independent of the chronic flags. A missing value carries no sign or zero-level implication.

A transient shift above +0.6 on a flag's reference axis can mimic its code in a fresh assessment of an undocumented condition. Its positivity is typically about seven percentage points below the supplied sensitivity. Otherwise the background false-positive rate applies to undocumented flags. Documented flags retain the given sensitivity during stress. Carry-forward is of the **observed** binary entry including zeros. There is no carry-forward into follow-up visit 1. Conditional on these effects, fresh coding and carry-forward decisions are independent across flags. These instrument and coding descriptions are information about the observation process. No patient-specific adjudications or calibration outcomes are supplied.

## Output and hard invariants

* `first` is an integer array [N,6,3]. Each entry is in 1 through T+1 inclusive. Value j marks the first active follow-up visit, with T+1 reserved for never documented in the record. A hypothesis implies absence before j and presence at and after j. No flag may be active at baseline, remit, or acquire a separate onset for a repeat.
* `mass` is a floating array [N,6] of finite values in [0,1]. Each row must sum to one within absolute error 1e−7 in float64. Weights are used as supplied. Each weight applies to an entire joint history across all visits and flags. Repeated histories and zero weights are allowed. Every slot must be valid.
* Patient order is unchanged. Scenario order has no meaning. No thresholding, rank ties or winner selection is used. A missing result, invalid shape, invalid entry, failed execution or violation of the deployment boundary fails the submission.

## Frozen visit engine

The supplied `forecast(net, panel, first)` defines the numeric score operator. It returns [N,6,2,3] for six histories, or uses the supplied scenario count. Reference evaluation uses an independent copy of the original implementation and parameters. For each history it includes day 0 and every follow-up without truncation. The tier token (2 + tier) and active codes (5,6,7) form an unordered visit set. Unused slots use 0 and are masked as keys. Historical separator 1 has position time equal to the following visit day and attention time one day earlier. Clinical tokens use their own day on both clocks. Attention includes equal attention times and earlier keys from the same patient. The final two queries replace a trailing separator and see the full history and themselves, never each other. Their times are anchor + 730 and anchor + 1825 days. No future chart event is inserted.

For each query the three scores are sigmoids of sums of logits for pairs (8,9), (10,11), (12,13), respectively. These are complication scores, distinct from the three history flags. There is no monotonicity requirement across horizons. These scores have no clinical probability interpretation. Scores are computed per history before mixing.

## Scoring

All five errors are lower-is-better. For a patient and flag let J be the hidden first visit or T+1. Let Y(j) be 1 for j ≥ J and 0 otherwise. Form P(j) by summing masses of scenarios active by j. Use j = 1,...,T for visit metrics, P(0) = 0 and P(T+1) = 1. Means below are arithmetic over all indicated entries at a site. All scored strata are nonempty.

1. **Late** is mean (1−P(j))² over all active patient, flag, visit triples.
2. **Early** is mean P(j)² over all inactive triples, including never-documented flags.
3. **Dating** is the mean over patient and flag of the sum over j = 1,...,T+1 of (P(j)−P(j−1)−1[J=j])².
4. **Repeat** measures positive supervision. For each chart the target is zero on inactive visits and max(0.1, 0.5^c) on active visits, where c counts strictly earlier active visits of that same flag in that chart. Use the mean squared difference between the mass-weighted target and the true target over all patient, flag, follow-up triples. Negatives retain unit loss weight in the engine but have zero positive target.
5. **Score** is the mean squared difference between the mass-weighted frozen scores and those of the true history over patients, both horizons and all three complication heads.

The pooled value of each error is the unweighted mean of its twelve site values. A reward of 1 requires every pooled limit and every individual site limit, inclusive, plus all invariants. Otherwise reward is 0. There is no rounding before comparison.

| Error | Pooled maximum | Maximum at each site |
|---|---:|---:|
| Late | 0.054 | 0.070 |
| Early | 0.0101 | 0.0128 |
| Dating | 0.194 | 0.231 |
| Repeat | 0.015 | 0.0181 |
| Score | 0.0000231 | 0.0000295 |
