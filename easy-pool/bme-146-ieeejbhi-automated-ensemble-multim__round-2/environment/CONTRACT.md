# Multimodal lesion triage with delayed review

## Scope and frozen pipeline

The frozen orchestration module `/workspace/src/review.py` exposes two interfaces.

1. `src.review.run_shift(panel, val_preds, val_labels, stream, num_days, budget, daily_cap, alpha, feedback_lag)` — a strictly causal multi-day clinic triage shift using `src.ensemble.ClinicSession`.
2. `src.review.review(panel, val_preds, labels, image, chart, regions, mass, k, image_base, chart_base, max_weight)` — a single-lesion audit using `src.ensemble.search_weights`, `src.interpretability_vision.explain`, and `src.ensemble.reduce_panel`.

You may edit `/workspace/src/ensemble.py` and `/workspace/src/interpretability_vision.py` and add helper modules under `/workspace/src/`. The verifier checks exact SHA-256 digests of `/workspace/src/models.py`, `/workspace/src/panel.py`, and `/workspace/src/review.py`. They must remain unchanged. Do not monkey-patch the inference pipeline, alter inputs or model state, access verifier files, inspect other processes, or communicate outside these calls. An isolated worker process evaluates all calls. Standalone scripts or external prediction files are ignored.

## Inputs, axes, and clinical conventions

All indices are zero-based and all floating-point inputs and outputs use CPU binary64 (`float64`) unless specified as boolean (`bool`). The frozen `Panel` module runs in evaluation mode with inactive dropout and fixed acquisition filters. Use its supplied forward semantics including all biases without extra preprocessing.

* **Classes** — six diagnoses in order — actinic keratosis (0), basal cell carcinoma (1), melanoma (2), melanocytic nevus (3), squamous cell carcinoma (4), seborrheic keratosis (5). The malignant index set is `M = {1, 2, 4}`. The benign set is `B = {0, 3, 5}`.
* **Five ensemble members** — in order — `chart` (0), `photo` (1), `early` (`[chart, fixed_features]`, 2), `joint` (`[adapted_features, chart]`, 3), and `late` (arithmetic average of `chart` and `photo` probabilities, 4). Both cameras produce 16 features.
* **Images** — CPU float64 tensors of shape `(..., 3, H, W)` in dimensionless natural-log optical density relative to the phantom skin reference in RGB order. Negative values are valid. `H = W` in `{16, 18, 20}`. Flattening uses channel, row, column order (column fastest). `regions` is an `int64` map `(H, W)` with labels `0..5` (center, four surrounding sectors, periphery).
* **Charts** — CPU float64 tensors of shape `(..., 27)`. Column 0 is age in years divided by 100. Columns 1–14 are one-hot anatomical site indicators (arm, neck, face, hand, forearm, chest, nose, thigh, scalp, ear, back, foot, abdomen, lip). Columns 15–26 are six consecutive `(false, true)` indicator pairs for itch, growth, pain, change, bleeding, and elevation. `(0, 0)` denotes unknown. Do not impute.
* **Adjudication cohort** — `val_preds` has shape `(5, 192, 6)` of strictly positive probabilities and `val_labels` (or `labels`) has shape `(192,)` of `int64` class indices from a disjoint pre-shift adjudication cohort.

All image and chart arguments of `review` and `explain` are PyTorch tensors. Other data arrays are NumPy arrays. A batch of `N` paired variants shares a single region map and a single pair of baselines.

## Part 1 — Static simplex calibration and probability check

For adjudicated case `j`, let `P[h, j] = val_preds[h, j, labels[j]]`. `src.ensemble.search_weights(val_preds, labels)` returns a finite `float64` probability simplex `w` of shape `(5,)` (`w >= 0`, `|sum(w) - 1| <= 1e-10`) minimizing

```
L(w) = -mean_j log(sum_l w[l] P[l, j]) + 0.06 * sum_l w[l]^2
```

over the 5-simplex. With gradient `g[h] = 0.12 * w[h] - mean_j (P[h, j] / (sum_l w[l] P[l, j]))`, acceptance requires `dot(g, w) - min(g) <= 1e-7`. The diagnostic probability matrix `q` returned by `review` must match the weighted arithmetic average of `panel.predict(image, chart)` using `w / sum(w)` to within `1e-9` maximum absolute entry error.

## Part 2 — Baseline-referenced chart-first multimodal evidence

`panel.forward(image, chart)` returns the four pre-softmax logit vectors in member order. For member 4 (late fusion evidence only), use the arithmetic mean of members 0 and 1 logits. For a paired input `u = (x, c)`, define the scalar malignant-vs-benign logit contrast

```
F(u) = sum_{h=0}^4 w[h] * (mean_{m in M} logit_h(u)[m] - mean_{b in B} logit_h(u)[b])
```

using `w` as returned. Given lesion-specific clinical reference baselines `image_base` of shape `(3, H, W)` and `chart_base` of shape `(27,)`, `src.interpretability_vision.explain(panel, weights, image, chart, regions, image_base, chart_base)` must return a finite `float64` array of shape `(N, 14)`.

The chart is available earlier than the full image. For the audit protocol let `dx = image[i] - image_base`, `dc = chart[i] - chart_base`. The chart leads the image along this path.

```
u(t) = (image_base + t*dx, chart_base + (2*t - t*t)*dc)
u'(t) = (dx, (2 - 2*t)*dc)
attr[i,g] = integral from 0 to 1 of grad F(u(t)) dot restrict(u'(t),g) dt
```

`restrict` zeros coordinates outside the indicated group. Intermediate fractional charts are part of the definition. Rectifier derivative at zero is defined to be `0`, including along identically zero segments. Use the following groups.

* Columns `0..5` cover all RGB pixel coordinates whose `(row, col)` has `regions[row, col] == g`.
* Column `6` covers age (`chart[:, 0]`).
* Column `7` covers the entire anatomical site block (`chart[:, 1:15]`).
* Columns `8..13` cover the six symptom indicator pairs (`chart[:, 15:17]` through `chart[:, 25:27]`).

Keep sign and sum within each group without dividing by group size. For every pair `i` (including omitted ones), maximum absolute entry error must be `<= 2e-7` and maximum absolute row-sum completeness discrepancy `|sum_g attr[i, g] - (F(u_i) - F(u_base))|` must be `<= 2e-7`.

## Part 3 — Irreversible review under sequential evidence

For each audited lesion (`N = 256` variants, `k = 19`, `max_weight = 0.095`), `src.ensemble.reduce_panel(probability, attribution, mass, k, max_weight)` returns a finite `float64` review mass vector `v` of shape `(N,)` with these bounds.

* `v[i] >= 0` for all `i`,
* `v[i] <= max_weight + 1e-10` for all `i` (clinical non-dominance cap),
* `|sum_i v[i] - 1| <= 1e-10`,
* `count(v > 0) <= k`.

### Sequential review

The audit uses `q` and `attr` independently evaluated at the unique Part 1 optimum, including when the submitted weights are within tolerance. The display stores one initial vector `v`. No replacement, extra support, clipping or discretionary reweighting is possible after either read. The cap applies to the initial weights only.

Let `p` be the supplied positive normalized `mass`. Define the following two binary reader likelihoods once from the full population. The first reader screens malignancy risk. The second reports whether the image evidence favors malignancy more strongly than the chart evidence relative to the population average. This is a synthetic observation model with conditional independence given the paired capture.

```
z(x) = (x - p @ x) / max(1e-5, sqrt(p @ (x - p @ x)^2))
f(x) = 0.10 + 0.80 / (1 + exp(-2*z(x)))
r[i] = q[i,1] + q[i,2] + q[i,4]
d[i] = sum(attr[i,0:6]) - sum(attr[i,6:14])
a = f(r)
b = f(d)
```

Vector arithmetic and powers are elementwise except for sums and matrix products. Evaluate seven nodes, using likelihood vectors `L` equal to `1`, `a`, `1-a`, `a*b`, `a*(1-b)`, `(1-a)*b`, and `(1-a)*(1-b)`. At every node the absolute difference in **joint** routing probability `abs(p @ L - v @ L)` must be at most `1e-6`. For that node the reference and displayed populations are

```
mass = (p * L) / (p @ L)
u    = (v * L) / (v @ L)
```

### Five channel errors at each node

All knots, scales and targets below use the current node's reference mass. The probabilities and attributions themselves are unchanged.

1. Define malignancy risk `r[i] = sum_{m in M} q[i, m]`. Sort `r` in ascending order breaking ties by lower original index. For `j = 1..5`, let `knot[j]` be the first observed `r` whose cumulative node reference mass is `>= j / 6`. Let `mu_r = sum_i mass[i] * r[i]`, `s_r = sqrt(sum_i mass[i] * (r[i] - mu_r)^2)`, `h = max(0.0001, 0.08 * s_r)`, and smooth exceedance matrix `R[i, j-1] = 1 / (1 + exp((knot[j] - r[i]) / h))`.
2. Standardize each base matrix `Z` (`q` `(N,6)`, `R` `(N,5)`, `S = attr[:, 0:6]` `(N,6)`, `C = attr[:, 6:14]` `(N,8)`) using node reference `mu[d] = mass @ Z[:, d]` and `sigma[d] = max(1e-5, sqrt(mass @ (Z[:, d] - mu[d])^2))`, giving `Zs = (Z - mu) / sigma`. Also define standardized risk `rs = (r - mu_r) / max(1e-5, s_r)` and `Es = [Ss, Cs]` `(N, 14)`.
3. Under displayed masses `u`, evaluate **nonlinear central moments** centered at the reduced mean `m_u = u @ Zs`.
   * For each of the four single-channel blocks `Zs` (`Qs`, `Rs`, `Ss`, `Cs` of width `D` in `{6, 5, 6, 8}`), the channel has `2*D` residual entries comprising the `D` reduced mean errors `m_u = u @ Zs` and the `D` reduced variance errors `(u @ (Zs^2) - m_u^2) - (mass @ (Zs^2))`. The node error for that channel is the RMS over all `2*D` entries.
   * The **cross-modal interaction covariance** channel contains 62 entries.
     * The 48 spatial and chart central covariance errors are `((Ss * u[:, None]).T @ Cs - outer(u @ Ss, u @ Cs)) - ((Ss * mass[:, None]).T @ Cs)`.
     * The 14 risk and evidence central covariance errors are `((rs * u) @ Es - (u @ rs) * (u @ Es)) - ((rs * mass) @ Es)`.

     The node error is the RMS over all 62 interaction entries.

For each lesion and channel take the **maximum** node error over all seven nodes. Twelve acquisition and chart stress regimes contain six audited lesions each. For each channel, the pooled score is the RMS of those maxima over all 72 lesions. Each regime score is the RMS over its six lesions. Both columns are mandatory.

| Review channel | Pooled maximum | Every-regime maximum |
| --- | ---: | ---: |
| Diagnosis | 0.169 | 0.181 |
| Risk exceedance | 0.155 | 0.172 |
| Spatial evidence | 0.172 | 0.184 |
| Chart evidence | 0.170 | 0.182 |
| Cross-modal covariance | 0.133 | 0.143 |

## Part 4 — Causal clinic shifts

Twelve regimes each contain three independent shifts, one at each image width and one with each feedback lag in `{1, 2, 4}` days. Each shift has 24 days numbered 0 through 23, 48 encounters per day, an imaging budget of 432, daily staff capacity of 42 and nominal miscoverage `alpha = 0.10`. Regimes can include stable operation, abrupt or recurring camera degradation and recovery, symptom dropout, skin optical density shifts, changing prevalence and combinations of these. There is no notification of a regime change.

### Interface and order

Each shift starts with a new `src.ensemble.ClinicSession(val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag)`. No information may transfer between shifts or audits. All arrays passed to the session are NumPy arrays. On each day `e` the frozen runner makes these calls in order.

1. If `e >= feedback_lag`, `observe_feedback(e - feedback_lag, labels)` receives int64 labels of shape `(48,)` for all patients of that earlier day, once.
2. `select_acquisitions(e, chart, chart_probs, remaining_budget, remaining_days)` receives the current charts `(48,27)`, chart softmax probabilities `(48,6)`, unspent acquisition budget and days left including today. Return a boolean mask `(48,)` with at most `min(remaining_budget, daily_cap)` true entries. Each true entry immediately spends one imaging slot.
3. `predict_day(e, chart, chart_probs, acquired, member_probs)` receives that mask and `panel.predict` probabilities `(5,n,6)` for only the `n` acquired patients, in increasing index order. The middle axis may be empty. Return `(weights, prob, pred_set)`. The daily weights have shape `(5,)` and satisfy the Part 1 simplex bounds. The final probabilities `(48,6)` may be causally recalibrated. They must be finite and nonnegative with absolute row sum error at most `1e-9`. Diagnosis sets are boolean `(48,6)` arrays with at least one class per patient.

The runner commits copies at each return. An acquisition cannot depend on images for that day. No access to the stream, caller state, unacquired images or unreleased labels is allowed. All returned arrays through any day must be identical (zero absolute difference) if only unrevealed information changes, including pending biopsy outcomes.

### Shared service calendar

For every scored shift, at least eight patients must be imaged each day and **400 to 432** over the shift. A hard escalation rule applies to each patient. If either the chart probabilities or the final probabilities assign total mass at least `0.08` to malignant classes, the set must contain at least one malignant class.

Let `n[e]` be the number imaged. Let `c[e]` count acquired patients for whom the absolute difference between the chart and photo members' total malignant probabilities is at least `0.35`. Let `m[e]` count all patients whose diagnosis set contains both a malignant and a benign class. Each day's decisions irreversibly book staff time for image quality checks one day later, discordant reads three days later and mixed-set consultations five days later. These bookings consume staff capacity only. They reveal no additional data.

```
load[t] = n[t] + ceil(n[t-1]/3) + ceil(c[t-3]/2) + ceil(m[t-5]/3)
load[t] <= 42  for t = 0,...,28
```

Counts outside days 0 through 23 are zero. There is no pooling of fractional slots across days or services.

### Five shift scores

Let `C` be chart probabilities for all 1152 patients. For the retrospective full-imaging comparator `F`, partition the shift into consecutive four-day blocks starting on day 0. In each block use all 192 paired encounters and diagnoses to define the Part 1 minimizer. Apply its weighted probability mixture to the entire block. This comparator is available only to the grader.

Let `U` equal the submitted daily weighted arithmetic mixture of all five members for acquired patients and `C` otherwise. Let `P` be the submitted final `prob`. For any matrix `X` over the shift define

```
NLL(X) = mean_i -log(max(1e-12, X[i,y_i]))
Brier(X) = mean_i sum_c (X[i,c] - 1[y_i=c])^2
residual(loss,X) = (loss(X) - loss(F)) / max(0.05, loss(C) - loss(F))
```

The first two scores are `residual(NLL,P)` and `residual(Brier,U)`. The third is the mean diagnosis set cardinality. The last two assess true class omission over the whole shift and again from day 10 onward. For patient `i`, let `h_i = 1[y_i in M]`, `s_i = 1 + h_i` and `D_i` be the diagnosis set. For each evaluation window use

```
omission = sum_i (s_i * 1[y_i outside D_i] + 4*h_i*1[D_i disjoint from M]) / sum_i s_i
```

All five metrics are minimized. Average each shift score equally over the three shifts in a regime, then average the twelve regime values equally for the pooled score. Every regime and the pooled score must meet their respective ceilings.


| Shift score | Pooled maximum | Every-regime maximum |
| --- | ---: | ---: |
| Residual NLL | 0.446 | 0.626 |
| Residual Brier | 0.480 | 0.636 |
| Mean set cardinality | 2.98 | 3.70 |
| Omission, days 0–23 | 0.095 | 0.114 |
| Omission, days 10–23 | 0.111 | 0.143 |

## Boundary cases, determinism and resources

* Parts 1 and 2 are also tested directly on independent adjudication cohorts and on batches of 1 to 8 pairs. The calibration cases may include nearly identical predictions, extreme probability ratios and boundary optima. Attribution accepts any supplied simplex, including single-member weights. Cases can contain zero input differences, inactive or identically zero neurons, and opposing image and chart effects.
* Two additional calls to `reduce_panel` use 256 variants with `(k,max_weight)` equal to `(11,0.10)` or `(1,1.0)`. Only the initial shape, type, finiteness, mass, support and cap requirements apply to these calls.
* Short shift checks use `(days,budget,daily_cap,feedback_lag)` in `{(8,0,42,2), (8,100,0,2), (8,384,48,2), (8,120,42,1), (10,120,42,5)}` with 48 patients per day and the same alpha. The interface, causal order, simplex, nonempty sets, acquisition budget and direct daily acquisition cap still apply. The shared service calendar, escalation rule, minimum volumes and performance scores apply only to the 24-day scored shifts.
* All returns are NumPy arrays. The smoke script uses smaller example data for shape checks alone. Repeated review and shift calls must agree within `1e-12` maximum absolute error for numbers and exactly for booleans. Prefix checks require exact equality through the cut, including when only unreleased outcomes and future days change.
* The verifier checks frozen hashes before and after execution, model state, input integrity and the identity of inference and orchestration methods. Native forward hooks must observe the fixed camera and all four heads at least 72 times during reviews and 36 times during scored shifts, with at least 864 chart calls during those shifts. The frozen runner supplies those calls for valid submissions.
* Work offline on two CPU cores with `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. The complete verifier, including workload construction, reference calculations, probes and worker, has a 580-second wall clock limit within a 600-second allocation. The sum of grader and worker peak resident memory must be at most 3072 MiB.
* All bounds are inclusive and apply before rounding. Reward is `1.0` only if execution succeeds and every check passes. Otherwise it is `0.0`.
