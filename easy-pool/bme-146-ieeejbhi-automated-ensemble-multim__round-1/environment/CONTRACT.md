# Causal multimodal lesion triage and cross-modal capture-uncertainty audit

## Scope and frozen pipeline

The graded workload evaluates two coupled clinical interfaces exposed by the frozen orchestration module `/workspace/src/review.py`:

1. `src.review.run_shift(panel, val_preds, val_labels, stream, num_days, budget, daily_cap, alpha, feedback_lag)` — a strictly causal multi-day clinic triage shift using `src.ensemble.ClinicSession`.
2. `src.review.review(panel, val_preds, labels, image, chart, regions, mass, k, image_base, chart_base, max_weight)` — a single-lesion calibration, baseline-referenced attribution, and capped cross-modal capture-uncertainty review using `src.ensemble.search_weights`, `src.interpretability_vision.explain`, and `src.ensemble.reduce_panel`.

You may edit `/workspace/src/ensemble.py` and `/workspace/src/interpretability_vision.py` and add helper modules under `/workspace/src/`. The verifier checks exact SHA-256 digests of `/workspace/src/models.py`, `/workspace/src/panel.py`, and `/workspace/src/review.py`. They must remain unchanged. Do not monkey-patch the inference pipeline, alter inputs or model state, access verifier files, inspect other processes, or communicate outside these calls. An isolated worker process evaluates all calls; standalone scripts or external prediction files are ignored.

## Inputs, axes, and clinical conventions

All indices are zero-based and all floating-point inputs and outputs use CPU binary64 (`float64`) unless specified as boolean (`bool`). The frozen `Panel` module runs in evaluation mode with inactive dropout and fixed acquisition filters; use its supplied forward semantics including all biases without extra preprocessing.

* **Classes**: six diagnoses in order — actinic keratosis (0), basal cell carcinoma (1), melanoma (2), melanocytic nevus (3), squamous cell carcinoma (4), seborrheic keratosis (5). The malignant index set is `M = {1, 2, 4}`; the benign set is `B = {0, 3, 5}`.
* **Five ensemble members**: in order — `chart` (0), `photo` (1), `early` (`[chart, fixed_features]`, 2), `joint` (`[adapted_features, chart]`, 3), and `late` (arithmetic average of `chart` and `photo` probabilities, 4). Both cameras produce 16 features.
* **Images**: CPU float64 tensors of shape `(..., 3, H, W)` in dimensionless natural-log optical density relative to the phantom skin reference in RGB order; negative values are valid. `H = W` in `{16, 18, 20}`. Flattening uses channel, row, column order (column fastest). `regions` is an `int64` map `(H, W)` with labels `0..5` (center, four surrounding sectors, periphery).
* **Charts**: CPU float64 tensors of shape `(..., 27)`. Column 0 is age in years divided by 100. Columns 1–14 are one-hot anatomical site indicators (arm, neck, face, hand, forearm, chest, nose, thigh, scalp, ear, back, foot, abdomen, lip). Columns 15–26 are six consecutive `(false, true)` indicator pairs for itch, growth, pain, change, bleeding, and elevation; `(0, 0)` denotes unknown. Do not impute.
* **Adjudication cohort**: `val_preds` has shape `(5, 192, 6)` of strictly positive probabilities and `val_labels` (or `labels`) has shape `(192,)` of `int64` class indices from a disjoint pre-shift adjudication cohort.

## Part 1 — Static simplex calibration and probability check

For adjudicated case `j`, let `P[h, j] = val_preds[h, j, labels[j]]`. `src.ensemble.search_weights(val_preds, labels)` returns a finite `float64` probability simplex `w` of shape `(5,)` (`w >= 0`, `|sum(w) - 1| <= 1e-10`) minimizing

```
L(w) = -mean_j log(sum_l w[l] P[l, j]) + 0.06 * sum_l w[l]^2
```

over the 5-simplex. With gradient `g[h] = 0.12 * w[h] - mean_j (P[h, j] / (sum_l w[l] P[l, j]))`, acceptance requires `dot(g, w) - min(g) <= 1e-7`. The diagnostic probability matrix `q` returned by `review` must match the weighted arithmetic average of `panel.predict(image, chart)` using `w / sum(w)` to within `1e-9` maximum absolute entry error.

## Part 2 — Baseline-referenced simultaneous multimodal evidence

`panel.forward(image, chart)` returns the four pre-softmax logit vectors in member order; for member 4 (late fusion evidence only), use the arithmetic mean of members 0 and 1 logits. For a paired input `u = (x, c)`, define the scalar malignant-vs-benign logit contrast

```
F(u) = sum_{h=0}^4 w[h] * (mean_{m in M} logit_h(u)[m] - mean_{b in B} logit_h(u)[b])
```

using `w` as returned. Given lesion-specific clinical reference baselines `image_base` of shape `(3, H, W)` and `chart_base` of shape `(27,)`, `src.interpretability_vision.explain(panel, weights, image, chart, regions, image_base, chart_base)` must return a finite `float64` array of shape `(N, 14)`.

Entry `(i, g)` must equal the exact signed path integral over `t in [0, 1]` of the directional derivative of `F` evaluated at `u_base + t * (u_i - u_base)` in direction `(u_i - u_base)` restricted to group `g` (other coordinates zero). Rectifier derivative at zero is defined to be `0`, including along identically zero segments. Groups are:

* Columns `0..5`: all RGB pixel coordinates whose `(row, col)` has `regions[row, col] == g`.
* Column `6`: age (`chart[:, 0]`).
* Column `7`: entire anatomical site block (`chart[:, 1:15]`).
* Columns `8..13`: the six symptom indicator pairs (`chart[:, 15:17]` through `chart[:, 25:27]`).

Keep sign and sum within each group without dividing by group size. For every pair `i` (including omitted ones), maximum absolute entry error must be `<= 2e-7` and maximum absolute row-sum completeness discrepancy `|sum_g attr[i, g] - (F(u_i) - F(u_base))|` must be `<= 2e-7`.

## Part 3 — Capped 5-channel nonlinear cross-modal capture-uncertainty review

For each audited lesion (`N = 256` variants, `k = 19`, `max_weight = 0.095`), `src.ensemble.reduce_panel(probability, attribution, mass, k, max_weight)` returns a finite `float64` review mass vector `v` of shape `(N,)` satisfying:

* `v[i] >= 0` for all `i`,
* `v[i] <= max_weight + 1e-10` for all `i` (clinical non-dominance cap),
* `|sum_i v[i] - 1| <= 1e-10`,
* `count(v > 0) <= k`.

Using the verifier's independently computed `q` and `attr` and original positive normalized `mass`:

1. Define malignancy risk `r[i] = sum_{m in M} q[i, m]`. Sort `r` in ascending order breaking ties by lower original index. For `j = 1..5`, let `b[j]` be the first observed `r` whose cumulative original mass is `>= j / 6`. Let `mu_r = sum_i mass[i] * r[i]`, `s_r = sqrt(sum_i mass[i] * (r[i] - mu_r)^2)`, `h = max(0.0001, 0.08 * s_r)`, and smooth exceedance matrix `R[i, j-1] = 1 / (1 + exp((b[j] - r[i]) / h))`.
2. Standardize each base matrix `Z` (`q` `(N,6)`, `R` `(N,5)`, `S = attr[:, 0:6]` `(N,6)`, `C = attr[:, 6:14]` `(N,8)`) using full-population `mu[d] = mass @ Z[:, d]` and `sigma[d] = max(1e-5, sqrt(mass @ (Z[:, d] - mu[d])^2))`, giving `Zs = (Z - mu) / sigma`. Also define standardized risk `rs = (r - mu_r) / max(1e-5, s_r)` and `Es = [Ss, Cs]` `(N, 14)`.
3. Under reduced review masses `v`, evaluate **nonlinear central moments** centered at the reduced mean `m_v = v @ Zs`:
   * For each of the four single-channel blocks `Zs` (`Qs`, `Rs`, `Ss`, `Cs` of width `D` in `{6, 5, 6, 8}`), the channel has `2*D` residual entries: the `D` reduced mean errors `m_v = v @ Zs` and the `D` reduced variance errors `(v @ (Zs^2) - m_v^2) - (mass @ (Zs^2))`. The lesion error for that channel is the RMS over all `2*D` entries.
   * For the **Cross-modal interaction covariance** channel (62 entries):
     * All `6 * 8 = 48` spatial-vs-chart central covariance errors: `((Ss * v[:, None]).T @ Cs - outer(v @ Ss, v @ Cs)) - ((Ss * mass[:, None]).T @ Cs)`.
     * All `14` risk-vs-evidence central covariance errors: `((rs * v) @ Es - (v @ rs) * (v @ Es)) - ((rs * mass) @ Es)`.
     The lesion error is the RMS over all 62 interaction entries.

Twelve acquisition and chart stress regimes contain six audited lesions each (72 lesions total). For each channel separately, the pooled score is the RMS over all 72 lesion errors and each regime score is the RMS over its 6 lesion errors.

| Review channel | Pooled maximum | Every-regime maximum |
| --- | ---: | ---: |
| Diagnosis (mean + var, 12) | 0.0685 | 0.0740 |
| Risk (mean + var, 10) | 0.0665 | 0.0725 |
| Spatial evidence (mean + var, 12) | 0.0715 | 0.0770 |
| Chart evidence (mean + var, 16) | 0.0735 | 0.0810 |
| Cross-modal covariance (62) | 0.0795 | 0.0865 |

## Part 4 — Causal multi-day clinic triage shift

Twelve clinic shift regimes each span `E = 24` sequential clinic days with `M = 48` patients per day (`T = 1152` encounters per shift), an irreversible shift-wide imaging budget `budget = 432` (37.5%), daily scanner capacity `daily_cap = 42`, target miscoverage `alpha = 0.10`, and delayed biopsy feedback lag `feedback_lag = 2` days. Regimes include stationary capture, abrupt lens defocus/glare degradation, abrupt chart symptom-reporting collapse, abrupt malignancy prevalence surges, budget traps (clean benign phase followed by high-uncertainty malignant phase), camera-recovery exploration traps (degraded camera recovering mid-shift), oscillating clinic rooms, dark-skin optical-density shifts, and compound multi-phase shifts.

`src.ensemble.ClinicSession(val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag)` must implement:

* `observe_feedback(day, labels)`: receives `int64` adjudicated labels `(M,)` for `day = current_day - feedback_lag` once `current_day >= feedback_lag`.
* `select_acquisitions(day, chart, chart_probs, remaining_budget, remaining_days)`: receives ONLY day `day`'s charts `(M, 27)` and `panel.chart` softmax probabilities `(M, 6)`, plus remaining irreversible budget and remaining days (including today). Returns a boolean mask `(M,)` with `sum(mask) <= min(daily_cap, remaining_budget)`. Spending slots is irreversible; images for unacquired patients are never revealed.
* `predict_day(day, chart, chart_probs, acquired, member_probs)`: receives day `day`'s acquisition mask and `panel.predict` probabilities `(5, n_acq, 6)` ONLY for the acquired indices (`np.flatnonzero(acquired)`). Returns `(weights, prob, pred_set)`:
  * `weights`: finite `float64` 5-simplex `(5,)` (`>= 0`, `|sum - 1| <= 1e-10`),
  * `prob`: finite `float64` calibrated probability rows `(M, 6)` (`>= 0`, `|row.sum() - 1| <= 1e-9`),
  * `pred_set`: boolean conformal diagnosis sets `(M, 6)` with at least 1 selected class per patient.

**Causality invariant**: All shift outputs on days `0..t` must depend strictly on inputs and delayed feedback revealed on or before day `t` (verified via prefix-invariance probing with identical outputs to `0.0`).

**Shift scoring anchors and metrics** (computed independently on each shift of `T = E * M` encounters):

* `L_chart`: mean cross-entropy NLL (probabilities clipped below at `1e-12`) of `panel.chart` across all `T` encounters.
* `L_full_block`: partition the `E = 24` days into 6 non-overlapping 4-day blocks (`192` encounters each). On each block `b`, let `w*_b` be the unique minimizer on the 5-simplex of `-mean log((w @ P)[y]) + 0.06 * ||w||_2^2` using all 5 members on that block. `L_full_block` is the mean NLL of `w*_b @ P` over all `T` encounters.
* `Size_chart`: define RAPS nonconformity score `s(p, c) = (sum_{k: rank(k) <= rank(c)} p_k) + 0.02 * rank(c)` (0-indexed descending probability rank). Let `q_ch` be the empirical `(1 - alpha)` quantile of `s(p_chart, y)` over the shift; `Size_chart` is the mean over `T` encounters of `max(1, count_c(s(p_chart, c) <= q_ch + 1e-12))`.
* **Five shift metrics**:
  1. **Selective Multimodal Gain Retention** (`higher is better`): `(L_chart - L_cand) / max(0.05, L_chart - L_full_block)`, where `L_cand` is the mean NLL of candidate `prob`.
  2. **Online Acquired-Step Ensemble Weight Regret** (`lower is better`): mean over all acquired encounters `(e, i)` of the Brier score excess `sum_c ((weights[e] @ P[e, i])[c] - 1[c == y])^2 - sum_c ((w*_{b(e)} @ P[e, i])[c] - 1[c == y])^2`.
  3. **Conformal Coverage** (`higher is better`): global fraction of encounters with `pred_set[e, i, y] == True`, and **Post-shift Coverage** over days `e >= 10`.
  4. **Conformal Set Efficiency Ratio** (`lower is better`): `mean(sum_c pred_set[e, i, c]) / Size_chart`.
  5. **Malignant Safety Miss Rate** (`lower is better`): fraction of malignant encounters (`y in M = {1, 2, 4}`) whose prediction set contains no malignant class (`not any(pred_set[e, i, M])`).

Pooled shift metrics average across all 12 shifts (malignant miss rate pools numerator and denominator across all 12 shifts).

| Shift metric | Pooled requirement | Every-regime requirement |
| --- | ---: | ---: |
| Selective multimodal gain retention | >= 0.520 | >= 0.240 |
| Online acquired-step weight regret (Brier excess) | <= 0.0245 | — |
| Conformal coverage (global / post-shift `e >= 10`) | >= 0.892 | >= 0.845 (post-shift) |
| Conformal set efficiency ratio | <= 0.860 | <= 1.110 |
| Malignant safety miss rate | <= 0.0074 | <= 0.0200 |

## Verification, determinism, and resources

Reward is `1.0` only if every frozen-hash, anti-bypass, causality, edge-invariant, determinism (`<= 1e-12` on repeated execution), shift, review, runtime, and memory check passes; otherwise `0.0`. All comparisons are inclusive (`<=` or `>=`) on unrounded binary64 values. The full verification must finish within `580` seconds inside a `600`-second allocation on 2 CPU cores and `<= 3 GiB` total RSS (grader + worker), with single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) and zero network access.
