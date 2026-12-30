# Lesion review interface

## Scope

The scored operation is `src.review.review(panel, val_preds, labels, image, chart, regions, mass, k)` for **one lesion**. Use the existing seams in the two editable modules. You may add Python helpers under `src/`. The verifier checks the bytes of `src/models.py`, `src/panel.py` and `src/review.py`. They must stay unchanged. Do not replace or monkey-patch the inference pipeline, alter inputs or model state, access verifier files, inspect other processes or communicate outside these calls. An independent process evaluates the returned arrays. A standalone program and files containing predictions are ignored.

* `src.ensemble.search_weights(val_preds, labels)` returns calibration weights of shape (5,).
* The fixed pipeline supplies `probability` of shape (N,6) from these weights.
* `src.interpretability_vision.explain(panel, weights, image, chart, regions)` returns signed contributions of shape (N,14).
* `src.ensemble.reduce_panel(probability, attribution, mass, k)` returns review masses of shape (N,). Here attribution is the output of explain.

The four outputs in the order above must be finite NumPy float64 arrays. Both weight vectors are simplexes with entries ≥ 0 and absolute sum error ≤ 1e-10. At most k elements of the review vector may be nonzero, counting every positive value. Index i always denotes the same original pair. No splicing, resampling a different image for a chart, or averaged examinations. Only the review masses can change. Zero mass means omitted.

## Inputs and axes

All indices are zero-based. All real inputs use binary64. The panel is a frozen CPU PyTorch module in evaluation mode. Its parameters and buffers, including acquisition filters, are available at call time. Use its supplied forward semantics, including all biases. Dropout is inactive. There is no augmentation, normalization or extra preprocessing to perform.

* N = 256 paired variants and k = 19 for each graded call. No timestamps, future cases or recurrence. Treat each patient independently. Variants within a case represent a discrete uncertainty distribution. `mass` is its strictly positive NumPy vector normalized to one up to floating point roundoff. Patient order and variant index imply no priority.
* `image` is a CPU torch tensor (N,3,H,W) of dimensionless natural-log optical density relative to the phantom skin reference, in RGB order. Negative values are possible. H = W in 16, 18, 20. Row and column zero identify the top left pixel center, increasing down and right. The camera uses all pixels in channel, row, column order with column fastest. There is no padding or extrapolation. `regions` is a shared NumPy int64 map (H,W) with labels 0 through 5, representing the center, four surrounding sectors and periphery. Use the given labels even on boundaries.
* `chart` is a CPU torch tensor (N,27). Column 0 is age in years divided by 100. Columns 1 through 14 are one-hot arm, neck, face, hand, forearm, chest, nose, thigh, scalp, ear, back, foot, abdomen, lip. Columns 15 through 26 are six consecutive (false,true) indicator pairs for itch, growth, pain, change, bleeding and elevation. Both zero denotes unknown. Age and site are fixed within a review. Do not impute.
* Class axis in all arrays is actinic keratosis, basal cell carcinoma, melanoma, melanocytic nevus, squamous cell carcinoma, seborrheic keratosis. Malignant index set M = {1,2,4}. All other indices form B. No clinical action or ground-truth diagnosis is requested.
* `val_preds` is a NumPy array (5,192,6) of strictly positive probabilities for a disjoint adjudication cohort. `labels` is a NumPy int64 vector (192,) of adjudicated class indices. The five members, in order, are chart, photo, fixed-feature combination, joint model, and the arithmetic mean of chart and photo probabilities. The same order applies to `panel.predict(image, chart)`. The two cameras each have 16 output features. The public smoke uses smaller shapes for the interface only.

## Calibration and probability checks

For validation case j, let P[h,j] be member h's probability of the adjudicated class. Calibration minimizes the negative mean natural logarithm of the weighted true-class probabilities plus 0.06 times the sum of squared weights, on the probability simplex. The acceptance test for returned weights w uses

```
g[h] = 0.12 w[h] - mean_j P[h,j] / (sum_l w[l] P[l,j])
```

The mean covers the entire ratio. Require dot(g,w) − min(g) ≤ 1e-7. The verified diagnostic q for every variant is the weighted arithmetic average of the five probability rows with weights w divided by sum(w). Maximum absolute entry error permitted in the returned probability array is 1e-9.

## Evidence check

`panel.forward` gives the four pre-softmax logit vectors in member order. For the fifth **evidence** vector only, use the arithmetic average of the first two logit vectors. For a single paired input u, define the scalar evidence F(u) as the sum over members of w[h] times (mean logit over M minus mean logit over B). Use w as returned. Evidence is in logit units, distinct from diagnostic probability.

Entry (i,g) must equal the signed contribution of group g along the simultaneous straight line from the all-zero image and chart to pair u at row i. Specifically it is the integral over t in [0,1] of the directional derivative of F **at t u** in direction u restricted to group g (other coordinates of the direction zero). The direction is constant throughout the integral. Fractional chart values on the line are intentional. Rectifier derivative at zero is defined to be zero, including along identically zero segments. Isolated endpoint values do not affect the integral.

Columns 0–5 group all RGB coordinates by region label. Column 6 is age, 7 the entire site indicator block and 8–13 the symptom pairs in input order. Keep the sign and sum within a group, without dividing by its size. The verifier requires maximum absolute entry error ≤ 2e-7 and maximum absolute row-sum discrepancy from F(u) − F(0) ≤ 2e-7. All pairs count, including omitted ones.

## Four fidelity limits

The verifier independently evaluates q and contributions using the returned w. The following four matrices Z have one row per pair.

1. Diagnosis uses all six columns of q.
2. Risk uses five smooth exceedance probabilities. Let r be the sum of q over M in each row. For j = 1,…,5 let b[j] be the smallest observed r with total original mass at or below it at least j/6. Use ascending r, breaking ties by lower original index, and the first cumulative mass ≥ j/6. Let s be the population standard deviation of r with original masses and h = max(0.0001, 0.08 s). Entry j of a row is 1 / (1 + exp((b[j] − r)/h)). Thresholds and h stay fixed when evaluating the reduced review.
3. Spatial evidence uses contribution columns 0–5.
4. Chart evidence uses contribution columns 6–13.

For each column d of a matrix, define μ[d] = sum_i mass[i] Z[i,d] and σ[d] = max(1e-5, sqrt(sum_i mass[i] (Z[i,d] − μ[d])²)). With review vector v, the column error is (sum_i v[i] Z[i,d] − μ[d]) / σ[d]. The lesion error for this matrix is the root mean square of its column errors, including constant columns. All fidelity errors are dimensionless. No sample correction or rounding.

There are twelve acquisition and chart regimes with twelve independently reviewed lesions each. For each matrix separately the pooled score is the root mean square of its 144 lesion errors. Each regime score uses the same rule over just its twelve lesions. All comparisons use unrounded values and inclusive upper bounds.

| Matrix | Pooled maximum | Maximum in every regime |
| --- | ---: | ---: |
| Diagnosis | 0.000328 | 0.000395 |
| Risk | 0.000330 | 0.000395 |
| Spatial evidence | 0.000330 | 0.000395 |
| Chart evidence | 0.000335 | 0.000395 |

Reward is 1 only if every check passes, otherwise 0. The complete verification including startup, data generation, scoring and all calls must finish within 580 seconds inside a 600 second verifier allocation. Use CPU only, two cores and at most 3 GiB total including the verifier. The worker persists across calls, runs Python 3 in isolated mode with /workspace on the import path and has one numerical library thread by default. Keep computation deterministic and self-contained. No network or external weights are needed.
