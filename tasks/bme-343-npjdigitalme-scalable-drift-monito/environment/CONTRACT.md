# Ward surveillance contract

## Deployment

Implement the two extensions below the existing `# --- extension ---` markers. Preserve the markers and all earlier bytes. Keep all other supplied Python files unchanged. Put your implementation in these two modules. The engine imports them in an isolated Python 3 process with `/workspace` on the import path. No command-line submission or file output is consumed.

* In `drift/tabular.py`, implement `Evidence(BaseDriftCalculator)`, constructed without arguments. The engine calls `prepare(atlas)` once and `_predict(studies)` once per day via its registered metric. The default prepare stores the atlas as `self._ref`. The object returned by `_predict` is internal to your implementation.
* In `drift/unify.py`, implement `Monitor(atlas, labels, stats, wards)`. Its `step(evidence)` receives that object and must return one real array convertible to float64 of shape `(wards,9)`. Columns 0–6 are today's pathway probabilities in atlas order. Columns 7 and 8 are lower and upper limits for today's macro audit AUROC, targeting central 80% coverage.

Use only the supplied observations and commissioning inputs. Treat inputs as read-only. Do not inspect the verifier, process state outside your service, or external resources, or change the engine, scoring or communication code. Keep all state within a network and reset on construction. No future observations, labels from live studies, or feedback are available. Seed any randomness. The run has two CPUs, no GPU, a 3 GiB working memory budget for the whole run and 600 seconds including verification. The tiny smoke uses arbitrary values to check shapes and bounds only.

## Time, grouping and measurements

There are 12 independent network runs. Each has 72 wards, 96 consecutive days and a new commissioning atlas. Day 0 follows commissioning. Call t receives every study in the interval (t,t+1] measured in days from deployment, with no ordering information within the day. Row indices identify the same wards throughout this network. Consecutive blocks of six wards starting at index 0 belong to one hospital. Each hospital has two central worklists serving three wards each. The assignment stays fixed but is unknown. Each ward also has a small independent local intake (at most 10% by probability mass). Changes in worklists may coincide or be asynchronous. No correspondence across networks exists.

Inputs are finite float64 arrays except for the DataFrame and integer ward count.

* `atlas` has shape (7,2304,12), one separate commissioning panel per pathway. `labels` is (7,2304,3), aligned binary findings in score order. The first pathway is the reference. The atlas is a sample from this network, not an exhaustive catalog of live studies.
* `studies` has shape (72,n,12), with a common daily count 0 ≤ n ≤ 48. Empty days advance the clock and require estimates. No padding, missing fields or repeated end frames. On each ward-day the latent probability vector p describes the source of a random study, including on empty days. This is the target, as distinct from the realized counts. Conditional on that vector, pathway selections are independent. Each pathway uses the same population mechanism during commissioning and deployment.
* `stats` is a pandas DataFrame with index `['mean','std']` and columns 0 through 11. These fixed, supplied reference statistics define the scale of the drift audit. The function `audit.calibrate(atlas[0])` specifies them exactly.

| Columns | Meaning |
|---|---|
| 0 | View, 0 PA, 1 AP |
| 1 | Detector code 0, 1 or 2, nominal without ordering |
| 2 | Age in years, 18 through 96 |
| 3 | Natural logarithm of exposure in mAs relative to 1 mAs |
| 4–8 | Unitless fixed descriptors in order of projected cardiac span, diffuse attenuation, focal asymmetry, texture and pose |
| 9–11 | Separate sigmoid outputs for cardiomegaly, edema and opacity in that order. No sum constraint |

The seven commissioning pathways, indexed from zero, are routine service, portable AP enrichment, fluid overload, focal opacity enrichment, reduced exposure with detector change, report linkage failure and changed score calibration. Linkage failure decouples the entire score vector from the corresponding study while preserving its population marginal. Projection changes apparent heart size. Anatomy and acquisition influence both appearance and scores. Detector variation, label prevalence and the amount of shared intake can confound attribution. The panels characterize these effects quantitatively.

Central worklists move between relatively stable operating points over periods of days to weeks. A plateau can be routine or have one or two other pathways contributing up to 95% in total. There are abrupt changes, partial rollouts, reversions and small fluctuations. During transitions additional pathways can coexist. Local intake has similar dynamics. Pathway frequencies, noise, throughput and changes vary across networks. The verifier supplies no hidden setting identifiers.

## Audit definitions

All scores refer to the current ward-day. The fixed endpoints below are evaluated on the commissioning panels for both the latent p and your estimate q. No stochastic label sampling occurs during scoring.

For any vector w, give each row of panel k mass w[k]/m when using m rows per panel. Use the first m rows in array order. The reference vector e is (1,0,0,0,0,0,0).

* For drift, m = 128. For each of the first two columns compare the weighted category masses a under w and b under e over their union, with distance sqrt(sum((sqrt(a)−sqrt(b))²)/2). For each remaining column use the integral over the real line of the absolute difference of the two weighted empirical CDFs. Tied values contribute at the same coordinate. Subtract each column's supplied mean and divide by its supplied std (substitute 1 for zero std). D(w) is the average of the three group means over columns 0–3, 4–8 and 9–11. No clipping. See `audit.drift(weights, atlas[:, :128], stats)` for a matrix of weights.
* For performance, m = 2304. For each finding j draw a study conditioned on a positive label and independently one conditioned on a negative label under the weighted panel distribution. A_j(w) is the probability that the positive score is greater, plus half the probability of equality. Every panel contains both classes. V(w) is the arithmetic mean of the three A_j(w). The public functions `audit.ranks(atlas, labels)` and `audit.performance(weights, rank)` evaluate these endpoints. The interval is scored against V(p). Drift in either direction can accompany a change in performance.

## Grade

All outputs must be finite and in [0,1], with lower ≤ upper and absolute probability sum error ≤ 1e-7 per row. The verifier divides each accepted vector by its sum before computing q. Any invalid row, lost day, interface failure, disallowed change to supplied code or incomplete run fails the task.

Define onset separately for each ward. Day t is a change day if the sum over pathways of |p(t)−p(t−1)| is at least 0.50, using e before day 0. The response set is the union of each change day and its next two days, truncated at the last day. Count overlaps once and include empty days everywhere.

Each of the first four errors is the square root of the mean of the indicated squared differences, with each scalar element weighted equally. Pool all eligible elements before taking a root. The last score is the arithmetic mean over ward-days.

| Measure | Differences or loss | Pooled ceiling |
|---|---|---|
| M | q−p over all seven pathways and all days | 0.0535 |
| R | q−p over all seven pathways on the response set | 0.0775 |
| D | D(q)−D(p) over all days | 0.670 |
| A | A_j(q)−A_j(p) over all findings and days | 0.01445 |
| I | (upper−lower) + 10 max(lower−V(p),0) + 10 max(V(p)−upper,0) over all days | 0.0367 |

For clinical consistency, every interval must contain V(q) to within 1e-10 on each side. Pooling cannot compensate for an inaccurate network. Recompute M, R, D, A and I separately on each network. The response budget combines sustained and change-day error. The audit budget combines point error and interval loss. Use the sum of n over the 96 days for one ward to select its row.

| Studies per ward | M | M + R | D | A + 2 I | I |
|---|---|---|---|---|---|
| Below 1800 | 0.064 | 0.159 | 0.960 | 0.145 | 0.0615 |
| At least 1800 | 0.055 | 0.145 | 0.790 | 0.145 | 0.0615 |

Reward is 1.0 exactly when all checks and all ceilings pass, otherwise 0.0. Compare unrounded values with inclusive upper bounds. Use float64 arithmetic. The supplied endpoint functions are authoritative for floating-point evaluation.
