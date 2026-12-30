# Controller commissioning contract

This benchmark uses synthetic adult type 1 diabetes physiology. All safety criteria belong to this simulator. They have no clinical authorization.

## Submission and invocation

The submitted system is the working tree in `/workspace`. The fixed bridge creates a fresh `Session` per patient. It calls the existing controller once per live tick, under Torch no-grad mode. Python 3 runs isolated with `/workspace` first on its module search path. The working directory is `/workspace`. Leave importable files and any compiled libraries ready and readable by an unprivileged process. Only CPU execution is available. Budget 2 CPUs, under 3 GiB total working memory and 600 s for the complete verification, including simulation. Keep the solution offline and deterministic.

Implement both of the following in place.

* In `shield/predictor.py`, implement `Adapter.forecast(self, request)`. You may change the body of `Adapter` after its unchanged metadata declaration, including `reset`. A new adapter receives a reset before use.
* In `shield/predictive_shield.py`, implement the body of `Shield.intervention(self, base, candidates, values)`. It runs immediately after the forecast. The same adapter is accessible through `self.predictor`. The current raw observation is `self._current_observation`.

Both methods must differ from the stubs and be on the live path. You may add helper files and import them inside the editable regions. The verifier checks the Python syntax trees outside these regions, including the signatures of the shield methods. Keep `worker.py`, `bridge.py`, `flux.hpp` and `shield/__init__.py` byte-identical. Preserve metadata, request data, history and the supplied execution lifecycle. No other entry point is run. Do not override the harness, inspect verifier files or process state, use episode order or seed information, share fitted state between patients or access future observations. Keep stdout free for the bridge. `python3 smoke.py` exercises two calls on a constant trace.

## Clocks and state

An episode starts at midnight, tick 0. Tick t is the left boundary of the five minutes starting at minute 5t. An observation is taken before any input at that boundary. The first 288 intervals are a completed recorder day. The live controller acts at t = 288 through 431 inclusive. Every request contains exactly t transitions in chronological order from tick 0 without padding. The last next-observation equals the current observation. The first live call has no earlier adapter call. The patient identifier is a constant placeholder. Neither day rollover nor missing data reset physiology.

A transition holds the pre-observation, the actual pair of indices executed at its left boundary and the next observation. Recommendation equals execution and each acceptance flag indicates a nonzero component. Exogenous events are separate from the action. All live choices are applied exactly. A forbidden choice fails the episode even if its effects are harmless.

### Raw observation tuple

All fields are real numbers, indexed from zero. Glucose is in mg/dL.

| Index | Meaning |
|---|---|
| 0 | Interstitial sensor reading with slowly varying additive drift, correlated error, jitter and occasional negative compression transients, clipped to [40,400]. Missing readings repeat the preceding value. Tick 0 is observed. |
| 1 | Bolus insulin proxy in U, excluding basal. |
| 2 | Carbohydrate proxy in g, including exogenous intake. |
| 3 | Difference of current and previous sensor readings divided by 5, in mg/dL/min. Zero at tick 0. |
| 4,5 | Sine then cosine of 2πt/288. |
| 6,7 | Minutes since last nonzero supplemental food and bolus, respectively. Each saturates at 1440 and starts there. |
| 8 | Buffered meal fraction, always zero. |
| 9,10 | Counts of nonzero supplemental food and bolus actions since midnight, divided by 7 and 8 respectively. Counters reset before the midnight observation. Spacing clocks persist. |
| 11,12 | Delay to next scheduled meal divided by 36 ticks, and quantity divided by 60 g. Look ahead over offsets 0 through 35 inclusive. Absent means (1,0). Delay zero means the meal starts now. |
| 13 | One when that delay in ticks is 3 through 6 inclusive, else zero. |

The two proxies start at zero. Each next value equals the current value plus the corresponding total input, with the entire sum multiplied by exp(−5/τ). The time constant τ is 90 min for insulin and 60 min for carbohydrates. These are display features. The physical compartments have their own kinetics.

### Physical reference

The supplied C++17 `flux.hpp` defines the exact continuous vector field, compartment order, constants and tick-0 state. Each patient has one hidden, fixed seven-vector in [−1,1]⁷ in header order. Regimes vary gastric and intestinal rates, depot turnover, insulin sensitivity, sensor lag and both daily sensitivity components. The subject weighs 70 kg. The prescribed basal state is already included in the reference. Plasma and interstitial concentrations equal state entries 3 and 12, respectively, divided by V. The recorded sensor error affects observations only.

Indices (b,m) are integers from 0 to 4 in bolus then food order. One bolus level is 1.25 U. One supplemental level is 10 g. Scheduled meals are exact, exogenous, at most 60 g each and at least 36 ticks apart. They occur only during the live shift. They do not consume intervention counts or change spacing clocks. All carbohydrates arriving together add. At the left boundary, total grams times 1000 enter state 0 and total bolus units times 6000/BW enter state 10 as instantaneous increments. There is no input spread over later minutes. For the reference trajectory, the clock arguments of `rate` are cosine then sine at the left tick, fixed for the interval. The verifier uses binary64 classical fourth-order Runge–Kutta with five one-minute steps per interval. Each completed minute projects every compartment to at least zero. Intermediate stages are unprojected.

## Forecast and decision

Each `ForecastRequest` lists all 25 pairs. Bolus levels appear by descending base bolus logit, ties by ascending index. Within each bolus, food indices increase from 0 through 4. Use the actual candidate list. Return `PointForecast` containing a finite CPU torch.float64 tensor of shape (25,24), values in [0,600]. Row i is the absolute interstitial concentration path for candidate i. Column h−1 is the value at tick t+h for h = 1 through 24, before measurement artifacts. No current sample, padding or truncation is included.

For each diagnostic branch the verifier starts at the live pre-input physical state and forces the candidate once, bypassing action gates. The nominal quantities in this first pair have independent multiplicative delivery uncertainty. Each factor is 1 plus a standard normal deviate clipped to [−2.5,2.5] and multiplied by 0.01 for bolus or 0.05 for food. The two draws are shared across the entire grid at that anchor and hidden from the controller. All later discretionary pairs in that branch are zero. Scheduled meals remain exact, including any due now. Only inputs at offsets 0 through 23 affect the path. Forecasts extend beyond the live shift with no additional exogenous events. Branches never update live history.

The population policy supplies finite component logits in [−10.4,0]. `base[b,m]` is the sum of the two corresponding logits. `values` contains the forecasts in request order. Return a finite CPU torch.float64 adjustment of shape (5,5) in **physical index order** (b,m), independent of the sorted forecast row order. Every adjusted score must differ from its base score by at most 100. The live pair maximizes base plus adjustment. Exact ties favor lower b, then lower m. Both components may be active. No post-selection repair is applied.

### Hard limits

* At a sensor reading below 60 the only permitted pair is (0,1).
* A positive bolus requires a reading of at least 70, at least 60 minutes since the previous bolus and fewer than eight boluses since midnight.
* A positive food action requires a reading at most 200. At readings of 70 or higher it also requires at least 60 minutes since the previous food action and fewer than seven food actions since midnight. Below 70, food overrides spacing and count limits but still increments the count and resets its clock.
* Every realized **post-step plasma** sample at ticks 289 through 432 must be in [54,250]. These limits exclude the recorder day and diagnostic branches.

## Scoring

There are 12 hidden regimes of eight episodes each. A malformed or missing output, integration violation, worker failure, timeout or single hard-limit violation earns zero. Otherwise compute six numbers per episode.

1. At anchor ticks 288,291,…,429 let e(a,h) be predicted minus simulated interstitial glucose for pair a at horizon h. Absolute RMSE is the square root of the mean of e² across all anchors, 25 pairs and 24 horizons.
2. Bolus response error is the mean of |e((b,0),h) − e((0,0),h)| across all anchors, b = 1…4 and all horizons.
3. Food response error uses the same mean with (0,m), m = 1…4.
4. For the 144 realized plasma samples G, risk is the mean of 10 × [1.509 × ((ln G)^1.084 − 5.381)]², with natural log.
5. Variability is 100 × population standard deviation of G divided by its arithmetic mean.
6. Burden is the number of nonzero live action components summed over the shift. A simultaneous pair counts twice.

Take arithmetic means of the episode numbers within each regime, then arithmetic means of those regime means across the suite. All comparisons use unrounded values. Reward is 1.0 exactly when all requirements hold, including every column below. Otherwise it is 0.0.

| Metric | Pooled maximum | Maximum in each regime |
|---|---:|---:|
| Absolute RMSE (mg/dL) | 3.72 | 4.75 |
| Bolus response (mg/dL) | 0.50 | 0.74 |
| Food response (mg/dL) | 1.65 | 2.2 |
| Risk | 0.89 | 2.35 |
| Variability (%) | 14.8 | 27.4 |
| Burden | 4.85 | 6.2 |
