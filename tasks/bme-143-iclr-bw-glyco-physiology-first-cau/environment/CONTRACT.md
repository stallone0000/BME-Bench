# Virtual pump interface

This is an in-silico engineering exercise. All limits are benchmark specifications for a synthetic model.

## Submission

The grader imports `Controller` from `controller.py`. Complete `Observer.step` in `observer.py` and `Controller.infuse` in `controller.py`. In each file preserve everything through the line `    # BEGIN implementation` inclusive, byte for byte. Replace the rest as needed. Keep both method signatures, including keyword names. You may add methods, imports and module-level helpers below those lines. Leave `physiology.py` intact.

Only those three Python files are loaded from your submission, from a clean read-only location under isolated Python 3.12. Use installed CPU libraries such as NumPy, SciPy and Numba. No other local modules, persistent caches, external data, network, subprocesses or filesystem I/O. Allow for cold imports and compilation. The verification command has a 570 s inner timeout for the full suite and a 600 s outer timeout. Keep combined memory below 3 GiB. A single process receives a sequence of fresh controllers. Module-level immutable constants and compiled functions can persist. All patient history must start fresh in each instance.

Use only the supplied profile, current and earlier observations and your own earlier commands in that episode. Outputs must be deterministic and independent of other episodes, execution timing and episode order. No inspection of the runner, other processes or test data, inter-episode learning, overriding fixed methods or changes to the execution environment. `smoke.py` checks shapes and bounds only.

## Profile and state

One constructor call starts a 24-hour episode. The arguments, in order, are body weight `bw` (kg), total daily insulin `tdi` (U/day), carbohydrate ratio `cr` (g/U), nominal basal rate `basal_rate` (U/min) and three nominal transport time constants in minutes: `tau_i` (each subcutaneous insulin compartment), `tau_int` (interstitial transport) and `tau_m` (each gut compartment). The constructor supplies the same `PhysioParams` object as `self.phys` in the controller and `self.p` in the observer. All inputs are real scalars. The population covers small and large virtual patients. Broad design bounds for the nominal profile are 25–110 kg, 12–85 U/day, 5–40 g/U, 0.003–0.035 U/min and nominal transport times of 35–70, 5–20 and 20–55 min respectively.

The normative numerical plant is `physio_step_rk2` in `physiology.py`. The state is a float64 vector, in this order.

| Index | Physical variable | Units | Initial value |
|---|---|---|---|
| 0, 1 | Subcutaneous insulin in successive compartments relative to basal equilibrium | U | 0, 0 |
| 2 | Remote insulin action relative to basal equilibrium | U/min | 0 |
| 3 | Plasma glucose | mg/dL | 125 |
| 4 | Interstitial glucose | mg/dL | 125 |
| 5, 6 | Gut input and plasma appearance rates | mg/dL/min | 0, 0 |

The internal insulin deviations can be negative. For each five-minute interval the plant integrates with 5.0 minutes, exactly five substeps, and the patient's true hidden physiological parameters for that interval. The code in `physiology.py` defines all integration, saturation and rounding conventions. No extra drift, dose rounding, rescue carbohydrate or interpolation is applied beyond the rules stated here.

The onboarding profile supplies nominal calibrations only; true patient physiology differs from the nominal profile as follows:

* **Nominal and effective insulin sensitivity**: Nominal sensitivity is `F = p.isf_0` (mg/dL per U). True sensitivity `isf_eff(k)` varies between `0.55 F` and `1.65 F` with patient baseline mismatch, smooth diurnal variation and rapid physiological regime transitions (occurring over 1–3 five-minute intervals, e.g., sudden sensitization or acute resistance). It is constant within each five-minute interval and hidden even during fasting.
* **True basal equilibrium rate**: True equilibrium rate `u_basal_true(k)` passed as `u_basal` to `physio_step_rk2` varies between `0.65 * p.u_basal` and `1.42 * p.u_basal` with patient calibration mismatch, smooth diurnal variation and coupled metabolic shifts. It is constant within each five-minute interval and hidden even during fasting.
* **True subcutaneous insulin and gut time constants**: True `tau_i_true` is constant within an episode and differs from nominal `p.tau_i` within `[0.65, 1.45] * p.tau_i`, clamped to `[30, 84]` min. True `tau_m_true` is constant within an episode and differs from nominal `p.tau_m` within `[0.68, 1.42] * p.tau_m`, clamped to `[18, 66]` min. True `tau_int`, `tau_x`, `sg`, `gb`, `k_renal`, `g_renal` and `k_carb` match `self.p`.

## Pump pipeline delay, sampling, meals and outputs

There are 288 decisions, indexed k = 0 through 287. Decision k is made at minute 5k from the episode origin. No prehistory is supplied. A call to `Controller.act` first invokes the observer, then passes its three forecasts to `infuse` as a tuple and saves the returned rate for the next call.

* **Two-interval pump delivery pipeline**: Commanded insulin rates traverse an exact two-interval (10-minute) FIFO delivery pipeline before entering subcutaneous compartment 0. Before k = 0 the pipeline holds two pre-episode steady rates `(u_{-2}, u_{-1}) = (p.u_basal, p.u_basal)`. On interval `[5k, 5k+5)`, the plant delivers `u_{k-2}` to `physio_step_rk2` as `u_rate`, and the command `u_k` returned at step k enters the back of the queue to be delivered on interval `[5(k+2), 5(k+3))`. Thus at decision k the two rates `(u_{k-2}, u_{k-1})` are already irreversibly committed in the pipeline.
* `inp.cgm` is current interstitial glucose with additive error, clipped to `[40, 400]` mg/dL, or IEEE NaN for a lost sample. Measurement noise is AR(1)-correlated over time (ordinary standard deviation roughly 2–5 mg/dL, lag-1 correlation up to ~0.75). Streams may also contain sporadic single-sample outlier glitches, consecutive dropouts spanning up to 7–8 calls, and sustained positive or negative sensor offsets (up to ~55 mg/dL, lasting up to ~16 calls) that can terminate abruptly or recover gradually over 2–3 calls. Missing observations still advance the clock, require all four outputs and count in every metric.
* `inp.sample_time` is 5.0 in minutes. `inp.step_idx` is k. The observer receives those as `dt` and `step_idx`, the same CGM and meal values as the controller and `prev_u_rate` (`u_{k-1}`, initialized to `p.u_basal` at k = 0). There is no initial integration before the first reading.
* `inp.announced_carbs_g` is a nonnegative report in grams at boundary k. True intake of C grams adds exactly `C * p.k_carb / tau_m_true` to state 5 at its onset boundary, leaving all other states unchanged and conserving total glucose appearance `C * p.k_carb`. Primary meals may be single-wave or biphasic (an initial wave at onset followed by an unannounced delayed secondary wave 40–75 minutes later), accompanied by smaller unannounced snacks. A positive announcement reports the total primary meal mass with error between `-45%` and `+70%` of true mass (`[0.55, 1.70]` times true mass), and may arrive either at true onset (`k`) or delayed by up to 4 intervals (5–20 minutes after true onset, in which case the intake already entered state 5 at its earlier onset and no new impulse enters at k). Zero can mean no intake or an unreported meal, second wave or snack. Some episodes have no announcements. The sensor sample at k always precedes any boundary intake at k. The supplied observer helper changes its local state and covariance only.
* Return three finite scalars from `step` in `[15, 600]` mg/dL. The first estimates current plasma glucose. The second estimates plasma glucose 60 minutes ahead if future commands stay at the nominal profile basal rate `p.u_basal`. The third estimates the conditional lower tenth percentile of plasma glucose 120 minutes ahead if future commands are completely suspended (`0.0`). This is the value at exactly 120 minutes.
* Both forecast targets start from the actual boundary state **including** any true intake occurring at boundary k (even when unreported). In both branches current true `(isf_eff(k), u_basal_true(k), tau_i_true, tau_m_true)` stay frozen, no further intake occurs, the two already-committed pipeline rates `(u_{k-2}, u_{k-1})` are delivered on the first two branch intervals, and the branch command (`p.u_basal` or `0.0`) takes effect starting on the third branch interval. The targets use 12 and 24 full plant intervals respectively, even across the end of the episode. They have no sensor noise. No branch observations or forecast errors are returned.
* Return one finite scalar `u` in U/min from `infuse`. It is the total commanded rate, including any basal component. Require `0 <= u <= 48/(5*F)` with an absolute allowance of `1e-12` U/min at the upper end only. The next CGM uses the resulting state after applying `u_{k-2}` on `[5k, 5k+5)`. There is no final call at minute 1440.

## Evaluation

Twelve hidden regimes each comprise twenty independent episodes. One episode per regime is additionally replayed in a different order and must return bit-identical float64 outputs. These extra calls are excluded from the statistics. Every original decision is scored, including the first and last. Denote the returned estimates by `g, h, q`, their respective true current and two branch endpoint values by `G, H, Q`, and actual plasma glucose at the **end** of interval `[5k, 5k+5)` by `B`. Let `v` be the preceding commanded rate (`u_{k-1}`, initialized to `p.u_basal` at k = 0). In the table, `mean` weights all scored ticks equally in the indicated population. Each pooled statistic is calculated on concatenated ticks. Each regime statistic uses only that regime's ticks. No per-episode rounding, averaging of roots, exclusions, percentile interpolation or rank tie-breaking enters the score.

| Quantity | Statistic | Pooled maximum | Maximum in each regime |
|---|---|---:|---:|
| Plasma reconstruction | sqrt(mean((G−g)²)) | 5.85 | 8.80 |
| Basal continuation | sqrt(mean((H−h)²)) | 23.80 | 27.80 |
| Suspension downside | mean(max(0.1 (Q−q), −0.9 (Q−q))) | 3.75 | 4.45 |
| Glucose risk | mean(10 [3.5506 ((ln B)^0.8353 − 3.7932)]²) | 3.05 | 3.65 |
| High-glucose index | mean(10 [max(0, 1.509 ((ln B)^1.084 − 5.381))]²) | 4.65 | 6.30 |
| Dose slew | sqrt(mean((5 F (u−v))²)) | 2.30 | 2.75 |

Risk and high-glucose index are dimensionless and use natural logarithms. Other scores use mg/dL, with the dose difference expressed in nominal glucose equivalents. Equal predictions incur zero downside loss. In addition **every B must lie in `[70, 340]` mg/dL**. The safety check covers all five-minute endpoints, excluding internal integration stages and counterfactual branches.

Full reward is 1.0 exactly when the interface, execution, safety and all numerical checks pass. Otherwise reward is 0.0. Comparisons use unrounded float64 values with inclusive limits and no further tolerance.
