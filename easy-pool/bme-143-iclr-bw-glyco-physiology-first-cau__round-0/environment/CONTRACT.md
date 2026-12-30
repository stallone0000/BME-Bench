# Virtual pump interface

This is an in-silico engineering exercise. All limits are benchmark specifications for a synthetic model.

## Submission

The grader imports `Controller` from `controller.py`. Complete `Observer.step` in `observer.py` and `Controller.infuse` in `controller.py`. In each file preserve everything through the line `    # BEGIN implementation` inclusive, byte for byte. Replace the rest as needed. Keep both method signatures, including keyword names. You may add methods, imports and module-level helpers below those lines. Leave `physiology.py` intact.

Only those three Python files are loaded from your submission, from a clean read-only location under isolated Python 3.12. Use installed CPU libraries such as NumPy, SciPy and Numba. No other local modules, persistent caches, external data, network, subprocesses or filesystem I/O. Allow for cold imports and compilation. The verification command has a 570 s inner timeout for the full suite and a 600 s outer timeout. Keep combined memory below 3 GiB. A single process receives a sequence of fresh controllers. Module-level immutable constants and compiled functions can persist. All patient history must start fresh in each instance.

Use only the supplied profile, current and earlier observations and your own earlier commands in that episode. Outputs must be deterministic and independent of other episodes, execution timing and episode order. No inspection of the runner, other processes or test data, inter-episode learning, overriding fixed methods or changes to the execution environment. `smoke.py` checks shapes and bounds only.

## Profile and state

One constructor call starts a 24-hour episode. The arguments, in order, are body weight `bw` (kg), total daily insulin `tdi` (U/day), carbohydrate ratio `cr` (g/U), steady basal rate `basal_rate` (U/min) and three time constants in minutes, `tau_i` (each subcutaneous compartment), `tau_int` (interstitial transport), `tau_m` (each gut compartment). The constructor supplies the same `PhysioParams` object as `self.phys` in the controller and `self.p` in the observer. Treat these as fixed calibrations. All inputs are real scalars. The population covers small and large virtual patients. Broad design bounds are 25–110 kg, 12–85 U/day, 5–40 g/U, 0.003–0.035 U/min and transport times of 35–70, 5–20 and 20–55 min respectively.

The normative numerical plant is `physio_step_rk2` in `physiology.py`. The state is a float64 vector, in this order.

| Index | Physical variable | Units | Initial value |
|---|---|---|---|
| 0, 1 | Subcutaneous insulin in successive compartments relative to basal equilibrium | U | 0, 0 |
| 2 | Remote insulin action relative to basal equilibrium | U/min | 0 |
| 3 | Plasma glucose | mg/dL | 125 |
| 4 | Interstitial glucose | mg/dL | 125 |
| 5, 6 | Gut input and plasma appearance rates | mg/dL/min | 0, 0 |

The internal insulin deviations can be negative. For each interval the plant uses the absolute commanded rate, fixed `p.u_basal`, 5.0 minutes, the current effective sensitivity, `*kinetics(p)` and exactly five substeps. The code defines all integration, saturation and rounding conventions. No extra drift, pump delay, dose rounding, rescue carbohydrate or interpolation is applied. The nominal sensitivity `F = p.isf_0` is in mg/dL per U. The true sensitivity can vary between 0.70 F and 1.30 F with patient mismatch, diurnal variation and shifts during active insulin action. It is constant within each five-minute interval and hidden even during fasting. The other plant parameters match the profile.

## Sampling, meals and outputs

There are 288 decisions, indexed k = 0 through 287. Decision k is made at minute 5k from the episode origin. No prehistory is supplied. A call to `Controller.act` first invokes the observer, then passes its three forecasts to `infuse` as a tuple and saves the returned rate for the next call.

* `inp.cgm` is current interstitial glucose with additive error, clipped to [40,400] mg/dL, or IEEE NaN for a lost sample. Measurement noise is correlated over time, with an ordinary standard deviation of a few mg/dL. Sustained upward or downward sensor offsets can exceed ordinary noise by an order of magnitude and can stop abruptly. Losses can span consecutive calls. Missing observations still advance the clock, require all four outputs and count in every metric.
* `inp.sample_time` is 5.0 in minutes. `inp.step_idx` is k. The observer receives those as `dt` and `step_idx`, the same CGM and meal values as the controller and `prev_u_rate` for the preceding interval. This last value is initialized to the basal rate at k = 0. There is no initial integration before the first reading.
* `inp.announced_carbs_g` is a nonnegative report in grams at this boundary. A positive entry refers to a meal starting now and can differ from its true mass by up to 40% of true mass. Zero can mean no intake or an unreported meal. Episodes include irregular meals and smaller snacks with overlapping absorption. Some episodes have no announcements. The sensor sample precedes this boundary's intake. True intake of C grams adds exactly `C * p.k_carb / p.tau_m` to state 5 at the boundary, leaving all other states unchanged. There is no other meal forcing. The supplied observer helper changes its local state and covariance only.
* Return three finite scalars from `step` in [15,600] mg/dL. The first estimates current plasma glucose. The second estimates plasma glucose 60 minutes ahead if delivery stays at the profile basal rate. The third estimates the conditional lower tenth percentile of plasma glucose 120 minutes ahead if delivery is completely suspended. This is the value at exactly 120 minutes.
* Both forecast targets start from the actual boundary state **including** any current intake, even when unreported. In both branches current true sensitivity stays fixed, no further intake occurs, and the branch rate replaces the proposed command starting immediately. The targets use 12 and 24 full plant intervals respectively, even across the end of the episode. They have no sensor noise. No branch observations or forecast errors are returned.
* Return one finite scalar u in U/min from `infuse`. It is the total rate, including any basal component. Require `0 <= u <= 48/(5*F)` with an absolute allowance of 1e-12 U/min at the upper end only. The actual plant holds this rate on [5k,5k+5) minutes. The next CGM uses the resulting state. There is no final call at minute 1440.

## Evaluation

Twelve hidden regimes each comprise twenty independent episodes. One episode per regime is additionally replayed in a different order and must return bit-identical float64 outputs. These extra calls are excluded from the statistics. Every original decision is scored, including the first and last. Denote the returned estimates by g, h, q, their respective true current and two branch endpoint values by G, H, Q, and actual plasma glucose at the **end** of the commanded interval by B. Let v be the preceding absolute rate, initialized as above. In the table, mean weights all scored ticks equally in the indicated population. Each pooled statistic is calculated on concatenated ticks. Each regime statistic uses only that regime's ticks. No per-episode rounding, averaging of roots, exclusions, percentile interpolation or rank tie-breaking enters the score.

| Quantity | Statistic | Pooled maximum | Maximum in each regime |
|---|---|---:|---:|
| Plasma reconstruction | sqrt(mean((G−g)²)) | 4.62 | 6.90 |
| Basal continuation | sqrt(mean((H−h)²)) | 22.8 | 27.5 |
| Suspension downside | mean(max(0.1 (Q−q), −0.9 (Q−q))) | 2.14 | 2.81 |
| Glucose risk | mean(10 [3.5506 ((ln B)^0.8353 − 3.7932)]²) | 2.40 | 2.99 |
| Dose slew | sqrt(mean((5 F (u−v))²)) | 1.90 | 2.25 |

Risk is dimensionless and uses natural logarithms. Other scores use mg/dL, with the dose difference expressed in nominal glucose equivalents. Equal predictions incur zero downside loss. In addition **every B must lie in [85,315] mg/dL**. The safety check covers all five-minute endpoints, excluding internal integration stages and counterfactual branches.

Full reward is 1.0 exactly when the interface, execution, safety and all numerical checks pass. Otherwise reward is 0.0. Comparisons use unrounded float64 values with inclusive limits and no further tolerance.
