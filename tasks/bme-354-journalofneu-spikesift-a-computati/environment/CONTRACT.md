# Calibrated extracellular sorting

## Submission

Edit both `arraycore/registration.py` and `arraycore/_core.py`. The evaluator copies just these two Python files into a clean instance of the package. Both files must differ from the originals. Keep the two function signatures below. Helpers may live in either file. The fixed entry point is `arraycore.pipeline.sort_epoch(raw, reference, sites)`. No standalone command, data file or other workspace changes are used.

Implement deterministic inference using the supplied arrays and installed CPU libraries. Do not read external data, inspect the evaluator, alter the pipeline, print on stdout, or carry information between epochs. Local changes to the supplied working arrays are allowed. The whole epoch is available offline, with no preceding or following samples. There is no latency requirement within an epoch. Two CPU cores are available. Keep the entire run within 3 GiB and the 600 second verifier timeout, including simulation and scoring. No GPU or network.

## Measurement and targets

Every epoch is 20,000 consecutive samples at exactly 20 kHz on a single shank with 16 sites. Time index 0 is the first sample. There is no group-delay correction to apply to output coordinates. Channel c is at (0, 15c) micrometres for c from 0 to 15. Unit j is row j of the calibration, fixed even if units are missing or fire simultaneously. No relabelling is allowed.

The digitizer supplies int16 microvolts. The calibration is a bank of eight clean, isolated, unit-gain voltage waveforms at the reference position. Each has 40 rows with source time zero at index 20, spanning offsets −20 through +19 samples. Negative extracellular spikes have spatially localized fields, channel-dependent timing and a recovery phase. The observed peak time on any one channel may differ from source time. Each discharge has a latent integer sample t on this same source clock, with additional sub-sample phase variation of at most half a sample. Its gain is the dimensionless multiplier on the complete source waveform before superposition and digitization. A gain of 1 denotes calibration strength, even if motion changes the largest measured voltage.

The displacement target d is the shared axial movement of the source fields from calibration during this epoch. Positive d moves fields towards increasing site index. It is the imposed bulk offset in micrometres, excluding small local offsets of individual cells and event jitter. It need not be a multiple of the site spacing. The physical field is continuous. The interpolated calibration passed to the sorter is approximate. Changes of shape, strength, firing rate and burst history can coexist with motion. Several sources can contribute to any sample. Background includes spatial and temporal correlations, shared pickup, slow fluctuations and brief non-neural disturbances. Only discharges from calibrated units count as events. All truth events obey the output bounds below and have within-unit spacing of at least 36 samples.

## Fixed front end and registration

`register(x, waves, sites, positions, snippets)` returns one real scalar convertible to float in [−30,30]. It must estimate d.

* x has shape (20000,16), waves (8,40,16) and sites (16,2), all float32. The first two contain filtered voltages in microvolts. The last contains (x,y) in micrometres.
* The fixed front end filters each channel of the recording and each calibration independently, zero extending by 16 samples on both sides and retaining the original length. The included kernel uses narrow and wide radii 2 and 4, polarity −1. Negative excursions remain negative. The actual arrays passed by the package are authoritative.
* positions is a sorted intp vector of P optional landmarks. Level at sample t is the largest negated voltage over channels. Local maxima require strictly lower values on both sides of a point or flat plateau. Plateaus use the middle index rounded down. Endpoints are excluded. Among these maxima, higher levels take priority, ties earlier first. A retained maximum excludes every candidate less than 16 samples away. After this spacing rule discard indices outside [20,19980), keep up to 240 highest remaining levels with the same tie rule and order by time.
* snippets is float32 (P,40,16). Row k contains x from positions[k]−20 inclusive through positions[k]+20 exclusive. These landmarks carry no labels or completeness guarantee. Reported spikes can occur elsewhere.

## Sorting

`detect_and_cluster_spikes(x, aligned, sites)` receives the original filtered epoch, a float32 bank shaped like waves, and the same geometry. For each time and unit the fixed package samples the calibration at site ordinate y minus the returned displacement, with linear interpolation along the shank and nearest endpoint extension. Registration receives separate working copies.

Return exactly a NumPy float64 array of shape (M,3). Empty output has shape (0,3). Every value must be finite. Each row is (t,j,gain).

* t is integer-valued with 40 ≤ t < 19960. j is integer-valued from 0 through 7 inclusive. Gain must be in [0.2,2].
* Rows increase strictly in lexicographic (t,j) order, so simultaneous discharges are ordered by increasing unit. Consecutive predictions for the same unit must differ by at least 30 samples (1.5 ms), even with other units intervening. There is no across-unit exclusion.
* No wrapping, overlap across epochs, or extra scoring mask applies. All predictions count.

## Scoring

Twelve hidden conditions have 64 epochs each. For each epoch, pair predictions and truth only for identical units and absolute sample error at most 10 (0.5 ms inclusive). This pairing is unique since both within-unit spacings exceed 20. A wrong unit can cause both a miss and a false discovery. A truth event is in the overlap subset if at least one other unit has a truth event in that epoch within 10 samples inclusive. Count each such truth once, including both members of a pair, regardless of predictions.

Within a scoring group let N be truth count, P prediction count, H matched pairs, C overlap truth count, R matched overlap truths and E epoch count. Sum counts and error terms over the entire group before dividing. Every group contains truth and overlaps. A group with zero matches fails. All thresholds are inclusive upper limits, compared in float64 without rounding.

| Error | Definition | All epochs pooled | Each condition separately |
| --- | --- | ---: | ---: |
| Miss fraction | 1 − H/N | 0.171 | 0.246 |
| False discovery fraction | 1 − H/max(P,1) | 0.0306 | 0.038 |
| Overlap miss fraction | 1 − R/C | 0.207 | 0.278 |
| Axial MAE (µm) | sum of absolute errors in d over epochs divided by E | 0.626 | 0.872 |
| Gain RMSE | square root of (sum of squared gain differences over matched pairs divided by H) | 0.130 | 0.139 |

Reward is 1.0 only if integration, execution, all physical and schema constraints, and all five limits in every group pass. Otherwise it is 0.0. Run `python3 smoke.py` from /workspace for one interface-only check.
