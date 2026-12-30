# Wrist reconstruction contract

## Scope and execution

Each case is an independent, uninterrupted wear excerpt from an already selected sleep window. Its calibrated, bed-free specific force at the wrist is the target X. This includes gravity, respiration, fine tremor, changes of posture and translational movement. All frames are eligible. No sleep classification, nonwear inference, patient identification or scoring across nights is needed.

Implement both functions below in their existing files. Both files must change. Additional Python helpers may be added under `wrist/`. Keep the original bytes of `__init__.py`, `pipeline.py`, `filter.py`, `movements.py`, `local_.py` and `utils.py`. These files provide the shared measurement operators and are checked before import. The only entry path is `wrist.pipeline.process`. The two functions run in order in one Python worker, reused for multiple independent cases. Make each result deterministic and independent of previous calls. Full-record, two-sided processing is allowed. Each record starts a new clock and has no adjacent samples outside its endpoints.

Use only the arguments and local numerical libraries. No network, external data, verifier access, changes to the execution machinery, module shadowing, or inter-record state. Leave standard input and output to the harness. Use stderr for optional diagnostics. Python 3, NumPy, SciPy and pandas are installed. Budget for two CPU cores, 3 GiB total working memory including the verifier, no GPU and 600 s for the whole verification. The verifier checks a 580 s internal budget including generation and scoring, and the sum of verifier and worker peak RSS must be at most 3072 MiB. After the final recording, repeating the first case must reproduce both returned arrays within 1e−12 maximum absolute entrywise error. The small `smoke.py` example only checks interfaces.

All inputs are finite float64 NumPy arrays. Return finite real floating arrays of the specified shapes, evaluated after conversion to float64. Array indices begin at zero. Coordinates are the device's right-handed x, y, z axes, with y longitudinal along the forearm and z normal to the watch face. Keep axis order, signs and handedness throughout, including during a roll. One g denotes standard gravity and 1 mg equals 0.001 g. At rest the gravity vector has length one g.

## Field calibration

`wrist/calibration.py` must provide `calibrate(epochs) -> C`.

* `epochs` has shape (M, 7). Each row describes a separate 10 s interval from the same device. Columns are mean raw x, y, z in g, corresponding within-interval sample standard deviations in g (divisor count minus one), then mean temperature in degrees Celsius. These are unordered summaries, independent of the sleep excerpt. There are 200 to 800 rows with broad pose and temperature coverage. Most represent rest in arbitrary orientations. Means have small measurement errors and some intervals contain movement, including low-variance contamination. No orientation labels are available.
* The ideal sensor response to physical vector x at temperature T is `raw = A @ x + b + k*(T-30)`. Here A is constant, symmetric positive definite, with eigenvalues between 0.85 and 1.15. Cross-axis sensitivity is possible. Per-axis absolute bias at 30 °C is below 0.1 g and absolute temperature slope is below 0.01 g/°C. Temperatures lie in [20, 40] °C. The target frame has no arbitrary residual rotation.
* Return C of shape (3, 5). The pipeline applies `C @ [raw_x, raw_y, raw_z, 1, T-30]` to every sleep sample. The first three columns form the linear correction, followed by additive intercept in g and additive thermal slope in g/°C.

## Reconstruction

`wrist/resampling.py` must provide `restore(time, calibrated, bed) -> Y`.

* `time` has shape (N,), strictly increasing seconds on the reference clock. `calibrated` has shape (N, 3) and contains the pipeline's corrected wrist measurements at those exact times. Clock jitter and missing packets are already reflected in the timestamps. No duplicates, implicit delay or offset corrections apply. Nominal wrist rates are 80 to 120 Hz. Occasional gaps span multiple sample periods. Raw wrist values before calibration have a ±8 g range and 1/4096 g resolution, with additive sensor noise and occasional isolated impulsive faults on individual axes.
* `bed` has shape (P,) and is the scalar bed excitation in g. Index i corresponds to i/100 seconds, with zero prehistory. The first and last wrist timestamps are exactly 0 and (P−1)/100 s. Scored excerpts span 10 to 45 minutes. Return Y of shape (P, 3) on **every** bed tick, inclusive of both endpoints. Do not use a sample count inferred from the nominal wrist rate. Fill missing observations as part of the estimate. There are no prescribed interpolation or internal boundary rules for the estimator.
* The bed channel measures an external disturbance, independent of voluntary wrist activity. It can contain both broad excitation and drifting narrow spectral lines inside the movement band. The wrist measures the sum of X and transmitted bed acceleration before device effects. At tick i the causal response can use bed[i−j] for integer lags j from 0 through 15 inclusive (150 ms), with bed[k] equal to zero for k < 0. Its vector response in device coordinates contains a strap-fixed component and a component linear in the current unit gravity direction. The coefficients of each component are fixed per lag for one recording. Gravity direction and the shared smoothly varying scalar contact strength are evaluated at tick i for all lags. No numerical gain interval is prescribed. Postural turns can coincide with genuine bursts. Off-grid wrist measurements sample the combined continuous waveform, represented by cubic spline interpolation through its 100 Hz values with not-a-knot boundaries. No physical bed contribution belongs in X.

## Fixed measurements

For any trace Z, let F(Z) and B(Z) be the signal and movement mask produced by `wrist.pipeline.analyse`. These definitions specify scoring only. The public implementation is authoritative on floating-point behavior.

* F uses the supplied fourth-order 0.8–20 Hz bandpass at 100 Hz, in second-order sections applied forward and backward along time, independently per axis. SciPy's odd extension has 27 samples at each end. After filtering, the first and last 200 rows are set to zero. These rows remain in all means and denominators where applicable.
* The detector operates on the vector magnitude of F. A hit strictly exceeds the larger of 0.1 g and the record mean magnitude plus its population standard deviation (divisor P). The threshold is computed separately on each trace before any rounding. Every tick is marked worn and within one inclusive sleep interval. Consecutive hits at most 100 ticks apart belong to the same group, including intervening ticks. Each group spans its first through last hit inclusive. Retain spans of 50 through 5000 ticks inclusive. Their union is B. Fewer than two hits gives an empty mask. The returned bout pairs use inclusive start and exclusive stop. Each reference contains retained bouts and quiet ticks.
* For a retained reference span I, define R(Z,I) as the square root of the mean over I of the squared Euclidean length of F(Z). This is the supplied local RMS magnitude feature. The same reference spans are used for both traces even if Y misses a bout entirely.

Let D = 1000 × (F(X) − F(Y)), M = B(X), H = B(Y). Norms below are Euclidean vector lengths. All means are arithmetic. Compute the five errors separately for each recording.

| Error | Definition | Pooled maximum | Each regime maximum |
| --- | --- | ---: | ---: |
| Quiet (mg) | Mean norm of D on ticks outside M | 2.48 | 2.84 |
| Active (mg) | Mean norm of D on ticks in M | 6.00 | 7.55 |
| Detail (mg per tick) | Mean norm of D[i] − D[i−1] over i from 1 through P−1 with both ticks in M | 3.25 | 4.32 |
| Energy (mg RMS) | 1000 times mean absolute difference between R(X,I) and R(Y,I), each reference span counted once | 0.47 | 0.80 |
| Extent (%) | 100 times count of ticks where M and H disagree divided by count of ticks in M | 0.43 | 1.42 |

The hidden suite has 12 acquisition and motion regimes, each containing two independent recordings. A regime score is the mean of its two recording scores for each error. Pooled scores are unweighted means of the 12 regime scores. Apply every limit with ≤ and no rounding.

## Mandatory physical checks

For every recording, including the unmasked endpoints, all of the following must hold.

* Maximum entrywise absolute difference between the linear correction and its transpose is at most 1e−8. Its eigenvalues (NumPy `eigvalsh`, lower triangle) lie in [0.75, 1.25].
* At each of 23 and 37 °C the verifier applies the ideal device response to each of the six signed Cartesian unit vectors, without noise or quantization. After applying C, the largest vector error over these twelve probes is at most 4 mg.
* No row of Y has norm above 4 g. The mean norm of X[i] − Y[i] over **all** ticks before filtering is at most 0.010 g.

Reward is 1.0 only when all interface, integrity, physical, pooled and regime checks pass. Any failure gives 0.0.
