# Streaming field recovery and planar motor decoding

## Recording protocol

Twelve hidden sessions represent different acquisition and movement conditions. Each session has eight intact calibration windows and six new test windows. An array, its motor tuning and the units are shared within one session. No session identifier, electrode health trace, movement cue or test label is available. A session is independent of all others.

Each window has 500 consecutive frames at exactly 100 Hz. Frame 0 is time zero and frame 499 is 4.99 s. All channels and velocity components at index t are synchronous. No delay adjustment, interpolation, missing ticks, overlap, extra context or unscored warmup occurs. Test windows occupy six independent parallel lanes with simultaneous t. A lane remains in the same row throughout a window. Reset all histories at each new session. There is no pre-window signal. The provided context utility repeats frame 0 to the left within each calibration window. Internal state initialization is otherwise your choice.

Signals represent low-frequency intracortical fields on the acquisition grid. Columns 0 through 95 are fixed contacts, arranged in twelve contiguous banks of eight. The intact signal uses a common average reference followed by contact-specific centering and scaling in calibration units. Scaling uses population standard deviations, carried unchanged to test. All 96 contacts are physical. There is no padded channel. The intact target includes local neural variability. Each velocity row is (x,y), right and up positive, zero at rest, scaled separately per axis by its calibration population standard deviation without subtracting a mean. Both outputs are dimensionless.

The phantom combines directionally tuned fields with different temporal relationships to movement, speed modulation, slow shared activity, oscillatory bursts and local variability. Reaches can change direction, duration and curvature and include holds. Deployment adds time-varying sensitivity, offsets, common reference pickup, bank disturbances, contact noise, transients, stuck readings and loss of groups of channels. Loss appears as NaN. Finite observations can also be corrupted. The mix and severity vary within and across windows. There are no infinities in input. At least one contact is finite at every tick.

## Integration and clocks

Implement both classes below their respective `# EDIT BELOW` markers. Only replace those two suffixes. The modules, including both prefixes through the markers, the other core sources and the weights are fixed. Both starter suffixes must change. A standalone entry point is never called. Put any helpers and imports in the suffixes. Python 3 and the installed CPU scientific libraries are available. The harness imports both modules in isolated processes, one process per stage, and constructs a new instance per session. Use only instance state and the supplied arrays for session data. Do not communicate between workers, access evaluator data, inspect process state, write to stdout, modify the harness or load external resources. Only the shipped frozen weights may be used as model assets. Seed any randomness locally and return deterministic results.

All supplied arrays are NumPy float64. Batch is the integer 6. An output must be a finite real floating NumPy array with exactly the indicated shape. Components at the limits are allowed. These are acquisition and actuator bounds for the simulation.

1. In `core/encoder.py`, construct `Recovery(calibration, batch)`. Calibration has shape (8,500,96), ordered by window, frame and contact. This stage has no velocity labels. Each of 500 `step(observed)` calls receives (6,96). Return (6,96) intact field estimates for the current tick with every component in [−6,6]. Repair every contact including missing ones.
2. In `core/probe.py`, construct `Readout(calibration, velocity, batch)`. The first argument contains the same clean calibration values and the second has shape (8,500,2) in matching order. Each of 500 `step(restored)` calls receives only the (6,96) output of the first stage for that tick. Return (6,2) velocities for that tick with every component in [−5,5].

Calls are serialized in increasing t for each stage. The evaluator commits each output before providing the next input to that stage. All six current rows and their histories are available. No future test sample, later window, revised output or end-of-window flush can be used. Test values travel as binary64 between stages. No method-specific padding, smoothing, lag or tie-breaking rule applies to estimates.

## Evaluation

An independent copy of `Encoder.load().embed` runs on two distinct test windows chosen uniformly without replacement per session by a fixed private seed. It processes each complete window from reset with the supplied weights in evaluation mode, float32, zero left context for temporal convolutions, channel attention through the current tick, position indices 0 through 499 and no channel mask. It returns 256 final normalized features per frame, promoted to binary64. This audit uses identical indices for intact and repaired streams. All other scores use every test window.

Let X be intact field, R repaired field, V true velocity, Y estimated velocity and E = Y − V. RMS means the square root of the unweighted mean of squared scalar entries over the indicated set, pooling lanes, ticks and components within a session. The sets are nonempty. Lower is better on each metric.

* Missing error is RMS of R − X where the observation is NaN.
* Live error is RMS of R − X at all finite observations, including unmarked faults.
* Feature loss is 1 minus mean frame cosine between the two encoder outputs. Cosine is dot product divided by the product of Euclidean norms. A zero norm fails.
* Motor error is sqrt(1 − mean of the two per-axis R² scores). For axis j, R² is 1 − sum(E_j²)/(sum((V_j − mean(V_j))²) + 1e−8). Use `core.probe.r2_axes` on window-major flattened arrays, with float32 operations inside the utility. All other metric arithmetic uses float64.
* Slow error is RMS of E over frames where the Euclidean norm of V is at most 0.75.
* Change error is RMS of E[t] − E[t−1] over t = 1 through 499, separately differenced within each lane. Units are velocity increments per tick without division by the sample period.

Each pooled value is the arithmetic mean of the twelve session scores. Each session must also meet every individual cap. Comparisons use unrounded values, inclusive, with no tolerance.

| Metric | Pooled maximum | Session maximum |
|---|---:|---:|
| Missing error | 0.320 | 0.350 |
| Live error | 0.285 | 0.313 |
| Feature loss | 0.0133 | 0.0179 |
| Motor error | 0.238 | 0.272 |
| Slow error | 0.1225 | 0.151 |
| Change error | 0.0280 | 0.0340 |

Reward is 1 only if both stages run successfully and every structural, numeric, pooled and individual check passes. Otherwise it is 0. Use at most two CPU threads, no GPU and keep total working memory including verification within 3 GiB. The verifier timeout is 600 seconds. Timing does not earn points.
