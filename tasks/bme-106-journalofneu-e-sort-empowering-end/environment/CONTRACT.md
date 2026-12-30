# Extracellular recording contract

## Acquisition and calibration

A session tracks K = 6 distinct neurons on C = 16 simultaneous electrodes at 32,000 samples/s. All indices are zero based. A sample lasts 31.25 µs. Voltages are signed microvolts relative to baseline. Sessions are independent. Each one starts with a stationary reference collection and continues with an unlabeled recording. The readout is offline and may use all retained clips of that recording.

The data are deterministic synthetic extracellular potentials. Each unit has a characteristic multichannel waveform, with a dominant negative phase, weaker return phases and small differences in timing across nearby contacts. The phases are smooth, roughly Gaussian in time. Spatial amplitude falls smoothly with distance from localized sources with finite radii, approximately as an inverse power. Troughs and returns can have different spatial centers. Time zero denotes the center of the dominant negative component at the source. The most negative sampled voltage need not be there.

Reference examples have nominal alignment to the nearest sample. They include amplitude variability, background and sometimes other units. The clean target is the isolated nominal-amplitude waveform at the reference position with zero fractional time offset. In the subsequent recording, positions can move along the depth axis, together or independently. The measured signal includes additive spike overlaps, varying noise with temporal and cross-electrode correlation, and intermittent non-neural transients. A reference identity is preserved throughout, even if its strongest contact changes. Every neuron in the recording has a reference class. No label permutation is allowed.

All input arrays are NumPy arrays, float32 except for the int64 sample indices. Treat them as read-only. The calibration stage runs first.

`dataset.Calibration(examples, noise, geometry).estimate()`

* `self.examples[K,S,96,C]` contains S labeled clips per unit, 5 ≤ S ≤ 15. Position 48 is that unit's event time. Labels are the first-axis indices.
* `self.noise[128,96,C]` contains background-only windows from the reference collection.
* `self.geometry[C,2]` gives contact coordinates (lateral, depth) in µm, with increasing depth along the probe. The two contacts of each row are in increasing lateral order, rows in increasing depth order.
* Return a finite float32 NumPy array `templates[K,60,C]` of clean reference voltages. Time index 29 represents time zero, so the offsets are −29 through +30. Amplitudes, signs and timing matter. This array is measured directly and passed to the readout.

## Target recording

`model.Target(K)(templates, noise, geometry, samples, centers, clips, features)` calls your `forward` with the calibrated array, the same background and coordinates, and the following session data.

* `samples` is an integer recording length, at most 128000. Valid sample indices run from 0 through samples − 1.
* `centers[N]` contains strictly increasing absolute candidate sample indices with 48 ≤ center ≤ samples − 48. N can differ between sessions. The detector can return multiple candidates for one event, one for several events or background alone. A true event can also be missed by acquisition.
* `clips[N,96,C]` contains the original voltages at `centers[i] + j - 48` for j from 0 through 95. Clips may overlap. Samples outside the clips are unavailable.
* `features[N,48]` gives the fixed source network's spatial activations on each clip's central 60 samples (indices 19 through 78). Its source task was to identify spike-bearing windows across units. It carries no target identity labels. The inherited head starts fresh for each session.
* Return finite float32 NumPy logits of shape `[N,33,K]`. Index `[i,j,u]` provides evidence for unit u at sample `centers[i] + j - 16`. Several units may be active at once. There is no separate background channel.

The fixed functions in `utils.py` define acquisition and decoding. For each absolute sample and unit the decoder takes the maximum sigmoid probability over all covering output slots, or zero if uncovered. For each unit independently the decoded score at sample t is the sum of these probabilities at t + d weighted by (9 − |d|)/9 for integer d from −8 through +8, with zero outside the recording. A detection occurs at **every** interior sample whose score is at least 1.8 and at least both immediately neighboring scores. This includes ties. The decoder runs on CPU in float32. There is no automatic refractory correction.

## Hard requirements and scoring

Two detections of the same unit must be separated by **at least 32 samples**. This limit applies to the final decoded events, including any ties or repetitions across overlapping clips. Simultaneous events from different units are allowed. Any violation, malformed output, nonfinite value or execution failure earns zero.

A detection matches a true spike of the same unit if their absolute time difference is **at most 6 samples**. True spikes within a unit are at least 32 samples apart. With the refractory requirement, matches are unique. A wrong identity gives no credit. All ground truth counts, including spikes without a candidate, contribute.

Let G be the number of true spikes, P the number of detections and M the number of matches. Let B count true spikes that have at least one true spike of a different unit within **12 samples inclusive**. Count both members of a close pair and count each spike only once. H counts the matched members of B. Let D be the sum of absolute timing differences over matches in samples. For waveform estimates T and clean targets R let E be the sum of squared entrywise differences and Q the sum of squared entries of R. Each session has B > 0 and Q > 0.

The evaluator uses the following inclusive upper limits. It computes each pooled error from the sums of its underlying quantities over the entire suite. For instance, pooled waveform error is the square root of total E divided by total Q under the radical. Every session must also satisfy every limit in the final column.

| Error | Definition | Pooled | Each session |
|---|---|---:|---:|
| Relative waveform error | √(E/Q) | 0.130 | 0.170 |
| Miss fraction | (G − M)/G | 0.0595 | 0.124 |
| False discovery fraction | (P − M)/P, or 1 if P = 0 | 0.0165 | 0.040 |
| Overlap miss fraction | (B − H)/B | 0.093 | 0.188 |
| Mean absolute timing error | D/M, or 7 if M = 0 | 0.540 | 0.650 |
| Event set error | (G + P − 2M)/(G + P − M) | 0.0745 | 0.133 |

Reward is 1 only when both sets of limits and all hard requirements hold. Otherwise it is 0. Metrics use float64 accumulation and unrounded comparisons.

## Submission boundaries

Change only the portions **after** the `# EDIT BELOW` lines of `dataset.py` and `model.py`. Preserve both prefixes through those lines byte for byte. Include any imports and helpers you need in the editable portions of these two files. The fixed source weights and `utils.py` are checked byte for byte. No other submitted files are used. Keep the indicated class names and implement both methods.

Grading uses two separate persistent Python processes, one per stage, with fresh class instances per session. The only information passed from calibration to readout is the waveform array. Use only the listed inputs for each session. Do not transfer information through process state, files, external services or other channels. The processes have read access to the two modules and installed runtime libraries. The scorer owns the original recordings, labels, frozen network and final decoder. Attempts to access private data or modify grading are out of scope.

Use deterministic CPU code with the installed Python 3 numerical stack. Network and GPU access are unavailable. Allow for 12 sessions in one invocation, two CPU cores, one library thread per worker and a 3 GiB total memory budget including the driver. The inner verifier limit is 550 seconds including startup and scoring, within a 600 second outer timeout. Runtime carries no score. Run `python3 smoke.py` locally for one small interface check. It uses artificial impulses and makes no performance assertions.
