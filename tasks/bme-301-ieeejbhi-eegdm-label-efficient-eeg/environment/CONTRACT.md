# Offline discharge reconstruction

## Deliverable and call sequence

Only edit the section starting at `    # Downstream extension` in `model/classifier.py` and the contents of `model/decoder.py`. Keep the marker and the prefix above it intact. Helpers may be defined in these two locations. Keep the supplied method and function signatures. The grading process runs from `/workspace` on two CPU cores, without network access. Python modules are imported once. No script entry point or output file is read.

Each call represents one subject. In order, the evaluator invokes

```python
features = encoder.pool.fuse(tokens, maps, prototype)
prediction = model.decoder.reconstruct(features, maps, prototype)
```

Here `encoder` is an instance of `encoder.Encoder`. Its pool is the existing `LatentActivityReducer`. Implement the subject-specific representation inside its `fuse` method and consume the result in `reconstruct`. The intermediate type and dimensions are your choice. Both calls receive the same calibration values, possibly as separate copies. Treat inputs and the frozen network as read-only. You may evaluate the supplied encoder on your own synthetic signals.

Use any part of a subject's batch jointly. Epochs are independent snippets in arbitrary order. There is no temporal continuity between rows and no causal restriction within them. Use no information from earlier subjects, call indices, seeds, filesystem probes, grading code or other processes. Input-independent computations may be cached. Use deterministic algorithms and fixed local seeds. No external models, training data, subprocesses or persistent writes. Leave no extra workspace files. The verifier ignores Python bytecode caches. Use at most two computation threads. The verification process has a 3 GiB peak resident memory limit and a 1,170 second wall time limit from verifier initialization through the final workspace check, including feature extraction and all probes. A process watchdog at 1,185 seconds includes interpreter startup. The outer 1,200 second budget allows for cleanup and result writing.

## Arrays and physical coordinates

All inputs are finite NumPy arrays. All indices start at zero. The graded batch size B is 16. Interface probes also use B = 1.

The output must depend on the tokens. For an active single epoch and the encoding of a zero-voltage trace with the same calibration, at least one output sample must change by more than 0.001 µV. Repeating an identical batch before and after another subject must agree to within 0.0001 µV at every sample. A batch may also be entirely inactive. These probes check the interface, input integrity, reproducibility, sensitivity and output bounds. They do not enter the error ratios.

* `tokens` is float32 with axes (B, 3, 250, 2, 8, 8), in order of epoch, residual layer in forward order, pool, statistic, scalp lead and gate unit. Statistics 0 and 1 are the mean and sample standard deviation (divisor 3) of the dimensionless sigmoid gate. There is no rescaling. Pool p uses raw-grid indices 4p through 4p+3 inclusive, with no padding, gaps or overlap. Each index n denotes n/200 seconds in the five-second interval [0,5). The nominal pool center is (4p+1.5)/200 seconds.
* The frozen transform in `encoder.py` is authoritative. Its callable accepts (B,8,1000) voltages in microvolts. Each lead is scaled by 1/100, companded outside unit magnitude and encoded over one entire epoch at step index 1 without noise injection. The learned temporal filters are bidirectional, with zero exterior input per layer. In the two-sided kernel, forward index 0 acts at the current sample and reverse index 0 at the next sample. Each layer has its own direct term. Pool statistics are taken after temporal processing. They are not raw voltage measurements.
* `maps` is float64 (8,2). Columns 0 and 1 give the nominal signed scalp voltage per unit left and right source voltage, respectively. Each column has maximum absolute value 1. Rows follow token lead order, left anterior to posterior followed by right anterior to posterior, four leads per side. Voltages share a recording reference. Do not change the reference of the required output.
* `prototype` is float64 (2,101). Each row is one isolated calibration morphology of unit absolute peak, in the corresponding source's signed coordinates. Index 32 is the nominal negative spike center. Index i has offset (i−32)/200 seconds. The snippet is a calibration example only. No continuation or padding of it is prescribed. Its scale, timing and shape are indicative, not exact constraints on future events.
* Return a NumPy ndarray of float32 or float64 with shape (B,2,1000), in microvolts, on the original sample grid. Entry (b,s,n) estimates the signed sum of all target discharges at source s in epoch b, before projection, recording artifacts and clipping. Exclude background and all other sources. An inactive source has zero target. Return exactly the observed interval, without time shifts, baseline offsets, permutations, sign flips or gain fitting by the evaluator.

## Acquisition domain

Sensor voltages combine the two volume-conducted sources, spatially correlated colored background, waxing rhythms and transient contamination. Voltages reaching the encoder are within ±240 µV. Each batch has its own nominal maps, waveform pair and nuisance fields. Actual lead sensitivities can drift and differ from calibration. Contact loss can suppress part of a lead. Disturbances include ocular activity, pulse pickup with a recurring scalp pattern, muscle bursts and electrode jumps. Their timing and spatial distributions are unknown and they may coincide with target discharges.

An active epoch can contain several discharges on either or both sides, including near-synchronous bilateral activity and short same-side bursts. A new spike can begin during the preceding rebound. Overlapping contributions add with their signs, including in weak epochs. Event centers can fall between samples. The target is the resulting waveform evaluated at the specified sample instants, with no snapping to a pool center. The main deflection is negative with a slower positive rebound. Expect peak magnitudes on the order of tens of microvolts, spike durations on the order of tens of milliseconds and rebounds lasting a fraction of a second. Duration, rebound strength and relative delay vary even within a subject. Scoring includes faint activity and completely inactive epochs. Neither event counts nor activity labels are supplied. No raw test trace or paired test voltage is available.

## Scoring

There are 12 hidden acquisition regimes, each with 8 independent subjects. For each regime concatenate all subject rows and call the returned and true arrays P and Y. Score in float64 without rounding. Let N be the Euclidean norm over all entries, with no demeaning. Define K elementwise as the closest value to P in the closed interval between zero and Y. Thus K = 0 wherever Y = 0. Let D be the forward difference along time, sample n+1 minus n for n = 0 through 998, without padding or division by time. Let S be the centered 21-sample arithmetic mean over n−10 through n+10, with zeros beyond each epoch and fixed divisor 21. Neither operator crosses an epoch boundary. W selects complete weak epochs, defined below. Weak activity measures total reconstruction error there, including spurious activity on the quiet side. Weak loss separately measures how much of the true deflection is missing there.

| Error | Per-regime formula | Mean ceiling | Any regime ceiling |
|---|---|---:|---:|
| Lost deflection | N(K−Y) / N(Y) | 0.268 | 0.333 |
| Extraneous voltage | N(P−K) / N(Y) | 0.228 | 0.282 |
| Slope | N(D(P−Y)) / N(DY) | 0.441 | 0.516 |
| Slow component | N(S(P−Y)) / N(SY) | 0.342 | 0.408 |
| Weak activity | N((P−Y)[W]) / N(Y[W]) | 0.564 | 0.646 |
| Weak loss | N((K−Y)[W]) / N(Y[W]) | 0.400 | 0.466 |

An epoch is weak exactly when the maximum absolute Y over both sources and all its samples is greater than zero and at most 52 µV. Both sides are included, even if only one is active. All denominators are positive. Each mean is the unweighted arithmetic mean of the 12 per-regime ratios. There is no event matching, peak selection or tie-breaking. Each maximum applies independently to all 12 rows.

Reward is 1 only if every mean and every individual ratio is at or below its ceiling, all calls respect the interface and all outputs are finite with absolute voltage at most 130 µV and absolute adjacent-sample difference at most 65 µV within each source and epoch. The workspace, determinism, sensitivity, input integrity and resource checks are mandatory. Equality passes. Any failed condition yields 0. There is no postprocessing or partial credit.
