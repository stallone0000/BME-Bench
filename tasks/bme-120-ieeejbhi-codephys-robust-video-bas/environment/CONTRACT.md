# Pressure challenge measurement contract

## Sampling and deadlines

Each independent run records the same tissue phantom and passive optical references for three consecutive blocks. A block contains 300 frames at 30 Hz. Local index t runs from 0 through 299. Frame t of block e occurs at (300e+t)/30 seconds. Indices start at zero. All samples count, including missing frames.

| e | Pressure command | Map due at the end of this block |
|---|---|---|
| 0 | Unloaded throughout | B, the unloaded pulsatile gain |
| 1 | Unloaded, then a single step to sustained pressure | L, the equilibrium pulsatile gain under full pressure |
| 2 | Starts under pressure, includes repeated release and reloading | R, twelve times the fraction of the compression state lost in one second of uninterrupted release |

Every block also requires its own 300-sample drive waveform. The entire current block is available. There is **zero lookahead across blocks**. The next video and telemetry are sent only after the current logits, gain readout and waveform input are committed. They cannot be revised. The physical compression state persists across deadlines. Both filters defined below reset at block boundaries.

## Public interface

Edit the bodies between the existing `# BEGIN SUBMISSION` and `# END SUBMISSION` markers in `spatial.py` and `pulse.py`. Keep the marker lines and all bytes outside them unchanged, with one pair per file. Preserve `bench.py` and `calibration.npy`. These four files must be regular files. The verifier checks protected bytes by SHA-256. You may add Python helpers under `/workspace` and import them in either body.

For each run the harness creates a new `WeightMapGenerator`. It calls `measure(self, rgb, reference, response, lag)` once per block in order. The following arrays are read-only. Additional state on the spatial object may persist within the run.

| Input | NumPy dtype and shape | Meaning |
|---|---|---|
| rgb | float32 (300,8,8,3) | Linear relative tile intensities in RGB order on a 12-bit grid in (0,1]. A whole missing frame has NaNs everywhere. |
| reference | bool (8,8) | True at 16 passive patches. The other 48 sites are tissue. The registered grid and mask are fixed for the run. |
| response | float64 (3,) | Positive density response s in RGB order, with green equal to 1. |
| lag | float64 (300,) | Camera persistence in [0,1), initially zero. |
| self.epoch | Python int | e from the table above. |
| self.command | float64 (300,) | Binary pressure command u, 1 for compression, 0 for release. |
| self.hold | float64 (300,) | Pulse filter retention in [0,1), initially zero. |
| self.blur | float64 (300,) | Fraction b in [0,0.1] transferred to each adjacent sensor site. |

1. Return `(traces, logits)` from `measure`. The internal feature buffer `traces` has shape (300,8,8) with semantics of your choice. The spatial `logits` have shape (8,8).
2. `bench.read_map` applies the supplied spatial module in float32 with one logit plane. Tissue gain equals twelve times its sigmoid gate. Reference gains are set to zero. The resulting map is the report for this block.
3. `PulseCodec.estimate(self, traces, gain, lag)` receives float64 arrays in that order, where gain is the current report. Return a (300,) array x. Require 1e−6 ≤ std(x) ≤ 1e6 and max |x| ≤ 1e7. The same codec object may be used throughout the suite.
4. All three returned arrays must be plain finite NumPy float32 or float64 arrays with exactly the specified shapes. The harness promotes them to float64. Keep all calibrated parameters unchanged.

For local calls, `bench.apply` accepts epoch, command, hold and blur as keyword arguments and defaults to block zero with zero telemetry. It returns logits and x. Use the same spatial object for successive blocks of a run.

## Physical targets

All densities are in thousandths of natural-log optical density. B and L are in density units per standardized drive unit. R is dimensionless. **On every tissue site require 0 < L ≤ B < 12 and 0 < R < 12**, including after float32 readout. Passive sites have three zero reports. B, L and R are fixed within a run.

The clean pulse p has zero mean and unit population standard deviation separately over each block, including missing times. Positive drive increases absorption. Its varying fundamental is in the 40–180 bpm band. Waveform asymmetry, harmonics and respiratory modulation are part of the target. There is no alignment, phase, sign or offset correction in grading.

The tissue compression fraction q starts at zero before block 0. At each frame update q separately on each tissue site using its previous value, including the last value of the previous block when applicable. For u = 1 the new value is 1 + (q − 1) exp(−1/6). For u = 0 the new value is q (1 − R/12)^(1/30). At the same frame the filtered drive is v = hold[t] v_previous + (1 − hold[t]) p[t] with v_previous initially zero in each block. The target tissue density field is

    A[t] = ((1 − q) B + q L) v − 32 q

using the updated states. A is zero on references. The term −32 q is a calibrated shift in baseline absorption. The gain and baseline shift share the same state. This is a synthetic engineering phantom with no patient performance claim.

## Camera model

Tile rows increase downwards and columns to the right. Centers span −1 to +1 uniformly on each axis. For every site, before camera persistence, the density vector is

    D = N (1,1,1) + (A + I + d) s + C ((1,0,−1) + β s).

N is achromatic variation. I is a time-dependent spatial polynomial of total degree at most two, including a possible row-column term. d is slow local drift below 0.2 Hz. C is a local reflected-color change, possibly correlated across sites. β is a site coefficient fixed within a block in [−1,1]. Interference can overlap the pulse band. The references experience the same types of nuisance. Baselines, response and disturbances can change between blocks.

1. Recorded density is lag[t] times the previous recorded density plus (1 − lag[t]) times D, channel by channel. The initial previous density is zero. Relative intensity is an unknown positive per-block, per-site, per-channel constant times exp(−recorded density / 1000).
2. Partial occlusions and reflections can mix other colors into these linear intensities, including on adjacent tiles or passive patches. Let J denote the resulting intensity.
3. At each site i the optical footprint gives J_i + b[t] sum over neighbors j of (J_j − J_i). Neighbors share an edge within the grid. There is no wrap or exterior contribution. This redistribution conserves the sum of each color before noise.
4. Signal-dependent sensor noise is added. Intensities are multiplied by 4095, rounded to nearest integer with ties to even, clipped to [1,4095], then divided by 4095. Entire frames can be lost in bursts after acquisition. No other corruption flags are supplied. All physical states and telemetry advance during loss.

## Fixed readouts and scoring

The parent independently recomputes the spatial readout and requires exact equality with the gain used by the worker. It applies `bench.read_signal` to x. This standardizes the input, runs the calibrated model in float32, and standardizes the decoded waveform to obtain y. The pre-standardization decoder output must be finite with standard deviation at least 1e−6. Standardization subtracts the arithmetic mean and divides by population standard deviation over all 300 samples. The supplied source defines the network, padding, strides, and exact operations. There is no temporal wrap. Nearest-code ties choose the first bank row.

Let i denote the 75 selected indices, j the corresponding indices when the same readout receives p, and K the complete 64 by 16 `instrument().codebook.weight` bank converted to float64. The waveform target remains p. Evaluate the field formula again on all 900 frames using the three submitted maps and y in place of B, L, R and p. Use the original commands, hold and initial conditions, including the continuous q across blocks. This gives the predicted field Â. Both fields are evaluated before camera effects.

For local rate use seven windows with starts 0, 30, 60, 90, 120, 150 and 180 in each block. Take 120 consecutive samples starting at each start, subtract their mean, multiply by `numpy.hanning(120)`, append zeros to length 18000 and take the real FFT. The lowest bin k maximizing squared magnitude among bins 400 through 1800 inclusive gives k/10 bpm. Let r be the seven rate differences between y and p.

Use float64 for errors after model operations. RMS is the square root of the arithmetic mean of all squared entries. std uses population variance. diff is the forward first difference within the block without wrap. All limits are inclusive, without rounding.

| Block error | Definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Waveform | RMS(y − p) | 0.130 | 0.1515 |
| Slope | RMS(diff(y − p)) / RMS(diff(p)) | 0.281 | 0.3350 |
| Local rate | Mean absolute r in bpm | 0.070 | 0.0922 |
| Codes | RMS(K[i] − K[j]) / std(K), denominator over the whole bank | 0.124 | 0.1444 |
| Map | RMS gain error on tissue sites, in density units per drive unit, as defined below | 0.048 | 0.0758 |
| Tissue field | RMS(Â − A) across the 300 times and 48 tissue sites in density units | 0.590 | 0.6900 |

For the map error, use the reported map minus its target in blocks 0 and 1. In block 2 use (reported R − true R) × (true B − true L) / 12 at each tissue site. This is the error in pulsatile gain restored in one second after release from full compression, evaluated at the true gain span. The field error separately tests the joint effect of all three reports.

There are six regimes, six independent runs per regime and three blocks per run. Apply both of the following tests separately to each column of errors.

* The pooled value is the arithmetic mean of the 108 block errors.
* In each regime let a be the arithmetic mean of its 18 block errors. Form nine subgroup means. Six are the mean error of each run across its three blocks. Three are the mean error of each block position across the six runs. For **every subgroup**, its mean plus twice a must be at most three times the regime ceiling. Equivalently the checked value is (2a + max(worst run mean, worst block-position mean))/3. The maxima are taken independently for each error.

Reward is 1.0 exactly when the interface, calibration, physical constraints, resource checks and all numerical ceilings pass. Any failure gives 0.0.

## Execution

Use deterministic offline CPU computation. The environment provides two CPUs, 4096 MiB RAM and no GPU. The worker has 500 wall seconds for the whole suite including imports and data transfer, within a 600-second verification budget. The verification script has a 580-second internal timeout. The memory limit is 3 GiB of aggregate resident memory for the grading process and inference user processes, sampled at 50 ms intervals during inference. Shared pages can count more than once.

The worker runs unprivileged in isolated Python 3 with `/workspace` added to the import path. Python random, NumPy and CPU PyTorch are seeded to zero with one numerical thread by default. Treat inputs and instrumentation as read-only. Use only the supplied measurements, public instrument and your implementation. Keep runs independent. Do not access the tests, grader state or other runs, use precomputed answers, modify the harness or fixed operations, or use process I/O as a submission channel.

`python3 smoke.py` checks the interface on one unloaded block and prints shapes. There is no public accuracy test.
