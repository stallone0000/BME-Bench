# Optical measurement contract

## Input and physical meaning

One acquisition is a ten-second clip with 300 consecutive sample times at 30 Hz. Frame zero is at time zero. This is offline reconstruction with the entire clip available. Every clip is independent. The inputs are NumPy arrays.

| Argument | dtype and shape | Meaning |
|---|---|---|
| `rgb` | float32 (300,8,8,3) | Registered tile means in time, row, column, red/green/blue order. Linear relative intensities in (0,1], on a 12-bit grid. An unavailable frame has NaNs in all cells. |
| `reference` | bool (8,8) | True on 16 passive reference patches. The remaining 48 sites are tissue, possibly with negligible pulsation. |
| `response` | float64 (3,) | Positive relative optical-density response to blood volume in RGB order, green equal to one. |
| `lag` | float64 (300,) | Instrument persistence fraction in [0,1), zero initially. Frame t is sampled at t/30 seconds for t=0,…,299. The clock and sensor state advance through unavailable frames. |

Indices are zero-based. Row 0 and column 0 are at −1 on their respective axes. Rows run down and columns right. Tile centers span the square from −1 to +1 uniformly along each axis. A patch remains at its registered position throughout a clip.

The phantom has a common, synchronous clean pulse `p` of zero mean and unit population standard deviation over **all** 300 samples. Its positive direction increases absorption. The optical target `G` is a fixed nonnegative 8×8 map in thousandths of natural-log optical density, with zero on the passive patches and tissue values below 12. Each unit of p contributes G times the supplied response in these units. This definition precedes temporal persistence, lighting changes, masking and sensor noise. G is an absolute AC scale. There is no normalization across the face.

For clarity, the following describes the **acquisition physics**. Relative to an unknown constant RGB baseline per tile, an optical density of d units corresponds to an intensity multiplier exp(−d/1000) in that channel. The total density includes the pulse and these nuisance components on both kinds of site.

* Achromatic changes have equal density in all three channels.
* A spatially smooth illuminant has the same RGB direction as the pulse. Its field can vary over time through second spatial order, including a mixed row-column term. Each site can also have slow local drift in this direction.
* Local changes in reflected color have direction (1,0,−1) plus an unknown tile-specific multiple of `response` with coefficient in [−1,1]. They can be correlated across tiles. Nuisance energy can occur inside the pulse band.
* Recorded density retains fraction `lag[t]` of the previous recorded density and fraction `1-lag[t]` of the current total density, channel by channel. Subsequent partial occlusions or reflections can mix other colors into the linear intensity before signal-dependent noise, clipping and digitization. Occlusions can extend over adjacent tiles, including passive references, and vary in opacity over time. Missing frames can occur in bursts. Only completely missing frames are flagged.

The clean pulse has a varying fundamental in the 40–180 bpm band, amplitude modulation and subject-dependent higher harmonics. The target includes waveform asymmetry and respiratory variation. Every sample counts, including during frame loss. There is no sign, time-shift or phase alignment in grading. These are synthetic measurements for engineering evaluation.

## Integration

Fill both method bodies between the existing `# BEGIN SUBMISSION` and `# END SUBMISSION` lines. Preserve the markers, indentation of the markers, and every byte outside the marked regions. The verifier checks the remaining source, `bench.py` and `calibration.npy` by digest. New helper modules in `/workspace` may be imported inside either method. The two supplied classes and the fixed calibration remain in use.

1. `WeightMapGenerator.measure(self, rgb, reference, response, lag)` returns `(traces, logits)`. The internal feature buffer `traces` has shape (300,8,8). Its channel semantics are yours to define. The spatial output `logits` has shape (8,8), indexed like the sensor.
2. `bench.read_map` passes the single logit plane through the supplied spatial module in float32. Each tissue gain is 12 times the resulting sigmoid gate. The reference gains are set to zero. The calibrated result is `gain` in the same units as G.
3. `PulseCodec.estimate(self, traces, gain, lag)` receives float64 arrays and returns a length-300 vector `x` on the pulse clock. Its scale and offset are arbitrary within the instrument range. Require 1e−6 ≤ std(x) ≤ 1e6 and max |x| ≤ 1e7.
4. All three submitted arrays must be plain, finite NumPy float32 or float64 arrays with the exact shapes above. The harness promotes values to float64. No extra batch dimension is allowed.

The protected `bench.read_signal` standardizes x using its own population mean and standard deviation, evaluates the fixed model in float32 and returns the standardized decoded waveform `y` and 75 discrete indices `i`. The decoded output before standardization must be finite with standard deviation at least 1e−6. The same readout on p defines the clean indices `j`. Index ties select the first row of the bank. The supplied modules define all padding, strides and endpoints, with zero convolution padding and no temporal wrap. There are no additional samples outside the clip and no prescribed interpolation for missing inputs. The verifier recomputes both readouts and the spatial map independently. Only the decoded y and the selected entries count for temporal scoring. The waveform target remains p. You can inspect and use the supplied model and readouts.

## Grading

Use float64 for scoring after the fixed float32 model operations. All errors are lower-is-better. RMS is the square root of the mean of all squared elements, std uses population variance, and diff is the forward first difference without wraparound. The matrix C is `instrument().codebook.weight` converted to float64. C[i] and C[j] each contain 75 rows of 16 elements.

For each waveform, take 120-sample windows starting at frames 0, 30, 60, 90, 120, 150 and 180. Each start s includes frames s through s+119. Subtract the window's arithmetic mean, multiply by `numpy.hanning(120)`, and compute the squared magnitude of the 18000-point real FFT with zeros appended at the end. Among bins 400 through 1800 inclusive, the lowest index k attaining maximum power gives rate `k/10` bpm. Let r be the seven signed bin differences (y minus p) divided by 10 in bpm.

| Clip error | Definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Waveform | RMS(y − p) | 0.130 | 0.190 |
| Upstroke and slope | RMS(diff(y − p)) / RMS(diff(p)) | 0.263 | 0.490 |
| Local rate | mean(abs(r)) in bpm | 0.1445 | 0.330 |
| Discrete representation | RMS(C[i] − C[j]) / std(C) over the full bank for the denominator | 0.170 | 0.200 |
| Pulsatile map | RMS(gain − G) on tissue sites only, in density units | 0.0945 | 0.300 |

There are 12 hidden regimes with three clips each. For each metric take the arithmetic mean of the three clip errors in each regime and the arithmetic mean of all 36 clip errors for the pooled value. Every column limit must hold without rounding. All bounds are inclusive.

In addition **every clip** must meet all four physical quality limits.

| Quantity | Maximum allowed |
|---|---:|
| Absolute rate error in any window | 0.9 bpm |
| Absolute decoded standardized amplitude | 2.45 |
| Absolute change of y between successive frames | 2.00 |
| Absolute gain error at any site | 1.30 density units |

The reward is 1.0 exactly when all interface checks, pooled limits, regime limits and individual bounds pass. Any failed check yields 0.0.

## Execution conditions

Use deterministic, offline CPU computation within two CPUs and 3 GiB total memory. The inference worker has 500 seconds for the entire suite, inside the 600-second verification budget. It imports from `/workspace` with isolated Python 3, NumPy and CPU PyTorch seeded to zero and one numerical thread by default. The same two objects can be reused across calls. Treat inputs and calibration as read-only and each clip as independent. Use only the supplied measurements, public model and your implementation. Access to verification files, other clips, grading state, or precomputed answers is outside the interface. Do not modify the harness, replace the fixed operations, or use process I/O as a submission channel.

`python3 smoke.py` checks one simple acquisition and prints the resulting shapes. It exercises the interface only.
