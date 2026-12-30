# Calibrated chest phantom

## Inference interface

Work in `/workspace`. The grader calls these two PyTorch modules once per recording in evaluation mode under `torch.no_grad()`, with a fresh instance of each per recording.

| Module and class | Arguments to forward | Return value |
|---|---|---|
| `nets/decoder.py` · `CNNLSTMDecoder` | `radar, quiet, kernel, count` | Your in-memory temporal features for this recording |
| `nets/ODE_solver.py` · `ECGParameterEstimator` | The first module's return value as its sole argument | A plain NumPy float64 array of shape `(count, 3)` |

Implement both methods. Only text **below** each `# EDIT BELOW` line may change. Preserve the markers, indentation of the markers and all preceding bytes. You may include imports and module-level helpers in those suffixes. Each source file must be regular, at most 1 MiB. All other supplied modules in `nets` are fixed. The grader copies just the supplied module names, verifies immutable code, invokes the two heads and independently renders the returned array. Extra files and standalone entry points are ignored.

Use deterministic offline computation on the current recording alone. Do not access files, inspect the grader, communicate between recordings, change the runtime or use external processes or services. The numeric worker has restricted filesystem access, no GPU and a single thread for common math libraries. The installed Python, NumPy, SciPy and PyTorch libraries are available. Keep total working memory under 3 GiB. The full verification budget is 600 seconds. There is no speed score. The optional smoke check uses four cycles' worth of arbitrary noise and tests only the interface.

## Instrument and coordinates

All inputs except `count` are finite NumPy float64 arrays. The spatial order is identical across arrays within a recording. Displacement units are micrometres. The input is a baseband displacement signal with gross respiration removed. Time is in **samples** at 200 Hz, zero based, including fractional positions. One sample equals 5 ms.

| Input | Shape | Meaning |
|---|---|---|
| `radar` | (50, N) | Simultaneous chest displacement at 50 spatial points, time last |
| `quiet` | (50, 1600) | Separate no-drive recording with the same receiver noise scales and spatial interference field. It has its own time origin. |
| `kernel` | (2, 2, 50, 65) | Measured packet responses. Axes are vibration, coefficient, spatial point, time lag from −32 to +32. |
| `count` | Python int | Number of complete driven beats, 32 in scored recordings |

Return one row `[r, s, d]` per electrical beat, ordered by time. All entries must be finite. The R anchor `r` must satisfy `0 <= r < N`. Contraction control `s` and duration control `d` are dimensionless, each in [−1, 1]. These are actuator coordinates, not measured voltages. There is no absolute time correction at scoring.

The first true R anchor lies 90–135 samples after the origin, and the last lies 125–160 samples before N. True R intervals are 105–235 samples. Intervals can vary within a record. The controls have both gradual and beat-to-beat variation. The phantom has a common positive coupling gain `g` in [0.75, 1.25] for each beat and a gradually varying orientation coordinate `p` in [−1, 1]. Both are unknown and can change between beats. Both packets of a beat share these values.

### Calibration of a single driven beat

The following table defines the clean sensor response in the phantom's actuator coordinates. Packet centers describe the response origin, which need not be an extremum on any channel.

| Vibration index | Center in samples | Dimensionless multiplier |
|---|---|---|
| 0 | `r + 15 - 5*s + 2*d` | `g*(1 + 0.36*s)` |
| 1 | center of vibration 0 plus `56 + 12*d - 5*s` | `0.70*g*(1 - 0.36*s)` |

The unit response for vibration `b` at orientation `p` is `kernel[b,0] + p*kernel[b,1]`. Tap 32 coincides with the center. Samples outside the response are zero. A fractional center `j + f`, for integer `j` and `0 <= f < 1`, means a linear mixture of the responses centered at `j` and `j+1` with respective weights `1-f` and `f`. All scaled responses add in displacement units.

Only indices 0 through N−1 are recorded. Discard out-of-range contributions without reflection or wraparound. The last margin is N minus the final true r. All measurements of a run are available together, with no causal restriction. There is no time correspondence between quiet and driven samples.

Each run has its own calibration. The two coefficient arrays within a vibration need not be orthogonal. Changes of orientation can increase the sensitivity to one vibration while decreasing sensitivity to the other. Packet polarity and phase can differ between spatial points. Interference includes unequal receiver noise, spatially correlated motion with changing intensity, short disturbances on subsets of channels, residual breathing and additional reflected packets. A delayed return can resemble vibration 0 with a different gain and orientation and need not have an accompanying vibration 1. Interference can overlap either packet. Only driven beats count. The quiet recording characterizes the background and need not contain the same disturbances.

### Operating envelope

Nominal packets have Euclidean norm 70–76 µm across all taps and channels. They contain Gaussian-windowed oscillations with channel frequencies of 0.43–0.86 radians per sample and Gaussian standard deviations of 5–9 samples. The two vibrations share a chest mode. The orientation coefficient combines a signed multiple of the nominal response (magnitude 0.33–0.52, opposite signs for the two vibrations) and a separate mode of norm 46% of the nominal norm. The orientation changes by at most 0.27 per beat.

The additive background includes independent Gaussian receiver noise (channel standard deviations 0.38–2.59 µm), four common motion components with varying envelopes, and a residual sinusoid at 0.005–0.014 radians per sample. Motion uses independent unit-variance white drives smoothed with a Gaussian of standard deviation 1.5 samples, scaled by factors in [0.27, 5.2] µm and mixed by fixed standard-normal loadings. Breathing has independent zero-mean Gaussian channel amplitudes with standard deviation 0.25–2 µm. Noise ranges describe scale parameters, with no clipping of random draws.

The driven trace also contains short additive Gaussian bursts (up to 20 windows of 41 samples, four receivers per window, standard deviation 3–6 µm). Each primary can have one delayed vibration-0 return, 43–68 samples later, with independent multiplier 0.32–0.82 and orientation in [−1, 1]. It uses the same fractional deposition rule and can coincide with vibration 1. These are bench operating ranges. The mixture of disturbances and their realizations are withheld.

## Electrical readout

The supplied `nets/readout.py`, `nets/ODE_solver.py` above the marker, `nets/equations.py` and `nets/ode_params.py` define the numerical readout, including its fixed parameter conversion, integration precision and endpoint taper. They are authoritative. `cycles(beats)` yields the matrix Z of 200 voltage samples per beat in mV in normalized cycle coordinates. `assemble(beats[:,0], Z, N)` yields the N-sample voltage W in mV and the T anchors T in recording samples.

Within each cycle the first maximum of Z is placed at r. Its time span is the average of the preceding and following R intervals, duplicating the available interval at either end. Cycle indices start at zero. The sample spacing of that cycle is the span divided by 200. T is the time of the first maximum among indices 120 through 199 inclusive in that cycle. W sums the linearly interpolated cycles at integer recording times, with zero outside each cycle. Estimates and truth are rendered independently with their respective intervals. No additional alignment, gain fitting, peak matching or rejection is applied.

## Binary acceptance

There are 12 hidden regimes of nine recordings each. All rows match by ordinal position. Write `ΔA` for estimated A minus true A, `diff` for successive differences within one recording and `mean` for the arithmetic mean over all entries of its argument. The five errors below are computed **per recording**. The pooled score is the unweighted average of those errors over all 108 recordings. A regime score is the unweighted average over its nine recordings. Both columns are inclusive upper limits on unrounded values.

| Error | Per-record formula | Pooled | Every regime |
|---|---|---:|---:|
| R timing (ms) | `5 * mean(abs(Δr))` | 0.83 | 0.98 |
| Interval timing (ms) | `5 * mean(abs(diff(Δr)))` | 1.15 | 1.37 |
| T timing (ms) | `5 * mean(abs(ΔT))` | 1.01 | 1.18 |
| Continuous ECG (mV) | `sqrt(mean((ΔW)**2))` | 0.0116 | 0.0164 |
| Cycle morphology (mV) | `sqrt(mean((ΔZ)**2))` | 0.00248 | 0.00296 |

Every beat must also satisfy all three corruption checks.

* Absolute R timing error at most 5.25 ms.
* Separation of successive estimated R anchors at least 450 ms.
* Maximum estimated cycle voltage divided by maximum true cycle voltage in [0.935, 1.065], measured on the corresponding rows of Z.

A reward of 1.0 requires a valid interface, valid coordinates, every corruption check, all five pooled limits and all five limits in every regime. Otherwise the reward is 0.0.
