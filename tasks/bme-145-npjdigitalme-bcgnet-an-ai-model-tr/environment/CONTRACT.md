# Pressure pad integration contract

## Scope and execution

Work in `/workspace` using the installed CPU Python 3 stack. Each of the following methods has one region between `# BEGIN EDIT` and `# END EDIT`. Replace both bodies inside those regions. Preserve the entire marker lines, including indentation, and all other bytes in `extractors.py` and `model.py`. You may add Python helper modules in the workspace and import them from the edited bodies. Leave all other supplied files unchanged. The verifier checks the two edits and the integrity of the fixed modules and calibration. There is no command-line submission or replacement monitor.

| Method | Inputs in order | Return tuple in order |
|---|---|---|
| `ForceExtractor.__call__(self, pad, witness, preload)` | pad force at 500 Hz, vibration at 500 Hz, loading at 4 Hz | (respiratory flow at 2 Hz, cardiac force at 50 Hz, snore force at 400 Hz) |
| `Monitor.transfer(self, flow, cardiac)` | first two outputs above | (instantaneous heart rate at 4 Hz, respiratory volume at 4 Hz) |

All arguments after self are finite, one-dimensional NumPy float32 arrays. Every output must be a one-dimensional NumPy float32 or float64 array. Return actual tuples. No timestamps, masks, missing values or extra axes. All outputs are cast to float32 before further use, including transfer and bounds checks. Each array at rate r has exactly rT samples for integer duration T seconds. Hidden records have T = 300. The interface smoke uses a shorter record.

Each method runs in its own persistent Python process in inference mode with the workspace on the import path. Transfer receives only flow and cardiac, with no access to pad, witness, preload or other stage state. Treat each call independently. Use only the supplied inputs, workspace code, fixed calibration and installed libraries. No external data, training on evaluation records, inter-process communication, probing the verifier, fixture identification or hard-coded predictions. Keep stdout free for the runner. Use deterministic computation. The full evaluation runs offline on two CPU cores, with a 3 GiB total working budget, no GPU, a 570 s test process limit and a 600 s outer limit.

## Time and calibration

All channels share time zero, polarity and duration. Sample k at rate r is the instantaneous value at k/r seconds in [0,T). There is no half-sample offset or group delay allowance. Each integer token j covers [j,j+1). Processing can use the entire current record in either direction. There is no prior record or future extension. No prescribed internal filter, padding, rounding or peak tie rule applies to your estimates. Only the specified outputs are compared. No lag search, sign flip, gain fit, rescaling or post hoc alignment is performed by the grader.

Forces use a common calibrated arbitrary unit (FU). The pad measures the sum of three physiological sources multiplied by positive instantaneous preload, plus transmitted bed vibration, slow independent drift and electronic noise. Preload is a dimensionless gain, sampled from a smooth bounded trajectory in [0.5,1.5]. Its 4 Hz observations are exact up to float32 rounding. Treat them as samples, with no frame averaging. The continuous load can settle or saturate between observations.

The unloaded witness measures the same bed drive in FU plus independent sensor noise. It has no physiological component. Transmission to the pad is a sparse, causal linear combination of drive samples at integer delays from 0 through 20 inclusive at 500 Hz. Each coefficient is affine in the instantaneous preload at the receiving sample, with fixed intercept and slope for that record. Both signs are possible. Drive before zero is zero. The drive includes slow movement overlapping respiration, mechanical tones, broad excitation and intermittent transients. Independent pad drift lies below 0.06 Hz. Electronic noise is zero-mean white, below 0.05 FU RMS on the pad and 0.012 FU RMS on the witness. There are no missing samples. The three physiological targets exclude bed drive, drift, sensor noise and loading.

## Reference signals

The test bench has separate instrumentation for individual sources. The following specifies the targets, including the bench sampling conventions. No external reference channel is available to the two methods.

* **Flow** is signed, positive for increasing breath volume. The bench volume in arbitrary volume units is a smooth oscillation with a small second harmonic, changing amplitude and frequency, attenuation episodes and recovery. The fundamental is in 0.11–0.35 Hz. Before standardization, the volume derivative in units/s equals 1.5 times flow in FU. The bench uses a 50 Hz volume grid with centered two-point differences across adjacent neighbors and first-order one-sided differences at the endpoints. Pad flow is linearly interpolated to 500 Hz with final-value hold. The target is every 25th 50 Hz flow value starting at zero, with no additional filtering.
* **Cardiac force** is the isolated signed mechanical beat waveform. Each complex has a dominant positive J deflection, a preceding negative I, a following negative K and a weaker delayed positive reflection. The central lobe is approximately Gaussian with a 12–22 ms width (standard deviation). Morphology and strength change slowly and with respiration. The J time is the continuous center of that dominant lobe before addition of the other lobes. It need not be a sample time. Beats have respiratory modulation, interval jitter and transient acceleration. The target includes the complete complex, including low-frequency content.
* **Snore force** is the signed inspiratory vibration, including its carrier, overtones and broad component, predominantly 30–200 Hz. Preserve phase and quiet intervals. For cardiac and snore the targets are the clean 500 Hz component traces converted using the installed `scipy.signal.resample_poly` with (up, down) equal to (1,10) and (4,5) respectively, default Kaiser window and constant zero exterior. No gain normalization.
* **Instantaneous heart rate** is in beats per minute. Each interval in seconds belongs at the later of its two continuous J centers in this record. The reference interval at each 4 Hz timestamp is piecewise linear between these knots, constant outside the knot range, and equal to the knot value on a tie. The target rate is the reciprocal of this interpolated interval times 60. All reference intervals are valid. There is no extra beat at time zero.
* **Respiratory volume** is the bench volume interpolated linearly from 50 Hz to 4 Hz, then centered and divided by its population standard deviation over all 4T samples including attenuations and edges. The target has unit variance, with no arbitrary sign or phase choice.
* **Event probability** is the frozen monitor's grouped respiratory event output at 1 Hz. No event labels are requested. The fixed model is calibrated on separate synthetic signals. Its prediction on the clean five channels is the reference. The same network runs on your five estimates. The exact implementation is supplied in `pipeline.py`, `model.py`, `residual.py`, `heads.py` and `extractors.py`, with `calibration.bin`. Each input spans one complete record with no external padding. The grader uses `pipeline.tokens` on each set with float32 conversion and evaluates `pipeline.monitor()` on a two-row batch (clean first, submission second) in CPU inference mode. The first sequence token is internal. Returned index zero is the first second.

## Binary acceptance

All output samples must be finite, including boundaries. Inclusive bounds are [30,180] bpm for rate, [−5,5] for volume and flow, and [−3,3] FU for cardiac and snore. A missing implementation, execution failure, invalid return, nonfinite value, integrity failure or any bound violation fails the entire task.

There are 12 hidden regimes of 18 records each. In every record and on each of the six axes independently, take the square root of the arithmetic mean of squared sample differences from the corresponding reference, in the units shown below. Include exactly indices 10r through (T−10)r−1 at rate r. The ten-second exclusions apply only to this comparison. Full waveforms drive the model. Reference signal samples retain float64 precision for direct errors. The model probabilities are float32. Differences and reductions for scoring use float64.

For each axis the regime score is the arithmetic mean of its 18 record RMSEs. The pooled score is the arithmetic mean of the 12 regime scores. The worst score is the maximum of those 12 regime scores. Both columns must hold for **every** axis. Limits are inclusive with no rounding or added tolerance. Equal maxima have the same effect. There is no partial credit or trade across columns.

| RMSE axis | Pooled maximum | Worst regime maximum |
|---|---:|---:|
| Heart rate (bpm) | 0.0361 | 0.0572 |
| Volume (standard deviations) | 0.0546 | 0.127 |
| Flow (FU) | 0.00922 | 0.0144 |
| Cardiac force (FU) | 0.00434 | 0.00547 |
| Snore force (FU) | 0.0177 | 0.0219 |
| Event probability | 0.0325 | 0.0731 |
