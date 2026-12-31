# Optical pulse recovery

## Observation domain

This is an offline instrument reconstruction problem using simulated light measurements. Each independent recording contains 720 simultaneous exposures at exactly 30 Hz. Index t denotes the exposure center at t/30 seconds for t = 0 through 719. All signals share this clock. There are no dropped or duplicated frames, rolling delay or contact-sensor lag. The entire clip is available to each stage. No state or data may pass between recordings.

The tracked rectangular array has six rows from top to bottom and four columns from left to right in the image. Both axes start at zero. Rows 0 and 5 are diffuse, nonpulsatile reference strips under the same scene lighting. Rows 1 through 4 are facial skin. Cells hold spatial averages in linear red, green, blue order. The synthetic sensor includes signal-dependent noise and rounds to the nearest 14-bit level (ties to even) after clipping to [0.035, 0.99] of full scale.

The hidden signed waveform represents changes in blood volume relative to a baseline. Positive volume **decreases** reflected light. A common waveform drives all skin cells, with different sensitivities. Near the nominal pulse amplitude, green optical depth changes by a few thousandths. The red and blue pulsatile depths are each roughly 10–35% of green. Pulse morphology contains a dominant fundamental and weaker second and third harmonics with subject-specific phases. Amplitude and shape can change within the clip. Respiration, accelerations and slower fluctuations modulate the underlying rate. The rate target is the instantaneous frequency of the fundamental in beats per minute (bpm), within [47,148]. Phase advance between adjacent exposures uses the average of their two rates times 1/1800 cycles. There is no prescribed beat detector or peak alignment.

Illumination includes common brightness, red versus blue tint and green-biased modulation. Lamp modulation contains both broadband and periodic energy. Its strength varies spatially and its skin-to-reference transfer can drift. The reference observations have their own sensor noise. Motion affects the skin separately, with both shared and local components. It changes brightness and red versus blue balance together, with tile-dependent green coupling, slow colour drift and a weaker nonlinear contribution. Motion and illumination can each be stronger than the pulse and cross its fundamental or harmonics. Short local occlusions can spoil multiple cells simultaneously. Lighting, reflectance, motion, pulse strength, noise levels and occlusions are unobserved. The strips carry no direct measurement of skin motion.

## Integration

Edit only the portions below the line `# --- editable extension ---` in the two modules. Everything up to and including that line must remain byte-identical. The verifier runs the fixed portions independently and calls each extension in a separate persistent Python interpreter using isolated mode. Each extension must be self-contained in its file, using the installed Python libraries. Do not depend on local imports, external files, network, process communication, other clips, test order or verifier internals. Supply deterministic numerical functions. No training data or pretrained parameters are needed. Work within 2 CPUs and 3 GiB total memory. The complete verification has a 600 second timeout.

All function inputs are C-order NumPy float64 arrays. Return real floating NumPy arrays, finite throughout, converted to float64 for grading. The following bounds are inclusive and apply to **all** frames, including the margins.

1. `stem.calibrate(tokens)` receives shape (720,6,4,3). These are the camera log features from the supplied `encode`, in natural log units. Its raw branch receives log intensities and its other branch receives consecutive differences from t−2 through t+2 with out-of-range indices clamped to the nearest endpoint. No time or spatial decimation occurs. Return (720,4,4,2) for the skin cells in their original order, omitting the strips. Channel 0 is the estimated pulsatile optical depth in milli-nepers, signed positive for increased absorption, within [−80,80]. Channel 1 is attention strength in [0.001,1] with larger values indicating higher confidence. Absolute calibration of the intermediate field is not scored separately.
2. The fixed `stem.pool` combines each disjoint 2 by 2 skin quadrant by confidence-weighted mean and supplies mean confidence as a temporal gate. Quadrant order is top left, top right, bottom left, bottom right. The supplied `predictor.process` processes one recording with histories initialized to zero at frames 0, 180, 360 and 540. Only histories starting at or before a frame contribute there. Its full-length spectral operation uses the native 720-point periodic convention without padding. The supplied source defines the precise feature transforms.
3. `predictor.predict(channels)` receives only that (720,4) regional signal. Return (720,2) at the original exposure centers. Column 0 is signed blood volume in arbitrary linear units within [−6,6], with full-clip population standard deviation at least 0.05. Column 1 is instantaneous rate in [45,150] bpm. Adjacent rate samples may differ by at most 2 bpm in absolute value. No extra padding, timestamps, masks or abstentions are accepted.

## Evaluation

Each recording must satisfy the integration and range requirements. Compute all five errors separately per clip. For accuracy only, first discard exactly 60 frames from each end, retaining indices 60 through 659 inclusive. Center the retained predicted and true waveform **separately** by their arithmetic means and divide each by its own population standard deviation to obtain a and b. Zero variance fails. There is no sign flip, offset search, temporal shift, resampling or fitted gain after this normalization. Let e be retained predicted rate minus retained true rate, in bpm.

Use RMS(x) = sqrt(mean(x²)), D(x)[i] = x[i+1] − x[i], and E(x)[i] = RMS(x[i through i+44]). A difference or window is evaluated at every valid integer start with unit stride, with no wraparound, extrapolation or padding. All means weight their elements equally.

| Error | Per-clip definition | Pooled maximum | Maximum in each regime |
|---|---|---:|---:|
| Waveform | RMS(a − b) | 0.265 | 0.328 |
| Slope | RMS(D(a − b)) / RMS(D(b)) | 0.340 | 0.421 |
| Amplitude | mean(abs(E(a) − E(b))) | 0.103 | 0.126 |
| Rate | mean(abs(e)) in bpm | 2.10 | 2.71 |
| Rate change | mean(abs(e[i+30] − e[i])) in bpm | 3.18 | 4.04 |

There are 12 hidden acquisition regimes with 56 independent clips each. The regime error is the arithmetic mean of its 56 clip errors. The pooled error is the arithmetic mean of the 12 regime errors. All comparisons use unrounded float64 values, with equality passing. Reward is 1 only if all integration checks, all five pooled inequalities and every regime inequality hold. Otherwise it is 0. The clean public smoke checks the interface only.
