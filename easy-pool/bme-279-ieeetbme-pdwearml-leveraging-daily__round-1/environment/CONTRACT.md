# Wrist signal recovery contract

## Measurement

Each call covers one wrist and one mounting. It contains three separately started recordings in this order.

| Slot | Activity ID | Task |
| --- | --- | --- |
| 0 | 9 | walking |
| 1 | 10 | repeated chair rises |
| 2 | 11 | repeated drinking motions |

Each has N = 21 fs samples at fs = 100 or 200 Hz, constant within the call. Sample i is at i/fs seconds, indexed from zero. Intervals are half open unless stated otherwise. No samples are missing. All accelerations are in m/s² in right-handed device coordinates X,Y,Z, in that order. Use the measured sign, orientation, clock and scale. There is no common phase or clock between activities. Each starts at its own time zero. The complete triplet is available offline. You can use future samples within that triplet. Return each estimate at the original sample time. No information may flow between people.

The measurement is an additive mixture before sensor quantization. It contains the target, gravity under time-varying tilt, voluntary acceleration, contact forces, mechanical vibration, drift and measurement noise. Only the target is wanted. These are short supervised rig simulations. They do not represent a labelled clinical cohort.

* The target is intermittent, nearly linearly polarized tremor with a characteristic person-specific axis and frequency (4.65–5.95 Hz). Its major axis can deviate from that axis by up to 19 degrees, with a quadrature component along an orthogonal direction up to 16% of the major amplitude. Frequency can drift and shift under load by up to 0.82 Hz in total from the characteristic frequency. Each activity has its own phase, orientation drift and two or three bouts with smooth ramps and amplitude modulation. Major envelope peaks are about 0.3–1.25 m/s² before processing.
* Repetition rates are roughly 0.2–1.6 Hz. Movement and its harmonics vary within the record. A mechanical vibration sweeps through the tremor band (4.12–6.95 Hz) with amplitude modulated by the movement cycle, reaching about 0.6–1.22 m/s². Its second harmonic (normally 23–43% of its instantaneous amplitude) has an unknown phase offset and may fade out almost completely for fractions of a second at a time. These two components share a direction **at each instant**. Contact load changes that direction continuously, including two rapid reorientations per record. It can swing through large angles within a second and differs across tasks. It stays at least 42 degrees from the person's characteristic tremor line. Its slow and rapid changes need not track changes of tremor, tilt or voluntary motion.
* Nominal gravity is 9.81 m/s². The sensor sees changing gravity under tilt, motion harmonics, impulsive contact and brief damped oscillations in arbitrary directions. Impacts can exceed 2 m/s². There are also axis offsets, slow bias variation, independent broadband noise (about 0.05–0.10 m/s² standard deviation per axis) and rounding to 0.001 m/s² before processing. Any of these disturbances can overlap bouts or quiet stretches. There is no calibration trace, synchronized video, subject ID, regime label or diagnosis. Do not use call ordering or stress parameters for inference.

## Integration

Work in /workspace. Implement both of these existing modules, keeping their entry points. The first must perform per-record signal analysis and the second must combine the records and produce the reconstruction. Both files must change from the starter. Keep implementation helpers within these two files. Keep runner.py and kernels.py byte-identical. All four must be regular files. Symlinks are rejected. Only this path runs. A separate program or output file is ignored.

1. runner.process applies kernels.FeatureExtractWithProcess1 to each raw N by 3 record. It calls utils_watch.featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency) once per record in slot order. The first four arguments are float64 vectors of length N. The fourth is the processed magnitude channel, formed from the raw XYZ norm **before** channel processing. It is not a fourth spatial coordinate. The other arguments are 1.5 fs as an integer sample count, 0.5 as a fraction, and fs in Hz. Treat the inputs as read-only. Return a non-None internal object.
2. activity_combination_loader.ActivityCombLoader(records) receives the three return objects in order. The runner calls loader.merge_horizontal() once and passes that result to loader.reconstruct(merged). You may change the internal feature representation, including the fields and merge result. The starter's ID and severity columns are constant placeholders, with no label information.
3. Return one real numeric array convertible to float64, shape (3,N,3), indexed by slot, sample and axis. Every component must be finite. At every sample the Euclidean norm must be at most 2.0 m/s², an instrument range constraint. No omissions, phase alignment, rotation, lag search, rescaling, trimming or further filtering are applied by the reader.

The reference is the latent tremor acceleration alone, passed through the **same** record processing as the XYZ inputs. Each channel is centered on its whole-record mean and divided by its population standard deviation (divisor 1 at zero variance). A third-order Butterworth bandpass with edges 0.3 and 17 Hz is applied forward once with zero initial state, then the original standard deviation is multiplied back in. The mean is not restored. No padding, inter-record state or edge exclusion. The exact input operator is in kernels.py. Its filter phase and startup response are part of the reference. Your internal analysis boundaries are your choice.

## Readout

Use the following definitions for scoring. All calculations use float64. For each activity, score all complete windows of length L = 3 fs / 2 with starts 0, L/2, L, ... through N−L inclusive. There are 27 windows. No partial windows or padding. Every occurrence of a sample in overlapping windows counts. Let X be a reference window and Y the corresponding output window. Norms are Euclidean.

* R(X) = sqrt(mean over i of ||X[i]||²). Do not subtract the mean here.
* For C(X), set Z[i] = X[i] minus the three-component window mean. For each integer k from 0.13 fs to 0.30 fs inclusive compute sum of dot(Z[i],Z[i+k]) for 0 ≤ i < L−k, divided by L. C is the square root of the maximum of zero and all these lag values. No circular wrapping, overlap correction or variance normalization. Only the peak value counts, so equal maxima give identical scores.
* For P(X), take the per-axis one-sided power spectral densities returned by kernels.get_psd_values on the transposed window, with N argument L. This uses scipy.signal.welch with fs in Hz, segment length M = min(256,L), periodic Hann, constant detrend per segment, floor(M/2) overlap, M-point transform, density scaling and mean averaging. Start at zero and discard incomplete trailing segments. Keep bins with 3 ≤ f ≤ 8 Hz in increasing order. At each bin and axis take the square root of that density times fs/M, i.e. sqrt(density × fs/M). P is the concatenation over axes and bins. No frequency interpolation across devices.

## Acceptance

Each of four acquisition regimes contributes 256 triplets, half at each rate. Regime membership is fixed before scoring. For each column take the arithmetic mean of its window values over all eligible windows of all activities and people in the indicated set. The two rates have equal weight per window. Count eligible windows directly, without averaging subject or regime rates. All three intensity subsets occur in every regime. Units are m/s².

| Quantity | Window value | Eligible windows |
| --- | --- | --- |
| E, vector error | mean over i of the Euclidean distance between X[i] and Y[i] | all |
| Q, quiet leakage | R(Y) | R(X) ≤ 0.04 |
| A, active amplitude error | absolute difference of R(X) and R(Y) | R(X) ≥ 0.18 |
| C, low-intensity and transition periodicity error | absolute difference of C(X) and C(Y) | 0.04 < R(X) < 0.18 |
| P, axis-resolved spectral error | Euclidean distance between P(X) and P(Y) | all |

All 25 upper limits apply independently. Comparisons are inclusive without rounding or tolerance. Reward is 1 only if every check passes, otherwise 0.

| Evaluation set | E | Q | A | C | P |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 0.0533 | 0.0209 | 0.0360 | 0.0316 | 0.0462 |
| Regripping under stronger vibration | 0.0445 | 0.0171 | 0.0305 | 0.0259 | 0.0383 |
| Frequent harmonic interruptions and weaker bouts | 0.0491 | 0.0231 | 0.0373 | 0.0307 | 0.0443 |
| Heavy contact and stronger motion | 0.0554 | 0.0222 | 0.0399 | 0.0338 | 0.0487 |
| Combined shifts, interruptions and rapid bouts | 0.0640 | 0.0205 | 0.0380 | 0.0371 | 0.0534 |

## Execution requirements

Use deterministic CPU computation with installed libraries and two cores. Peak memory is limited to 304 MiB, measured as the verifier's peak RSS plus the largest child peak RSS (including the runner). Allow 900 seconds for the whole verifier. The smoke script and a separate full-length call tracing the integration path each have 30 seconds, as does each binary response after the input is written. A single Python process serves successive scored calls. Replaying a triplet after a different person or in a fresh process must reproduce every component within 1e-12 absolute difference.

The integration probe uses read-only channels and checks the call counts above. The supplied smoke script must still print (3, 450, 3) on its shortened 100 Hz example. Additional full-length checks include constant channels, tremor-free inputs, simple sinusoids and large spikes (up to 3.5 m/s² extra per component). These checks require valid, finite, in-range output and carry no recovery score.

Reserve stdin and stdout for the runner. Work offline. Do not use external data, grader internals, files outside the implementation for inference, network access, process inspection or persistent state derived from other calls. Cache fixed filter constants if useful.
