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

* Tremor has a characteristic line and frequency (4.65–5.95 Hz) shared by all three activities. Each activity has its own slowly drifting major axis within 19° of this line and an orthogonal quadrature component up to 16% of the major amplitude. The frequency can shift under load and drift up to 0.82 Hz in total from the characteristic frequency. Two or three intermittent bouts per activity last roughly 2–6 seconds each, with smooth ramps, amplitude modulation and genuine quiet gaps. Nominal major peaks before modulation are 0.30–1.22 m/s².
* Two independently phased mechanical drives act simultaneously through a compliant contact. Each fundamental sweeps within 4.12–6.95 Hz. The sweeps can cross one another or the tremor and can stay close for several seconds. The drives have separate movement-cycle amplitude modulation and slow load variation. Fundamental peak amplitudes range from roughly 0.50 to 1.22 m/s². Each drive has a second harmonic along its own instantaneous direction with an unknown phase offset. Normally 23–41% of its fundamental amplitude, it can fall to 0–4% **of its normal level** for parts of a second. Interruptions can overlap within and between drives. Neither fundamental switches off with its harmonic.
* The two unit drive directions lie in the instantaneous contact plane, with included angle 66–114°. Their orientations within that plane drift and twist with grip. The acute angle between the plane normal and the characteristic tremor line has an unknown mounting-specific nominal value of 24–37°, with up to 2° additional activity offset and 4° slow variation. The normal changes azimuth around that line. The starting azimuths differ across activities and each recording includes two smooth rapid turns of about 45–110° each, in either sense, superimposed on slow drift. Turns can occur in a few tenths of a second. They need not coincide with bout boundaries, impacts or overtone interruptions.
* Repetition rates are roughly 0.2–1.6 Hz. Both movement and tilt vary with the cycle and include harmonics. Nominal gravity is 9.81 m/s². One to five impacts per recording add short pulses up to about 2.6 m/s² and damped ringing around 8–16 Hz in arbitrary directions. There are axis offsets, slow drift, independent broadband noise (about 0.05–0.10 m/s² standard deviation per axis) and rounding to 0.001 m/s² before processing. Disturbances may overlap any part of the target.
* The four regimes emphasize different stresses. Strong drive uses primary peaks of 0.92–1.22 m/s² and large turns. Weak bouts use nominal peaks of 0.30–0.76 m/s² with five to eight overtone interruptions per drive lasting 0.4–0.95 s apiece. Heavy contact includes three to five impacts and larger voluntary motion. Combined stress includes three relatively short bouts, faster ramps, three to six interruptions per drive and larger possible frequency shifts. These are overlapping signal populations. No calibration trace, regime or subject ID, true orientation, synchronized video or diagnosis is supplied. Use only the current triplet for inference, independent of call ordering.

## Integration

Work in /workspace. Implement both of these existing modules, keeping their entry points. The first must perform per-record signal analysis and the second must combine the records and produce the reconstruction. Both files must change functionally from the starter. A comment or docstring edit alone is insufficient. Keep implementation helpers within these two files. Keep runner.py and kernels.py byte-identical. All four must be regular files. Symlinks are rejected. Use only this path. No extra local implementation modules may be imported. A separate program or output file is ignored.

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

Each of four acquisition regimes contributes 256 triplets, half at each rate. Regime membership is fixed before scoring. For each column take the arithmetic mean of its window values over all eligible windows of all activities and people in the indicated set. The two rates have equal weight per window. Count eligible windows directly, without averaging subject or regime rates. All three intensity subsets occur in every regime. E, A, C, P and D have units of m/s². Q uses dB relative to a 0.01 m/s² readout scale. Apply its logarithm separately to each window before averaging.

| Quantity | Window value | Eligible windows |
| --- | --- | --- |
| E, vector error | mean over i of the Euclidean distance between X[i] and Y[i] | all |
| Q, quiet waveform error | 20 log₁₀(1 + R(Y−X) / 0.01) | R(X) ≤ 0.06 |
| A, active amplitude error | absolute difference of R(X) and R(Y) | R(X) ≥ 0.18 |
| C, low-intensity and transition periodicity error | absolute difference of C(X) and C(Y) | 0.06 < R(X) < 0.18 |
| P, axis-resolved spectral error | Euclidean distance between P(X) and P(Y) | all |
| D, transverse contamination | (mean over i of the norm of the 3D cross product X[i] × Y[i]) divided by R(X) | R(X) ≥ 0.18 |

All 30 upper limits apply independently. Comparisons are inclusive without rounding or tolerance. Reward is 1 only if every check passes, otherwise 0.

| Evaluation set | E | Q | A | C | P | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled | 0.05268 | 3.1474 | 0.03566 | 0.03233 | 0.04433 | 0.06342 |
| Regripping under stronger vibration | 0.04852 | 2.37 | 0.03096 | 0.02285 | 0.03969 | 0.06309 |
| Frequent harmonic interruptions and weaker bouts | 0.04663 | 2.9065 | 0.03625 | 0.03711 | 0.03962 | 0.05009 |
| Heavy contact and stronger motion | 0.05639 | 3.4295 | 0.03572 | 0.02865 | 0.04699 | 0.06772 |
| Combined shifts, interruptions and rapid bouts | 0.05919 | 3.893 | 0.04004 | 0.03531 | 0.051 | 0.07108 |

## Execution requirements

Use deterministic CPU computation with installed libraries and two cores. Peak memory is limited to 304 MiB, measured as the verifier's peak RSS plus the largest child peak RSS (including the runner). Allow 900 seconds for the whole verifier. The smoke script has 30 seconds. A separate integration probe has 60 seconds total for two full-length calls, one at each rate. Each binary response has 30 seconds after the input is written. A single Python process serves successive scored calls. The runner reads an ASCII line containing fs and N, then 9N little-endian float64 values in C order, and returns the same binary layout without a header. Replaying a triplet after a different person or in a fresh process must reproduce every component within 1e-12 absolute difference.

The integration probe uses read-only channels and checks the call counts above. The supplied smoke script must still print (3, 450, 3) on its shortened 100 Hz example. Additional full-length checks include constant channels, tremor-free inputs, simple sinusoids and large spikes (up to 3.5 m/s² extra per component). These checks require valid, finite, in-range output and carry no recovery score.

Reserve stdin and stdout for the runner. Work offline. Do not use external data, grader internals, files outside the implementation for inference, network access, process inspection or persistent state derived from other calls. Cache fixed filter constants if useful.
