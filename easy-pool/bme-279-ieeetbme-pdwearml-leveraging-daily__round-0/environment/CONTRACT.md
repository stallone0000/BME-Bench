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

* The target is intermittent, approximately linearly polarized tremor. A person has a characteristic axis in device coordinates and characteristic frequency in 4–6.25 Hz. Direction can deviate by up to about 20 degrees from that axis and frequency can wander by up to 0.6 Hz. Amplitude and phase differ by activity. The unfiltered target has a smoothly changing envelope below 1.3 m/s². Each recording contains bouts and quiet stretches.
* Repetition rates are roughly 0.2–1.6 Hz. Movement and its harmonics vary within the record. Each activity can excite an amplitude-modulated vibration with a prominent component crossing the tremor band and a weaker overtone in the same direction. Its direction is task dependent. The slow motion vector also contains changing gravity and need not align with this vibration. The three movements span distinct directions. Sensors may see impulsive contact and damped oscillations in arbitrary directions, including during tremor. Neither the largest peak nor a fixed axis is guaranteed to belong to the target.
* Nominal gravity is 9.81 m/s². Input includes axis offsets, slow bias variation, independent broadband sensor noise and rounding to 0.001 m/s² before processing. No calibration trace, synchronized video, subject ID or diagnosis is available. The number of calls, ordering and stress parameters provide no usable side information.

## Integration

Work in /workspace. Implement both of these existing modules, keeping their entry points. The first must perform per-record signal analysis and the second must combine the records and produce the reconstruction. Both files must change from the starter. Helpers within these files are unrestricted. Keep runner.py and kernels.py byte-identical. All four must be regular files. Symlinks are rejected. Only this path runs. A separate program or output file is ignored.

1. runner.process applies kernels.FeatureExtractWithProcess1 to each raw N by 3 record. It calls utils_watch.featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency) once per record in slot order. The first four arguments are float64 vectors of length N. The fourth is the processed magnitude channel, formed from the raw XYZ norm **before** channel processing. It is not a fourth spatial coordinate. The other arguments are 1.5 fs as an integer sample count, 0.5 as a fraction, and fs in Hz. Treat the inputs as read-only. Your return object is internal.
2. activity_combination_loader.ActivityCombLoader(records) receives the three return objects in order. The runner calls loader.merge_horizontal() once and passes that result to loader.reconstruct(merged). You may change the internal feature representation, including the fields and merge result. The starter's ID and severity columns are constant placeholders, with no label information.
3. Return one real numeric array convertible to float64, shape (3,N,3), indexed by slot, sample and axis. Every component must be finite. At every sample the Euclidean norm must be at most 2.0 m/s², an instrument range constraint. No omissions, phase alignment, rotation, lag search, rescaling, trimming or further filtering are applied by the reader.

The reference is the latent tremor acceleration alone, passed through the **same** record processing as the XYZ inputs. Each channel is centered on its whole-record mean and divided by its population standard deviation (divisor 1 at zero variance). A third-order Butterworth bandpass with edges 0.3 and 17 Hz is applied forward once with zero initial state, then the original standard deviation is multiplied back in. The mean is not restored. No padding, inter-record state or edge exclusion. The exact input operator is in kernels.py. Its filter phase and startup response are part of the reference. Your internal analysis boundaries are your choice.

## Readout

Use the following definitions for scoring. All calculations use float64. For each activity, score all complete windows of length L = 3 fs / 2 with starts 0, L/2, L, ... through N−L inclusive. There are 27 windows. No partial windows or padding. Every occurrence of a sample in overlapping windows counts. Let X be a reference window and Y the corresponding output window. Norms are Euclidean.

* R(X) = sqrt(mean over i of ||X[i]||²). Do not subtract the mean here.
* For C(X), set Z[i] = X[i] minus the three-component window mean. For each integer k from 0.13 fs to 0.30 fs inclusive compute sum of dot(Z[i],Z[i+k]) for 0 ≤ i < L−k, divided by L. C is the square root of the maximum of zero and all these lag values. No circular wrapping, overlap correction or variance normalization. Only the peak value counts, so equal maxima give identical scores.
* For P(X), take the per-axis one-sided power spectral densities returned by kernels.get_psd_values on the transposed window, with N argument L. This uses scipy.signal.welch with fs in Hz, segment length M = min(256,L), periodic Hann, constant detrend per segment, floor(M/2) overlap, M-point transform, density scaling and mean averaging. Start at zero and discard incomplete trailing segments. Keep bins with 3 ≤ f ≤ 8 Hz in increasing order. At each bin take the square root of the sum of the three densities times fs/M. P is the resulting vector. No frequency interpolation across devices.

## Acceptance

There are 16 hidden regimes with 32 triplets each. Each row below is an arithmetic mean over all eligible windows of all activities and subjects in the evaluation set. The time mean inside each window counts samples equally. Thus the two sample rates have equal weight per window. For conditional rows count eligible windows directly across the set, without averaging subject or regime rates. Both subsets are nonempty for each regime. Units throughout are m/s².

| Quantity | Window value | Eligible windows | Pooled upper limit |
| --- | --- | --- | ---: |
| E, vector error | mean over i of the Euclidean distance between X[i] and Y[i] | all | 0.0494 |
| Q, quiet leakage | R(Y) | R(X) ≤ 0.04 | 0.0157 |
| A, active amplitude error | absolute difference of R(X) and R(Y) | R(X) ≥ 0.13 | 0.0317 |
| C, periodicity error | absolute difference of C(X) and C(Y) | all | 0.0250 |
| P, spectral error | Euclidean distance between P(X) and P(Y) | all | 0.0363 |

In addition, recompute these means separately in **every** regime. Each must satisfy E ≤ 0.0725, A + 0.3 Q ≤ 0.0500 and P ≤ 0.0500. Periodicity error C must be ≤ 0.0344 in each of 12 individual stress regimes and ≤ 0.0365 in each of four combined stress regimes. Regime membership is fixed by acquisition conditions before scoring. All comparisons are inclusive without rounding or tolerance. Reward is 1 only if every check passes, otherwise 0.

Use deterministic CPU computation with the installed libraries, two cores and at most 3 GiB peak total memory including the reader. The full verifier has 600 seconds. A single Python process serves successive calls. Reserve stdin and stdout for the runner. Do not use external data, grader internals, files outside the implementation for inference, network access, process inspection or persistent state derived from other calls. Cache fixed filter constants if useful. The smoke script uses a shortened record and checks only the interface.
