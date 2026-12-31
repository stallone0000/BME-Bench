# Calibration contract

## Instrument and timing

Each independent stream consists of 12 calibration/measurement pairs in acquisition order. At each step you receive **only** the current calibration video. Each exposure is a separate 10 s recording at 30 frames/s with 300 samples. Within an exposure frame n has time n/30 s for n = 0,…,299. All channels are synchronous. Use the entire calibration window if desired. There is no continuity of phase or known gap across exposures. Commit one real spatial/color projection before the paired measurement starts. The measurement, its labels and its scores never become inputs, even on the following step.

A video is a NumPy float64 array of shape (300,10,3) in time, region, RGB order. Regions 0–7 are registered skin patches in cyclic order around the face. Regions 8–9 are nonperfused reference surfaces visible to the same camera. Region identity is stable within a camera setup. Values are temporal-mean-subtracted optical density in units of 0.001 natural-log absorbance. Positive excursions mean less reflected light. There are no missing frames, masks, spatial interpolation requirements or implicit samples outside the clip. Flatten region then color in C order, so column 3r+c corresponds to region r and color c with R=0. No label, rate, setup identifier, patient identifier or prior training set is available.

## Physical family

These are additive small-signal optical phantoms. For either exposure the centered 300 by 30 observation has a perfusion contribution p aᵀ, illumination L, motion M and sensor noise E. The components are latent. Statistical scales below describe the family, not extra numerical acceptance tests.

* The desired pulse p has mean zero and unit population RMS. Its positive polarity corresponds to increased blood absorption. It has a drifting fundamental (roughly 40–160 beats/min), respiratory amplitude modulation and weaker second and third harmonics. Phase and rate trajectory may differ between the two exposures.
* The nonnegative spatial color signature a has zero reference entries and arithmetic mean green sensitivity 1 across skin regions. Typical skin color ratios R:G:B are around 0.4:1:0.26, with camera and regional variation. Skin perfusion strength is heterogeneous. The same signature applies across a pair.
* Two spatially mixed illumination sources include shared brightness and chromatic changes. Two more sources model tracking motion with signed, spatially varying sensitivities and weaker coupling to the references. Each can contain slow variation, oscillations in the heart band, harmonics and broadband jitter. Motion may occur in bursts. Interference can exceed pulse amplitude severalfold. A source may nearly disappear during calibration and return in the paired measurement.
* Disturbance transfer patterns are constant within an exposure and drift between exposures. A camera setup can persist, change abruptly or return within a stream. Within a setup, the pulse signature and per-channel noise scales persist. The four disturbance patterns are approximately stable, with small perturbations. A new setup initially exposes all four sources. Revisited setups may have reduced excitation. Sensor noise is temporally white before centering, independent across channels with unequal scales, typically a fraction of one pulse unit per channel. Calibration and measurement have independent noise realizations.

## Source and state interface

Modify only text between the exact `# BEGIN EDIT` and `# END EDIT` lines in each of the two files. Leave the marker lines intact, exactly once per file. The verifier checks the remaining source, including whitespace, against the distributed version after universal newline conversion. Helpers and imports can live inside either editable region. No other submission files are needed or loaded as entry points.

1. `utils.util.observations(video, memory)` returns your evidence object. Its type is your choice.
2. `trainer.propose(evidence, student, teacher, memory)` receives that object, two copies of the pre-step residual arrays, and the same mutable dictionary. Return one real numeric array convertible to float64 with shape (10,3), finite entries and Frobenius norm at most 2.
3. The fixed `RppgEstimatorTrainer.continue_tta` in trainer.py takes the original calibration and proposal and commits the effective head v. This source defines the exact transformation, crop ordering, normalization, numerical guards and update timing. The fixed code runs independently in the evaluator. The residual arrays start at zero and are supplied as float64 copies of float32 state on the **next** step. Modifying copies cannot change the engine. Both residuals and the initially empty memory dictionary reset before step 0 of every stream.

The engine works in float32. Its eight spatial views omit adjacent pairs with wraparound modulo 8, without cropping in time. Crop i masks regions i and (i+1) modulo 8 for i = 0,…,7. Masked values are zero and the two references remain visible. Index ties in stable sorts favor lower indices. The proposal is a base head, not an increment to the previous proposal. No other coefficient, postfilter, delay, sign adjustment, normalization or lag alignment is applied to the measurement. With v flattened to 30 entries, the measured waveform is y = (p aᵀ + L + M + E)v. Keep the effective pulse gain g = aᵀv within [0.2,1.8] **on every pair**. This is an engineering guard against polarity reversal, signal collapse and extreme amplification.

## Scores

For each measurement, compute the following five losses. Lower is better. All 300 frames count equally. For a vector z, sd(z) is the square root of the mean of (z − mean(z))², with divisor 300.

| Loss | Pair definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Gain | abs(g − 1) (see regime adjustment below) | 0.0112 | 0.069 |
| Light | sd(Lv) | 0.077 | 0.095 |
| Motion | sd(Mv) | 0.0635 | 0.0795 |
| Noise | sd(Ev) | 0.295 | 0.45 |
| Spectrum | 0.5 times the sum over b of abs(S(y)[b] − S(p)[b]) | 0.0295 | 0.0442 |

Gain and spectral distance are dimensionless. The three interference values are in pulse RMS units. For S(z), use integer b from 40 through 179 beats/min inclusive. At each b, take the squared magnitude of the sum over n of z[n] h[n] exp(−2πi b n / 1800), where h[n] = (1 − cos(2πn/299))/2. Floor each power at 1e−12 and divide by the sum of the floored powers. This is a direct projection with no extension or padding. The scoring implementation is `utils.util.single_psd_hr` on float32 samples with Fs=30 and return_type='psd'. No peak selection is scored. Convert the two normalized spectra to float64 before subtraction. All other scoring after the float32 head is committed uses float64.

There are 12 hidden regimes, each with 16 independent streams of 12 pairs. Take the arithmetic mean of pair losses within each regime and the arithmetic mean of those 12 vectors for pooling. The per-regime Gain ceiling applies to the regime mean Gain **plus** 2 times that same regime’s mean Noise divided by √300. This adds a two-standard-error allowance for detector noise in a pulse-amplitude projection over 300 frames. It is a budget on the sum, so larger noise leaves less room for gain bias. The pooled Gain test uses only mean abs(g − 1). The other four regime ceilings apply directly to regime means. No rounding before comparison. A reward of 1 requires every pooled and regime mean at or below its ceiling, all per-pair guards, finite results and valid execution. Any failure gives 0.

## Execution

Use deterministic, offline CPU code with the installed libraries. Budget for two CPU cores, at most 3 GiB total working memory and a 600 s verifier timeout for the entire suite. Use the memory dictionary for all mutable cross-step information. On replaying a stream after an intervening stream and resets, the maximum absolute difference across corresponding proposal entries must be at most 1e−12. The memory check sums the peak resident sizes of the evaluator and worker, with a limit of 3072 MiB. Do not share state across streams, access evaluation code or data, depend on test order or seeds, alter the harness, or use side channels. Standard input and output are reserved for the worker. Send optional diagnostics to standard error. The supplied smoke check exercises the interface on a tiny artificial input outside the scored distribution.
