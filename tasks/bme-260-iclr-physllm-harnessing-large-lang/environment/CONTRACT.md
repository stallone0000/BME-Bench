# Pulse reconstruction and rate readout

## Acquisition

Each record is an independent 40 s synthetic recording. The clock is 30 Hz. There are N = 1200 frames numbered 0 through 1199, with frame i at i/30 seconds. The entire record is available offline. There is no prior state, future record, warm-up period or unscored edge. All indices start at zero. All arrays are native NumPy float64, finite and real, with time last.

The inputs to `PulseSeries.recover(regions, context)` are

* `regions`, shape (8, 1200). Each row is a scalar pulse proxy from a tracked skin patch in an arbitrary linear encoder unit. Larger values of the physiological component indicate greater blood volume. Patch gains are positive, generally of order one, unequal and slowly varying. There is no fixed ranking of sites. All sites share the pulse clock and polarity.
* `context`, shape (3, 1200). The rows measure horizontal motion, vertical motion and illumination fluctuation respectively, each in approximately unit RMS, centered sensor units. They are simultaneous noisy measurements of interference sources. They contain no intentional pulse reference. The signs and strengths of their contributions can differ across patches and drift within the record. The optical response may depend on recent changes in the sources. No additional channel synchronization is needed.

The optical phantom combines a shared pulsatile component with motion, illumination, baseline variation, respiratory interference and independent sensor noise. Some tracking failures attenuate the pulse and introduce a strong transient, potentially shared across sites. No validity mask is available. Motion and illumination can be periodic and can overlap the cardiac band. A proxy can be dominated by interference for many cycles. All inputs are dense, with no missing-value codes.

The target y is the undisturbed central pulsatile component before site gains or interference. Its continuous phase advances at a varying cardiac rate in [46,162] bpm. The pulse has a dominant fundamental and weaker phase-locked second and third harmonics. Its reflected component changes slowly. Breathing can modulate both instantaneous rate and pulse amplitude. Preserve this modulation. Additive baseline drift is excluded. The target is centered and scaled to unit population standard deviation over the whole record. No time shift, sign change or gain adjustment is made during scoring.

## Installed interfaces

Edit the portions **below** the existing `# EDIT BELOW` markers in both files. Preserve each prefix byte for byte, including its marker. You can add helper functions or modules in /workspace. Keep the signatures and use only the supplied inputs and fixed code or constants. No model downloads, cross-record adaptation, case identification, side channels, external data, test access or verifier changes. Execution must be deterministic. Neither function may print to stdout. The stages run in separate Python processes with /workspace on the import path. Treat each call as independent. No files, process state or encoded messages may carry data between stages.

1. In `series.py`, the static method `PulseSeries.recover(regions, context)` must return one ndarray w of shape (1200,). Each sample estimates y at that same frame, in its standardized units. Require absolute mean at most 1e-6, absolute deviation of population standard deviation from 1 at most 1e-6, and every absolute value at most 6.
2. The instrument applies the fixed `PulseSeries(1200).forward` above the marker under CPU inference, with records stacked as rows. Its output for your row is z. This exact code defines the transfer function, including its boundary transients. The two branches use per-row population scales, 1e-5 stabilizer, first-sample initialization, temporal smoothing factor 0.8 and three levels of coif6 with zero extension. Reconstruction is in native sample order. The blend gives the wavelet branch weight 0.20. There is no additional normalization, phase compensation, padding or cropping. Do not apply the instrument yourself in recover.
3. In `post_process.py`, `track(z)` receives only that row, shape (1200,), and returns one ndarray h of shape (69,) in bpm. Report times correspond to frames c = 90 + 15j for j = 0 through 68 inclusive. Every estimate must be in [40,180] and consecutive estimates may differ by at most 24 bpm. Return real estimates without any required rounding.

The reference r[j] is the average cardiac rate over the one-second interval from frame c−15 to c+15. The simulator's rate at i describes the interval ending at i. Thus r[j] averages exactly the 30 latent rates at indices c−14 through c+15 inclusive, equivalently the pulse phase advance between the two endpoints in cycles times 60. It is independent of spectral bins and pulse peak locations. Report on the original clock including any instrument delay. Only these 69 slots are scored for rate. There is no prescribed internal estimation window or padding convention.

## Grading

The test consists of 12 hidden recording conditions with 40 records apiece. A record gives five losses, all minimized. Let Dv be the adjacent difference v[i+1] − v[i], with no wrapping or endpoint padding. RMS(v) is the square root of the arithmetic mean of squared entries. For any waveform v define E(v)[j] = RMS(v[c−30:c+30]) using the report centers above and Python half-open slices, 60 samples per window with no local centering.

| Loss | Per-record definition | Pooled ceiling | Each condition ceiling |
|---|---|---:|---:|
| Waveform | RMS(w − y) | 0.159 | 0.186 |
| Pulse slope | RMS(D(w − y)) / RMS(Dy) | 0.185 | 0.215 |
| Amplitude | RMS(E(w) − E(y)) | 0.0776 | 0.091 |
| Rate | mean absolute value of h − r, bpm | 1.23 | 1.42 |
| Rate change | mean absolute value of D(h − r), bpm per report step | 1.18 | 1.407 |

Each condition score is the arithmetic mean of its record losses, separately by column. Each pooled score is the arithmetic mean of the 12 condition scores. No trimming, per-sample reweighting, interpolation, ties to resolve or rounding. Compare in float64. Equality passes. All ten limits and every hard interface and physical bound must hold for reward 1. Any violation, exception, invalid output or timeout gives 0.

The verification budget is 600 seconds for the full suite including generation and both stages. Use at most 3 GiB total memory on two CPU cores, with no GPU. The included smoke test checks only import, array shapes, dtype and finiteness. This synthetic test is for engineering evaluation only. The included LICENSE and especially section 3.2 apply to the code and derivatives.
