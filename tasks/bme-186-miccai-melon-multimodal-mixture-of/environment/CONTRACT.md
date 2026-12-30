# Wrist monitor qualification

## Integration

Repair `preprocess.py` and `model.py` in `/workspace`. You may add local Python helpers. Leave `experts.py` and `readout.py` byte-identical. The evaluator verifies both files by SHA-256, imports your code and uses one `model.Monitor().eval()` instance. Each call is `monitor(wrist, witness, noise)`. Process each call independently and deterministically. No calibration across calls, external data, file or network inputs, evaluation inspection, process manipulation, monkeypatching, changes to the frozen computation or scoring shortcuts.

Use the following entry points on every call. They are instrumented at runtime.

* Call `preprocess.restore(wrist, witness, noise)` once. It returns the entire float64 array X, matching the monitor's X within 1e−12 maximum absolute error.
* Use `preprocess.compute_window_features` and `preprocess.create_spectrogram` at least once each to produce A and D from X. Their signatures and batching are flexible.
* Call the supplied `readout.Fusion` on both full views together in evaluation mode. Its parameters and buffers must match the supplied instance on every invocation. The last call must receive CPU float32 tensors equal to A and D cast to float32 in the shapes below. Return its output converted to float64 as P, with maximum absolute difference at most 1e−12. The four independent channels are bench indicators ordered from least to most mobile. They need not sum to one. Every window uses whole-shift context. The supplied frozen code defines the instrument.

Return a tuple `(X, A, D, P)` of finite NumPy float64 arrays. Use sensor order and chronology throughout. Every recovered sample must have Euclidean norm in [0.25, 2.5] g. The verifier independently recomputes both views from X and the scores from those views. Array tolerances below are maximum absolute differences.

The full test uses two CPU cores, no GPU, a 4096 MiB container and 8192 MiB storage. The verifier process including your code must finish within 540 s inside the 600 s evaluation budget. Peak process RSS including the evaluator must be at most 1280 MiB (Linux high-water mark). A structural probe with B = 2, N = 2400 is run before and after the twelve scored shifts. Both calls must pass all structural checks and agree within 1e−12 maximum absolute error on each array. The public interface check uses B = 1, N = 2400.

## Acquisition

The wrist clock is the target clock. Inputs `wrist` and `witness` are float64 NumPy arrays of shape (B,N,3) in g, last index local Cartesian x,y,z. The sensors have distinct fixed axis conventions. Each scored call covers a 12 h shift of B = 24 bursts, N = 7200 samples per burst. Sample (b,t) is at 1800 b + t/20 seconds, starting at zero. Only the first six minutes of each half hour are acquired. This is retrospective processing. The full shift is available. There are no signal samples, mechanical history or windows carried across the unrecorded intervals.

The target S is clean triaxial wrist acceleration including gravity in wrist coordinates. Smooth changes in orientation, respiratory excursions, rest and intermittent activity coexist. Activity includes cadence around 0.4–2.7 Hz, a second harmonic and smooth irregular acceleration. Typical active fluctuations are hundredths of g. Rest includes small movements. The finite, fully observed witness R records dynamic bed acceleration with gravity removed. Broadband vibration, drifting in-band tones, correlated axes and damped shocks can occur together.

## Timing and mechanical transfer

The following equations describe the synthetic bench, separately for each burst. All vectors are expressed numerically in g. The clock offsets, coupling coefficients, clean signal and derived states are unobserved.

1. Each 600-sample epoch j = floor(t/600) has a constant unknown reference delay k[j] + f[j] in samples. k is in {0,1,2,3} and f is continuous in [0.10,0.90]. Both can jump independently at every epoch boundary. Let U[t] = (1−f[j]) R[t−k[j]] + f[j] R[t−k[j]−1]. Set R and U at all negative indices to zero. No other sampling jitter is present.
2. The 12-vector Z[t] concatenates U[t], U[t−1], U[t−2] and U[t] times its own absolute value divided by 0.1, componentwise. Delayed taps use the epoch of their own sample. History persists across epoch boundaries.
3. The vector F[t] = G[t]ᵀ Z[t] uses a 12 by 3 matrix of dimensionless signed gains. Each entry varies by continuous linear interpolation between unknown values at 0, 1200, 2400, …, N, including the virtual right endpoint. Typical magnitudes are fractions of unity. These gains can vary between bursts.
4. A directional contact state m and a scalar loading state c depend on **clean** wrist motion. Start with m[−1] = S[0] and c[−1] = 0. In time order, including every lost or corrupted sample, use

       m[t] = 0.975 m[t−1] + 0.025 S[t]
       e[t] = ||S[t] − m[t]||₂²
       c[t] = 0.982 c[t−1] + 0.018 e[t] / (e[t] + 0.038²)
       pickup[t] = (1 + 0.70 c[t]) (F[t] + 0.65 m[t] (m[t]ᵀ F[t]))

   Neither state resets at clock changes or gain knots. The normal component of the transmitted vibration therefore depends on wrist orientation and on motion in preceding epochs.

The wrist measurement equals S plus pickup, independent zero-mean Gaussian white read noise and occasional unflagged electronic disturbances. The positive Python float `noise` is the per-axis noise SD in g, between 0.0025 and 0.0040 on scored shifts. Each disturbance is a random-direction vector of norm 0.08–0.48 g. Disturbances can be adjacent, border a gap or coincide with a loss. Finally, packet losses replace all three wrist components with NaN in internal runs of 1–5 samples. No saturation occurs. No quality labels are supplied.

## Array definitions

Let M = N/600. A window with zero-based index j in [0,M) contains local samples [600 j, min(600 j + 1200, N)). Use the available 600 samples of the last window as-is. Perform the signal operations in float64.

* X has shape (B,N,3). Report estimates everywhere including losses, at the original clock without added delay.
* A has shape (B,M,5), tolerance 1e−7. In order, report mean and sample SD of vector magnitude in g, mean and sample SD of signed x elevation in degrees, then dominant magnitude frequency in Hz. Magnitude is the square root of the sum of squared components. Elevation is the inverse sine of x divided by magnitude, ratio clipped to [−1,1]. SD uses divisor L−1 for window length L. Frequency is the bin index times 20/L for the largest absolute coefficient of the length-L real FFT of mean-subtracted magnitude, unwindowed, DC set to zero and Nyquist included. Choose the lowest index on ties and report zero for constant magnitude. The numerical reference uses NumPy float64 reductions over contiguous axes and SciPy FFT.
* D has shape (B,M,33,36), tolerance 1e−5 dB. Use the arithmetic mean across x,y,z as the signal in g. The image is the one-sided power spectrum by time frame, in increasing frequency and then chronological column order. Match `scipy.signal.spectrogram` with fs 20, periodic Tukey window of length 64 and shape 0.25, overlap 32, nfft 64, constant detrend per frame, spectrum scaling and PSD mode. Complete frames start at offsets 0,32,… within each minute. Discard incomplete frames. Entries are 10 log10(power in g² + 1e−10). No color mapping or rescaling. The last window has 17 real columns and 19 right padding columns fixed at −100 dB.
* P has shape (B,M,4), tolerance 2e−6 against frozen inference on the recomputed A and D. Use D with its padding, without any floor beyond the stated logarithm convention.

## Acceptance

There are 12 hidden regimes. Each supplies one shift. For each regime, the verifier has S, its corresponding arrays A*, D*, P* under the definitions above, a continuous synthetic movement envelope in [0,1] and the packet loss mask. Quiet samples have envelope < 0.05. Active pairs are consecutive samples in the same burst with both envelopes > 0.85 and both wrist packets received. These sets are fixed by the phantom independently of the estimates. Quiet samples include losses. The loss metric covers every missing sample regardless of envelope. RMS means the square root of the arithmetic mean of all squared scalar entries over the specified set, including all axes. MAE averages absolute scalar entries. Let E = X − S and ΔV[b,t] = V[b,t] − V[b,t−1].

Two dimensionless errors account for differences in movement intensity and gap difficulty. Their denominators depend only on the clean shift and masks. Define C as the MAE of ΔS on active pairs, in g per sample. Define L at each missing sample by componentwise linear interpolation between the nearest preceding and following **clean** S samples with received packets in that burst. Define H as the RMS of L − S on all missing samples in g. Compute C and H over the whole shift, including all axes. The constants 0.008 g per sample and 0.006 g in the denominators set nonzero scales even for very small changes.

| Error per shift | Mean ceiling | Individual ceiling |
|---|---:|---:|
| RMS of E on quiet samples, g | 0.00134 | 0.001705 |
| MAE of ΔE on active pairs divided by √(0.008² + C²) | 0.123 | 0.15 |
| RMS of E on lost samples divided by √(0.006² + H²) | 0.55 | 0.65 |
| MAE of A − A* after columnwise division by (0.005, 0.005, 0.3, 0.3, 5) | 0.0209 | 0.0277 |
| RMS of max(D,−75) − max(D*,−75) including padding, dB | 1.64 | 1.99 |
| MAE of P − P* over all scores | 0.0021 | 0.0029 |

Reward is 1.0 exactly when all structural checks pass, each unweighted arithmetic mean of the 12 shift errors is at most its mean ceiling and every shift meets every individual ceiling. Otherwise reward is 0.0. No rounding before comparison. The smoke script checks only the interface.
