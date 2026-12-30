# Wrist monitor qualification

## Integration

Work in `/workspace`. Repair both `preprocess.py` and `model.py`. You may add local helpers. Leave `experts.py` and `readout.py` byte-identical. The evaluator imports your Python source and calls `model.Monitor().eval()(wrist, witness, noise)` once per shift. One instance handles all shifts, independently and deterministically. No calibration across calls, file or network inputs, exam inspection, process manipulation, changes to the frozen model, or scoring shortcuts. Use CPU only. The full evaluation has 600 s with two cores. Target peak memory below 3 GiB including the evaluator.

The call must use these existing entry points, instrumented at runtime.

* `preprocess.restore(wrist, witness, noise)` returns the entire recovered array X in one call.
* Use `preprocess.compute_window_features` and `preprocess.create_spectrogram` to produce the two views of X. You may change their signatures and batch windows.
* Use the supplied `readout.Fusion` on both full views together, in evaluation mode, on CPU float32 tensors in the shapes below. Return its last output unchanged apart from conversion to float64. Its four independent channels are bench indicators ordered from least to most mobile. Every output window uses whole-shift context. The channels need not sum to one. The frozen weights define the instrument, with no training required.

Return a tuple `(X, A, D, P)` of finite NumPy float64 arrays. Use the sensor order and chronology below throughout. All windows and bursts are evaluated. The verifier recomputes the views and scores from X and checks maximum absolute disagreement for each array. Every sample must have Euclidean norm in [0.25, 2.5] g. Breaching the range, API, frozen computation or consistency limits fails the submission.

## Acquisition and interference

One evaluation call covers a 12 h shift starting at time zero. Both inputs are NumPy float64 arrays of shape (B,N,3), in g (one standard gravity), last index local Cartesian x,y,z. The sensors have distinct fixed axis conventions. No rotation between them is supplied. B = 24 separately acquired bursts, N = 7200 samples per burst. Sample (b,t) is at 1800 b + t/20 seconds. Each burst records the first six minutes of its half hour. Only acquired bursts have outputs. No interpolation, lag history, or windows across the unrecorded intervals. This is retrospective processing, so the entire shift is available. The single smoke call uses B = 1, N = 2400 with the same conventions.

The target S is clean wrist acceleration including gravity in wrist coordinates. The synthetic wrist has smoothly changing orientation, respiratory excursions, rest and intermittent activity. Movement includes cadence varying roughly within 0.4–2.7 Hz, a second harmonic, slow posture changes and smooth irregular acceleration. Characteristic active fluctuations are on the order of hundredths of g. Rest still includes small motion. The witness R is synchronized dynamic bed acceleration with gravity removed, including drifting tones, broadband vibration and occasional shocks. It is finite and fully observed.

Wrist entries with all three axes NaN are lost packets in runs of 1–5 samples, internal to the burst. All remaining readings are sums of S, mechanical pickup, independent zero-mean white Gaussian read noise (the positive Python float `noise` is its per-axis SD in g), and occasional unflagged single-sample electronic disturbances. A disturbance is a vector with random direction, norm 0.08–0.48 g. Disturbances can be adjacent or coincide with lost data. There is no saturation or time jitter.

The bench's mechanical transfer is linear in the following 12 input channels, in order.

* Three axes of R at t, then at t−1, then at t−2. Negative sample indices are zero.
* Three instantaneous nonlinear channels, one per axis, each equal to the current reading times its absolute value divided by 0.1 g.

Each wrist axis receives its own weighted sum of all channels. Each dimensionless gain varies continuously by linear interpolation between unknown values at indices 0, 1200, 2400, …, N, including the virtual right endpoint. There is no reset of lag history at internal knots. Typical gains are fractions of unity and can have either sign. Coupling and orientation vary across bursts. No latent motion, interference or quality annotations are supplied.

## Array definitions

Let M = N/600. A window with zero-based index j in [0,M) contains local samples [600 j, min(600 j + 1200, N)). Use the available 600 samples of the last window as-is. Perform the signal operations in float64.

* X has shape (B,N,3). Report estimates everywhere including losses, at the original clock without added delay.
* A has shape (B,M,5), tolerance 1e−7. In order, report mean and sample SD of vector magnitude in g, mean and sample SD of signed x elevation in degrees, then dominant magnitude frequency in Hz. Magnitude is the square root of the sum of squared components. Elevation is the inverse sine of x divided by magnitude, ratio clipped to [−1,1]. SD uses divisor L−1 for window length L. Frequency is the bin index times 20/L for the largest absolute coefficient of the length-L real FFT of mean-subtracted magnitude, unwindowed, DC set to zero and Nyquist included. Choose the lowest index on ties and report zero for constant magnitude. The numerical reference uses NumPy float64 reductions over contiguous axes and SciPy FFT.
* D has shape (B,M,33,36), tolerance 1e−5 dB. Use the arithmetic mean across x,y,z as the signal in g. The image is the one-sided power spectrum by time frame, in increasing frequency and then chronological column order. Match `scipy.signal.spectrogram` with fs 20, periodic Tukey window of length 64 and shape 0.25, overlap 32, nfft 64, constant detrend per frame, spectrum scaling and PSD mode. Complete frames start at offsets 0,32,… within each minute. Discard incomplete frames. Entries are 10 log10(power in g² + 1e−10). No color mapping or rescaling. The last window has 17 real columns and 19 right padding columns fixed at −100 dB.
* P has shape (B,M,4), tolerance 2e−6 against frozen inference on the recomputed A and D. Use D with its padding, without any floor beyond the stated logarithm convention.

## Acceptance

There are 12 hidden regimes. Each supplies one shift. For each regime, the verifier has S, its corresponding arrays A*, D*, P* under the definitions above, a continuous synthetic movement envelope in [0,1] and the packet loss mask. Quiet samples have envelope < 0.05. Active pairs are consecutive samples in the same burst with both envelopes > 0.85. These sets are fixed by the phantom independently of the estimates. Both include lost samples when applicable. RMS means the square root of the arithmetic mean of all squared scalar entries over the specified set, including all axes. MAE averages absolute scalar entries. Let E = X − S.

| Error per shift | Mean ceiling | Individual ceiling |
|---|---:|---:|
| RMS of E on quiet samples, g | 0.00168 | 0.00189 |
| RMS of E[b,t] − E[b,t−1] on active pairs, g per sample | 0.00248 | 0.00327 |
| RMS of E on lost samples, g | 0.00770 | 0.0117 |
| MAE of A − A* after columnwise division by (0.005, 0.005, 0.3, 0.3, 5) | 0.0250 | 0.0299 |
| RMS of max(D,−75) − max(D*,−75) including padding, dB | 1.86 | 1.97 |
| MAE of P − P* over all scores | 0.00216 | 0.00296 |

Reward is 1.0 exactly when all structural checks pass, each unweighted arithmetic mean of the 12 shift errors is at most its mean ceiling and every shift meets every individual ceiling. Otherwise reward is 0.0. No rounding before comparison. The smoke script checks only the interface.
