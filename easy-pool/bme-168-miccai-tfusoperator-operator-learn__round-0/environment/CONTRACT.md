# Array calibration and field reconstruction

## Execution

Implement all four methods below the existing `    # Extension point` lines in `models/encoder.py`, `models/model.py` and `models/decoder.py`. Keep those lines, the exact bytes before them and all other supplied Python files and weights unchanged. Each of the three edited files may be at most 4,000,000 bytes. You may add helper modules. Keep everything readable and directories traversable by uid 65534. The worker runs as that uid in /workspace, using isolated Python 3 with /workspace added to the import path. PyTorch and NumPy are seeded to 49 at worker startup. Seed any additional randomness. Use CPU only, with a combined memory budget of 3 GiB and a 600 s verifier timeout for the whole suite.

`run.execute` defines the call order. The model returned by `bank.load()` stays in evaluation mode across cases. There is no training, feedback, causal stream or cross-case state. Treat inputs as read-only. Do not replace the supplied call sequence, modify frozen behavior, use external data, inspect verifier state or communicate outside the method interface. No CLI, output files or saved predictions are consumed. Return finite values. Diagnostic messages may go to stderr.

## One case

The input is a dictionary of NumPy arrays. Indexing is zero-based, C order, with grid axes (x,y,z) and z fastest. Physical coordinates in mm increase left to right, anterior to posterior and inferior to superior. The origin is the lower corner of a 96 mm cube. Its focal center is (48,48,48). All ROIs have 12³ voxels at 1 mm spacing, parallel to these axes. Voxel (i,j,k) is at its ROI center plus (i,j,k) minus 5.5 on each axis. No resampling or padding is applied to the inputs. Only the supplied internal convolutions use their existing padding. Measurements are independent steady-state peak magnitudes, with no temporal integration.

There are three bands b and 16 sectors s. P is the number of pilot shots per band, B the number of seven-shot bursts per band and Q the number of requested fields per band. Read these lengths from the arrays. Expect P in [240,360], B in [48,80] and Q in [2,10]. Unless specified, real arrays are float64.

|Key|Shape|Meaning|
|---|---|---|
|hz|3|250000, 400000, 500000 Hz in order|
|ff|3×16×12×12×12|float32 free-field peak MPa, focal ROI|
|ct|16×12×12×12|float32 relative bone density [0,1] in the sector's skull ROI|
|axis, pos, skull_center|each 16×3|unit propagation vector toward focus, source position in mm and skull ROI center in mm|
|pilot, burst, drive|3×P×16, 3×B×7×16, 3×Q×16|complex128 dimensionless drive weights in commanded order, magnitude at most 1/16 including muted channels|
|pv, bv|3×P, 3×B|int64 flat focal indices in [0,1727], one position per shot or whole burst|
|coarse, fine|3×P, 3×B×7|pilot and burst readings in MPa in recorded order|
|ps, fs|each 3|per-band positive noise standard deviations in MPa for coarse and fine|

## Required results

1. `DualEncoder.frames(case)` returns a tuple of seven CPU torch.float32 tensors for the supplied forward, ordered by row 16b+s. In order these are ff volume (48,1,12,12,12), focal patch coordinates (48,64,3), ct volume (48,1,12,12,12), skull patch coordinates (48,64,3), frequency in Hz (48,), position in mm (48,3) and axis (48,3). Pass the given volume values unchanged. Both coordinate arrays use nonoverlapping 3³ patch centers (mean voxel positions) in z-fastest patch order. Normalize physical positions componentwise with 0 mm mapping to −1 and 96 mm to +1. Maximum absolute error per tensor is 2e-6.

2. `Decoder.carriers(case, raw)` receives the frozen forward tensor (48,12,12,12). Return K, a complex128 NumPy array (3,1728,16) in MPa. For each sector the modulus is its raw pressure clamped to [0,1]. Phase in radians is 2π f times the dot product of axis and voxel displacement from the focal center in mm, divided by 1.5 mm/µs. Here and below f is hz[b] in MHz, i.e. hz[b] / 10⁶. The phase convention is positive along propagation, with zero phase at the focal center. Maximum complex absolute error is 3e-6 MPa.

3. `FieldModel.calibrate(case, kernel)` receives K and returns (D,A), two float64 NumPy vectors of length 16. D is residual sector delay in µs with absolute mean at most 1e-7 and each entry in [−5.5,5.5]. A is natural log amplitude transmission correction at 400 kHz in [−0.8,0.55]. Truth is common to the three bands. True delays span at most 6.7 µs with mean zero and true log corrections lie in [−0.62,0.38].

4. `Decoder.compound(case, kernel, delay, log_tx)` receives K,D,A and returns float64 NumPy pressure (3,Q,12,12,12) in MPa. For any drive vector w, the physical pressure at voxel v is the magnitude of the coherent sum over sectors of

   `w[s] K[b,v,s] exp((f/0.4) A[s] + 2π i f D[s])`.

   No conjugation, extra scale, RMS conversion or normalization. Return this pressure for every drive, within 5e-6 MPa absolute of independent synthesis with your calibration and the reference K. All pressures must be in [0,2] MPa. Each volume must have positive peak and relative peak error at most 0.12 against the hidden truth.

## Acquisition model

The noiseless reading uses the same pressure definition with the true calibration. Each pilot corresponds directly to its pilot vector and pv. Each burst has an unknown integer slip h in [0,6]. Recorded slot j corresponds to commanded slot (j+h) modulo 7 at the indicated bv. Its additive electronic baseline in MPa is u + (j−3)r with |u| ≤ 0.03 and |r| ≤ 0.01, fixed within that burst. Pilots have neither slip nor baseline. There is no wrap between bursts. Nuisances may change independently between bursts and bands.

Both channels add independent zero-mean Gaussian noise with the supplied standard deviations. Pilots also have independent impulsive corruption with probability at most 0.12 per reading. Each burst has exactly two impulsive corruptions at adjacent recorded indices, including the circular pair (6,0). Impulses have independent random signs and absolute magnitudes uniform in [0.04,0.14] MPa for pilots and [0.045,0.14] MPa for bursts. These are additive errors with no rectification or clipping. Negative readings are possible. Requested drive fields are noiseless.

## Scoring

All interface and physical checks must pass on every case. For a phantom let d,a be true delay and log correction. For each requested volume p and its truth t, use every voxel, with masks M(p) = {v where p[v] ≥ 0.5 max(p)} and likewise for t. Include all ties and disconnected components. Norms are Euclidean. The last three losses below are arithmetic means over the 3Q volumes of that phantom. Peak refers to maximum value, without a location tie-break.

|Loss|Per phantom or volume|Pooled ceiling|Regime ceiling at 0.0025 MPa|
|---|---|---:|---:|
|Delay RMS (µs)|‖D−d‖ / 4|0.00221|0.00261|
|Log transmission RMS|‖A−a‖ / 4|0.00580|0.00660|
|Relative field error|‖p−t‖ / ‖t‖|0.00518|0.00615|
|Half-maximum loss|1 − 2 size(M(p) ∩ M(t)) / (size(M(p)) + size(M(t)))|0.00540|0.00634|
|Relative peak error|abs(max(p) / max(t) − 1)|0.00219|0.00269|

There are 12 hidden regimes of 24 independent phantoms each. For each loss take the arithmetic mean within each regime. The pooled score is the unscaled arithmetic mean of those 12 means. Each regime also has its own ceiling equal to the table's last column multiplied by the mean of its fs entries across bands and phantoms divided by 0.0025 MPa. This accounts for differences in measurement precision. All comparisons are inclusive, using unrounded float64 scores. Reward is 1 only if every check and all five pooled and 60 regime limits pass, otherwise 0.
