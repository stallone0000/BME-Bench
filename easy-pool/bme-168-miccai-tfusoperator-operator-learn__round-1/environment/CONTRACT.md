# Online array calibration and pressure reconstruction

## Execution and causality

Implement the four existing methods below the lines marked `    # Extension point` in `models/encoder.py`, `models/model.py` and `models/decoder.py`. Preserve the exact prefix through the newline of each marker. Each edited file can be at most 4,000,000 bytes. Keep every other supplied file unchanged. You may add helper modules. Keep files world-readable and directories world-readable and traversable. Do not use symlinks outside the workspace.

The isolated Python 3 worker runs in /workspace as uid and gid 65534, with /workspace on its import path. CPU only, one numerical thread, no network. NumPy and PyTorch start seeded to 49. The verifier has 600 s in total with a 540 s processing deadline including worker startup and replay. Worker memory including children must stay within 3 GiB. Use a single process. The worker must return normally. Use stderr only for diagnostics.

The supplied `run.worker` loads one frozen evaluation model. Each independent phantom is one uninterrupted session of nine calls to `FieldModel.calibrate` and `Decoder.compound`, for epochs 0 through 8. At epoch 0 only, `run.execute` first calls `DualEncoder.frames`, the frozen forward and `Decoder.carriers`. The same kernel is used throughout the session. The worker merges each new update into the original commissioning dictionary, replacing epoch and drive and adding only the current scan. The commissioning readings always describe epoch 0. No monitor traces are supplied at epoch 0.

Use only the inputs received so far in this session and the supplied model. You may retain session state. Reset it at epoch 0. The verifier commits and scores each response before generating the next packet. No lookahead, revisions or feedback. Two sessions are replayed in reverse session order in a fresh worker. Delay, log transmission and pressure must reproduce byte for byte. Seed any randomness accordingly. Treat all inputs and frozen behavior as read-only. No training, alternate call path, external data, cross-session inference, process inspection, verifier access or communication outside this interface. Only the returned tensors and arrays are scored. All outputs must be finite.

## Geometry and arrays

All indexing starts at zero. Grid axes are (x,y,z) in C order, z fastest, increasing left to right, anterior to posterior and inferior to superior. Coordinates in mm start at the lower corner of a 96 mm cube. The focal center is (48,48,48). All ROIs have 12³ voxels at 1 mm spacing parallel to these axes. Voxel (i,j,k) is at its ROI center plus (i,j,k) minus 5.5 on each axis. No input padding or resampling. The network retains its internal padding.

Cases are dictionaries of NumPy arrays. Real inputs default to float64. Scalars are zero-dimensional arrays. There are three bands b and 16 sectors s. There are P=304 pilots, B=64 bursts and Q=4 requested fields per band in scored data. Use the actual lengths in the arrays. The smoke fixture uses smaller counts and dummy data with no physical target.

|Key|Shape|Meaning|
|---|---|---|
|epoch|scalar|int64, 0 through 8|
|hz|3|250000, 400000, 500000 Hz in order|
|ff|3×16×12×12×12|float32 free-field peak MPa, focal ROI|
|ct|16×12×12×12|float32 relative bone density in [0,1] in each skull ROI|
|axis, pos, skull_center|each 16×3|unit propagation vector toward focus, source position and skull ROI center in mm|
|pilot, burst, drive|3×P×16, 3×B×7×16, 3×Q×16|complex128 commanded weights for commissioning pilots, commissioning bursts and current settled fields|
|pv, bv|3×P, 3×B|int64 flat focal voxel indices, one per pilot or entire burst|
|coarse, fine|3×P, 3×B×7|pilot and burst readings in recorded order, MPa|
|ps, fs|each 3|positive commissioning noise standard deviations by band, MPa|
|response|32×16|calibrated coupling response matrix H|
|shocks|8×8|rows are possible abrupt changes in fast load|

Epochs 1 through 8 also include the following arrays. N is 18 or 20. All flat voxel indices are in [0,1727]. All commanded weights are dimensionless with magnitude at most 1/16, including zeros.

|Key|Shape|Meaning|
|---|---|---|
|rho, beta|each scalar|fast and slow retention in (0,1)|
|sd|scalar|positive load innovation standard deviation|
|monitor|3×N×16|complex128 probe weights in commanded order|
|mv|3|int64 flat focal voxel per band for this scan|
|fraction|N|fraction of the transition reached at each commanded slot, in [0,1]|
|lag|scalar|envelope detector retention in [0,1)|
|trace|3×N|recorded detector outputs in MPa|
|ms|3|positive trace noise standard deviations by band, MPa|

## Required results and coherent field

1. `DualEncoder.frames(case)` returns a tuple of seven CPU torch.float32 tensors ordered by row 16b+s. In order these are ff volume (48,1,12,12,12), focal patch coordinates (48,64,3), ct volume (48,1,12,12,12), skull patch coordinates (48,64,3), frequency in Hz (48,), position in mm (48,3) and axis (48,3). Pass volume values unchanged. Both coordinate arrays use nonoverlapping 3³ patch centers (mean voxel positions) in z-fastest patch order. Normalize patch centers componentwise with 0 mm mapping to −1 and 96 mm to +1. Maximum absolute error per tensor is 2e-6.

2. `Decoder.carriers(case, raw)` receives frozen forward tensor (48,12,12,12). Return K, a complex128 NumPy array (3,1728,16) in MPa. For each sector the modulus is raw pressure clamped to [0,1]. Phase in radians is 2π f times the dot product of axis and voxel displacement from the focal center in mm divided by 1.5 mm/µs. Throughout, f = hz[b] / 10⁶ in MHz. Phase increases along propagation with zero phase at the focal center. Maximum complex absolute error is 3e-6 MPa.

3. `FieldModel.calibrate(case, kernel)` receives K and returns (D,A), two float64 NumPy vectors of length 16 for the current settled endpoint. D is residual delay in µs, with absolute mean at most 1e-7 and entries in [−7,7]. A is natural log amplitude transmission correction at 400 kHz with entries in [−1.5,0.95]. The parameters are shared by all bands.

4. `Decoder.compound(case, kernel, delay, log_tx)` receives K,D,A and returns float64 NumPy pressure (3,Q,12,12,12) in MPa. At voxel v, the physical pressure for weights w and any state X = [D,A] (concatenated) is

   `p(b,v,w,X) = abs(sum_s w[s] K[b,v,s] exp((f/0.4) A[s] + 2π i f D[s]))`.

   No conjugation, RMS conversion or extra normalization. Return this pressure for every current drive, within 5e-6 MPa absolute of independent synthesis using your D,A and reference K. Every pressure must be in [0,2] MPa. Each volume p must have a positive peak and satisfy `abs(max(p)/max(T) − 1) ≤ 0.12` for its noiseless truth T. Maxima are over all 1728 voxel values.

## Commissioning

The hidden initial state X₀ = [d₀,a₀] has zero mean delay, delay span at most 6.7 µs and log corrections in [−0.62,0.38]. Pilot readings equal p at X₀ for the corresponding pilot and pv, plus independent zero-mean Gaussian noise of standard deviation ps[b] and independent impulsive corruption with probability 0.09 per pilot. No trigger slips or baseline on pilots.

Each burst uses its own bv and X₀. Recorded slot j measures p for commanded slot (j+h) mod 7 with unknown integer h in [0,6]. Add baseline u+(j−3)r with |u| ≤ 0.03 and |r| ≤ 0.01 MPa, independent zero-mean Gaussian noise of standard deviation fs[b] and two impulses at adjacent recorded slots, including possible wrap (6,0). Slips, baseline coefficients and pair positions may differ across bursts and bands. All impulses throughout have independent equiprobable signs and independent uniform magnitudes in [0.04,0.14] MPa for pilots and [0.045,0.14] MPa otherwise. All measurement errors are additive without clipping or rectification. Negative readings are possible.

## Coupling and monitor scans

The synthetic pad model has dimensionless fast load z and slow deformation c, each an eight-vector. Both start at zero. At epoch e ≥ 1 the hidden settled state obeys

```
z_e = rho z_(e−1) + jump + noise
c_e = beta c_(e−1) + (1−beta) z_e
X_e = X₀ + H [z_e,c_e]
```

The matrix multiplies a concatenated column vector. Its first 16 rows produce delay changes in µs with zero sector mean. Its last 16 produce changes in log transmission. At each epoch jump is zero with probability 0.55. Otherwise it is a uniformly chosen row of shocks. The load noise has independent zero-mean Gaussian entries with standard deviation sd. Draw independently at each epoch. If a proposed settled state exceeds the specified delay or log transmission bounds, redraw that epoch’s jump and load noise together until it lies within bounds.

Monitor slots sample the transition before the requested fields. In commanded order l, let t = fraction[l] and Y_l = (1−t) X_(e−1) + t X_e. For each band the detector starts at g_−1 = 0 and follows

`g_l = lag g_(l−1) + (1−lag) p(b,mv[b],monitor[b,l],Y_l)`.

The detector runs once in commanded order with no wrap. In recorded order j the noiseless electronics output is

`g_((j+h) mod N) + u + (2j/(N−1) − 1) r`.

Each band and epoch has an independent uniform integer slip h in [0,N−1], uniform u in [−0.024,0.024] MPa and uniform r in [−0.019,0.019] MPa. Add independent zero-mean Gaussian noise of standard deviation ms[b] to each reading and exactly two impulses at a uniformly chosen circularly adjacent recorded pair. Measurement noise does not feed back into g. The requested drives use the settled X_e, with no detector effects. Probe scans are excluded from exposure.

## Scoring

Write p and T for a submitted and true settled volume. All norms are Euclidean over all entries. Let d_e and a_e be the delay and log transmission components of X_e. Define these six losses per session.

* Commission is sqrt((2π·0.4·Derr₀)² + Aerr₀²), the RMS error in complex log response at 400 kHz using unwrapped phase.
* Delay is the mean over all nine epochs of Derr_e = ‖D_e−d_e‖ / 4 in µs.
* Transmission is the mean over all nine epochs of Aerr_e = ‖A_e−a_e‖ / 4.
* Field is the mean of ‖p−T‖ / ‖T‖ over all epochs, bands and requested drives.
* Half-max is the mean over the same volumes of 1 − 2 |M(p) ∩ M(T)| / (|M(p)| + |M(T)|). M(p) contains every voxel with p ≥ 0.5 max(p), including ties and disconnected components.
* Exposure uses equal dwell and fixed impedance. The cumulative squared-pressure map E_e sums p² voxelwise across all bands and requested drives from epoch 0 through e inclusive. Form Etrue_e identically from T. Average ‖E_e−Etrue_e‖ / ‖Etrue_e‖ over all nine prefixes. Past contributions cannot be changed.

Use unrounded float64 scores, arithmetic means and inclusive limits throughout. For field and half-max, average the 3Q volume losses within each epoch, then average across epochs. Each regime contains 72 independent sessions. Its score is the mean of their losses. The pooled score is the mean of the six regime scores. Replay does not contribute to the means. Rows describe evaluation conditions, with no regime identifier in the input.

|Regime|Commission|Delay|Transmission|Field|Half-max|Exposure|
|---|---:|---:|---:|---:|---:|---:|
|Oblique|0.00810|0.01360|0.01325|0.02490|0.02690|0.00925|
|Split|0.00800|0.01340|0.01240|0.02440|0.02650|0.00865|
|Shadow|0.00860|0.01210|0.01250|0.02250|0.02400|0.00805|
|Late|0.00810|0.01330|0.01260|0.02430|0.02640|0.00850|
|Memory|0.00810|0.01310|0.01190|0.02380|0.02620|0.00840|
|Dropout|0.00860|0.01310|0.01300|0.02420|0.02610|0.00895|
|Pooled|0.00810|0.01290|0.01240|0.02360|0.02560|0.00850|

Reward is 1 only if all 42 ceilings and every execution, integrity, interface, physical and replay check pass. Otherwise reward is 0. Evaluation may stop early on failure.
