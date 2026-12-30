# Closed-loop ultrasound phantom reconstruction

The array delivers nine blocks of beams into a synthetic gel phantom. The controller applies a temperature-dependent electronic trim before each new pad transition. The controller observes the actual temperature map. The worker receives only the bench parameters, prescribed drives, commissioning data, hydrophone scans and optical phase readings. The physical sequence is fixed independently of worker predictions. Temperatures are relative to ambient and the model is for bench evaluation only.

## Execution and causality

Implement the four existing methods below the lines marked `    # Extension point` in `models/encoder.py`, `models/model.py` and `models/decoder.py`. Preserve the exact prefix through the newline of each marker. Each edited file can be at most 4,000,000 bytes. Keep every other supplied file unchanged. All supplied files must remain regular files. You may add helper modules. Keep files world-readable and directories world-readable and traversable. Do not use symlinks outside the workspace.

The isolated Python 3 worker runs in /workspace as uid and gid 65534, with /workspace on its import path. CPU only, one numerical thread, no network. NumPy and PyTorch start seeded to 49. The verifier has 600 s in total with a 540 s processing deadline including worker startup and replay. Worker memory including children must stay within 3 GiB. Use a single process. The worker must return normally. Use stderr only for diagnostics.

The supplied `run.worker` loads one frozen evaluation model. Each independent phantom is one uninterrupted session of nine calls to `FieldModel.calibrate` and `Decoder.compound`, for epochs 0 through 8. At epoch 0 only, `run.execute` first calls `DualEncoder.frames`, the frozen forward and `Decoder.carriers`. The same kernel is used throughout the session. The worker merges each new update into the original commissioning dictionary, replacing epoch, drive and dwell and adding only the current acoustic and optical scan. The commissioning readings always describe epoch 0. No monitor or optical readings are supplied at epoch 0.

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
|capacity|12×12×12|voxel heat capacity C in [0.8,1.2] in normalized energy units per K|
|absorption|12×12×12|absorbed energy coefficient α in [0.6,1.4] in the same energy units per MPa² per unit dwell|
|conductance|3×12×12×12|positive-direction face conductances integrated over one substep in [0,0.09] in energy units per K|
|retain|scalar|uniform temperature retention in (0,1)|
|windows|8×1728|nonnegative temperature sensor weights W with row sums one|
|gain|32×8|controller gain G, first 16 rows in µs with zero column means over those rows, last 16 in log transmission|
|dwell|3×Q|positive effective dwell factors for the current drive block, already including frequency weighting|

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
|bridge|8×16|optical path sensitivity matrix J in dimensionless load coordinates|
|pitch|scalar|positive path change per fringe in the same coordinates|
|osd|scalar|positive optical noise standard deviation in path units before wrapping|
|fringe|8|wrapped optical phases in radians in [−π,π)|

## Required results and coherent field

1. `DualEncoder.frames(case)` returns a tuple of seven CPU torch.float32 tensors ordered by row 16b+s. In order these are ff volume (48,1,12,12,12), focal patch coordinates (48,64,3), ct volume (48,1,12,12,12), skull patch coordinates (48,64,3), frequency in Hz (48,), position in mm (48,3) and axis (48,3). Pass volume values unchanged. Both coordinate arrays use nonoverlapping 3³ patch centers (mean voxel positions) in z-fastest patch order. Normalize patch centers componentwise with 0 mm mapping to −1 and 96 mm to +1. Maximum absolute error per tensor is 2e-6.

2. `Decoder.carriers(case, raw)` receives frozen forward tensor (48,12,12,12). Return K, a complex128 NumPy array (3,1728,16) in MPa. For each sector the modulus is raw pressure clamped to [0,1]. Phase in radians is 2π f times the dot product of axis and voxel displacement from the focal center in mm divided by 1.5 mm/µs. Throughout, f = hz[b] / 10⁶ in MHz. Phase increases along propagation with zero phase at the focal center. Maximum complex absolute error is 3e-6 MPa.

3. `FieldModel.calibrate(case, kernel)` receives K and returns (D,A), two float64 NumPy vectors of length 16 for the current settled endpoint. D is residual delay in µs, with absolute mean at most 1e-7 and entries in [−7,7]. A is natural log amplitude transmission correction at 400 kHz with entries in [−1.5,0.95]. The parameters are shared by all bands.

4. `Decoder.compound(case, kernel, delay, log_tx)` receives K,D,A and returns float64 NumPy pressure (3,Q,12,12,12) in MPa. At voxel v, the physical pressure for weights w and any state X = [D,A] (concatenated) is

   `p(b,v,w,X) = abs(sum_s w[s] K[b,v,s] exp((f/0.4) A[s] + 2π i f D[s]))`.

   No conjugation, RMS conversion or extra normalization. Return this pressure for every current drive, within 5e-6 MPa absolute of independent synthesis using your D,A and reference K. Every pressure must be in [0,2] MPa. Each volume p must have a positive peak. Maxima are over all 1728 voxel values.

## Commissioning

The hidden initial state X₀ = [d₀,a₀] has zero mean delay, delay span at most 6.7 µs and log corrections in [−0.62,0.38]. Pilot readings equal p at X₀ for the corresponding pilot and pv, plus independent zero-mean Gaussian noise of standard deviation ps[b] and independent impulsive corruption with probability 0.09 per pilot. No trigger slips or baseline on pilots.

Each burst uses its own bv and X₀. Recorded slot j measures p for commanded slot (j+h) mod 7 with unknown integer h in [0,6]. Add baseline u+(j−3)r with |u| ≤ 0.03 and |r| ≤ 0.01 MPa, independent zero-mean Gaussian noise of standard deviation fs[b] and two impulses at adjacent recorded slots, including possible wrap (6,0). Within these ranges, slips, baseline coefficients and pair start positions are independent uniform draws for each burst and band. All impulses throughout have independent equiprobable signs and independent uniform magnitudes in [0.04,0.14] MPa for pilots and [0.045,0.14] MPa otherwise. All measurement errors are additive without clipping or rectification. Negative readings are possible.

## Block timing and pad mechanics

The initial temperature rise Θ₀ is zero in all 12³ focal voxels. The fast load z₀ and slow deformation c₀ are zero eight-vectors. The first drive block uses X₀ from commissioning. At each epoch e ≥ 1 the servo first sets a trim R_e from the temperature rise at the start of the block. It holds this trim during the entire scan and drive block. With tanh applied elementwise,

```
R_e = G tanh((W vec(Θ_e)) / (0.55 K))
z_e = rho z_(e−1) + jump + noise
c_e = beta c_(e−1) + (1−beta) z_e
X_e = X₀ + R_e + H [z_e,c_e]
```

Here vec uses C order. Square brackets denote a concatenated column. The first 16 rows of H produce delay changes in µs with zero mean over sectors. Its last 16 produce log transmission changes. At each epoch jump is zero with probability 0.55. Otherwise it is a uniformly chosen row of shocks. Noise has eight independent zero-mean Gaussian entries with standard deviation sd. Draw independently at each epoch. If the proposed X_e exceeds the stated settled delay or log transmission bounds, redraw that epoch’s jump and noise together until within bounds. The servo trim stays fixed during redraws.

### Hydrophone

The monitor samples a partial transition. In commanded slot l, with t = fraction[l], the state is

```
z(l) = (1−t) z_(e−1) + t z_e
c(l) = (1−t²) c_(e−1) + t² c_e
Y_l = X₀ + R_e + H [z(l),c(l)]
```

In particular the first slot already includes the new trim. Bounds on settled states apply to the endpoints. There is no clipping during the transition. For each band the detector starts at g_−1 = 0 and follows

`g_l = lag g_(l−1) + (1−lag) p(b,mv[b],monitor[b,l],Y_l)`.

It runs once in commanded order without wrap. In recorded order j the noiseless electronics output is

`g_((j+h) mod N) + u + (2j/(N−1) − 1) r`.

Each band and epoch has an independent uniform integer slip h in [0,N−1], uniform u in [−0.024,0.024] MPa and uniform r in [−0.019,0.019] MPa. Add independent zero-mean Gaussian noise of standard deviation ms[b] to each reading and exactly two impulses at a uniformly chosen circularly adjacent recorded pair. Measurement noise does not feed back into g.

### Optical bridge

After settling, before the drives, the bridge samples all eight optical paths simultaneously. A shared unknown reference displacement o is drawn uniformly on [0,pitch) anew each epoch. The noise η consists of eight independent zero-mean Gaussian draws with standard deviation osd. Its units are path displacement. Optical errors are independent of the load and hydrophone errors. For the current J, pitch and osd,

```
u = J [z_e,c_e] + o 1 + η
fringe = 2π ((u / pitch + 0.5) mod 1 − 0.5)
```

Here 1 is the all-ones vector and mod 1 is the fractional part in [0,1). The bridge has no electronic trim contribution. J may change at every epoch.

## Thermal feedback and conservation

The settled drives at X_e have no detector effects. Only these drives deposit energy. Temperature remains fixed throughout the block until all 3Q exposures are complete. For any block of pressure volumes P and entering temperature rise Θ_e, define the following update. It applies at every epoch including commissioning and the last epoch.

1. Deposit energy at every voxel v. Set `U(v) = C(v) Θ_e(v) + α(v) sum_(b,q) dwell[b,q] P[b,q,v]²`.
2. Perform **three** diffusion substeps. At the beginning of each substep let θ = U / C voxelwise. For every interior face joining v to its positive neighbor w along axis d, add `conductance[d,v] (θ(w) − θ(v))` to U(v) and subtract the same quantity from U(w). Apply all faces simultaneously using that substep’s starting θ. There is no flux through exterior faces. The last positive face on each axis has zero conductance. Total U is conserved during diffusion.
3. Set `Θ_(e+1) = retain U / C` voxelwise, applying cooling once.

No other heat source or sink acts. The true recurrence uses noiseless fields and sets the next servo trim. The scored recurrence starts at the same zero map and uses only committed submitted fields. No temperature or trim array is returned by the worker or supplied by the verifier.

## Scoring

Write p and T for one submitted and true settled volume. All norms are Euclidean over all entries. Define the following six losses per session from the nine immutable commitments. Every mean is arithmetic.

* For true state X_e = [d_e,a_e], let L_e = sqrt((2π·0.4·‖D_e−d_e‖/4)² + (‖A_e−a_e‖/4)²). This measures unwrapped phase and log transmission at 400 kHz. Commission is L₀.
* Tracking is the mean of L_e over epochs 1 through 8.
* Peak is the mean over all nine epochs of the worst `abs(max(p)/max(T) − 1)` across the 3Q volumes of that epoch.
* Field is the mean of ‖p−T‖ / ‖T‖ over all epochs, bands and drives.
* Half-max is the mean over the same volumes of 1 − 2 |M(p) ∩ M(T)| / (|M(p)| + |M(T)|). M(p) contains every voxel with p ≥ 0.5 max(p), including ties and disconnected components.
* Thermal scores the deposited energy density and accumulated temperature equally. For each epoch let S(v) = α(v) sum_(b,q) dwell[b,q] P[b,q,v]² be the energy deposited in that block alone. For each of S and the post-cooling temperature rise Θ_(e+1), compute ‖submitted−true‖ / ‖true‖ over the entire grid. Average both errors over all nine epochs (18 terms). Past contributions cannot be changed.

Use unrounded float64 scores and inclusive limits. For Field and Half-max, average over the 3Q volumes within each epoch, then across epochs. All true volumes have positive peaks. Each regime contains 76 independent sessions. Its score is the mean of their losses. The pooled score is the mean of the four regime scores. Replay does not contribute to the means. The interleaved regimes cover tilted geometry, shadowed sectors with delayed pad motion, persistent mechanics with high detector lag and thermal retention, and split apertures with dropped elements. No regime identifier is supplied.

|Regime|Commission|Tracking|Peak|Field|Half-max|Thermal|
|---|---:|---:|---:|---:|---:|---:|
|Oblique|0.007782|0.018226|0.009918|0.010825|0.011991|0.005765|
|Shadow|0.008778|0.017520|0.008921|0.010041|0.010986|0.005446|
|Memory|0.007559|0.015396|0.008079|0.009183|0.009957|0.005104|
|Dropout|0.008058|0.016275|0.009217|0.009403|0.009349|0.005531|
|Pooled|0.007916|0.016601|0.008898|0.009715|0.010412|0.005362|

Reward is 1 only if all 30 ceilings and every execution, integrity, interface, physical and replay check pass. Otherwise reward is 0. Evaluation may stop early on failure. After 64 completed sessions, if the sum of Tracking losses in each of the four regimes already exceeds 76 times its own ceiling, evaluation stops even if all remaining losses could be zero.
