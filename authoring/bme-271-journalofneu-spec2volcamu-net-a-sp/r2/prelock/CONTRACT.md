# Regional response reconstruction

## Execution boundary

Implement only the bodies of `SpectrogramEncoder.restore` and `VolumeDecoder.calibrate` in `model.py`. Keep all other Python syntax in that file intact. Imports and local helpers may go inside these methods. The verifier checks the enclosing syntax tree and the exact bytes of `instrument.py`. No other submission file is required. A separate entry point is ignored.

Each call covers one complete subject. The grader uses separate persistent Python processes for the two methods and the unmodified outer cascade. All arguments are NumPy arrays. Treat them as read-only. Return one NumPy float32 or float64 array per method, with no additional outputs. In split execution the grader converts results to float64 before the next operation and uses float64 basis values for volume synthesis. The direct cascade uses the returned types as written in model.py. Make each call a deterministic function of its arguments. No cross-subject state, communication between processes, access to verifier files or metadata, external data, network, GPU, runtime patching or diagnostic output to stdout. The CPU-only container has two CPUs and 4096 MiB. Numerical libraries start with one thread per process. The sum of peak resident memory (Linux VmHWM) of the parent and the two persistent method workers must be at most 2016 MiB. This sum includes the harness and excludes the separate cascade probe. The full verifier has 600 seconds. Each worker has 30 seconds to signal readiness. Each call has separate 45 second read deadlines for its header, metadata and output data. Leave model.py and instrument.py unchanged during execution.

Interface probes use (N,M) = (24,10) and (48,16). They enforce the same output constraints without accuracy scoring. On the smaller probe, the complete Reconstruction call must finish within 45 seconds, call each fixed operator once and agree with the split execution on all three arrays within maximum absolute difference 1e−5. Repeating the larger probe around an unrelated subject must reproduce both method outputs within maximum absolute difference 1e−7.

## Acquisition

Each graded subject has N = 144 epochs in three consecutive runs of equal size. The first M = 48 have paired noisy images. The rest are query epochs. All arrays share the same ordering. All indices start at zero. Only the first run is paired in scored data. The interface probes also have three equal runs, with pairing always by prefix. The public smoke uses arbitrary arrays for shape testing only. Epochs are separate trials in acquisition order. The waveform need not join across trials. Physiological state and recorder settings can persist between trials within a run. Within a subject both stages are offline and may use their entire input, including unlabeled query observations. Each image is a single simultaneous snapshot at time zero of its epoch. There is no inter-slice timing offset. No samples after the EEG window are available.

| Argument | Shape | Meaning |
|---|---|---|
| power | N × 16 × 12 × 10 | Standardized signed changes in scalp log spectral power from rest, ordered by electrode, frequency and time. NaN means unavailable, never a measured zero. |
| lead | 16 × 6 | Nominal nonnegative subject-specific scalp sensitivities per regional unit, in electrode order around the head. No extra referencing, scale normalization or permutation is implied. |
| spectra | 6 × 12 | Nominal positive spectral profile of each source, sampled from a unit-peak Gaussian in bin coordinates. |
| atlas | 6 × 6 × 16 × 16 | Nonnegative regional maps in source order, then z, y, x. |
| mask | 6 × 16 × 16 | Boolean tissue support. |
| paired | M × 6 × 16 × 16 | Noisy BOLD percent signal changes from rest, zero outside tissue. |

These inputs are float32 except for the mask. Bin f represents a 2 Hz band centered at 2(f+1) Hz, lower edge inclusive and upper exclusive. DC is absent. Time t covers the half-open interval [−26+2t, −24+2t) seconds. There is no overlap or padding in the acquisition. The last frame ends six seconds before imaging. Voxel centers have coordinates (x−7.5, y−7.5, z−2.5) times (4,4,8) mm along right, anterior and superior directions. The entire slab is in one aligned space. No motion transform, resampling or registration is required.

### Changes between acquisitions

The six regions form a ring in supplied order. There are no hidden permutations. Each run has one unknown cap displacement d in [−1,1] electrode spacings. For electrode e and region r the effective field is

```
L[e,r] = (1−abs(d)) lead[e,r] + abs(d) lead[(e−sign(d)) mod 16,r].
```

For each region the run also has an unknown peak shift δ in [−1.25,1.25] frequency bins. A nominal profile exp(−(f−μ)²/(2σ²)) becomes S[f] = exp(−(f−μ−δ)²/(2σ²)). Bin indices are used here, with no wrapping or renormalization. Before recorder scaling the neural component of power[n,e,f,t] is the sum over r of A[n,r,t] L[e,r] S_r[f]. The dimensionless regional modulation A has magnitude at most 2 and includes smooth background activity, quiet trials and localized positive and negative events.

Each run has its own unknown coherent interference. Each emission adds a fixed scalp pattern times a fixed spectral profile times a varying signed envelope. Patterns can overlap neural bands and fields, and envelope variance can change abruptly even within a run. Also expect additive sensor-specific broadband offsets, unequal noise, unmarked high-energy transients and full-epoch electrode losses (up to six electrodes per epoch). No artifact annotations, run parameters or ground-truth modulations are supplied.

### Two unobserved processes

The recorder exports contrasts on two scales. It switches between nominal and compressed settings independently of physiology. The entire finite epoch, including the neural sum, interference, broadband offsets, transients and background noise, is multiplied by a common positive factor. This factor is the setting times a small fluctuation in [0.956,1.044]. The nominal setting is 1. The compressed setting lies in [0.43,0.63] and is fixed within a run. Each setting covers 30–70% of a run, typically in short stretches. Before scaling, sensor and frequency dependent noise levels and sensor offsets are stable within a run. There is no reference channel. The required A is always in uncompressed units.

A separate two-state process models changes in vigilance. Each run starts afresh. Each state occupies 39.5–60.5% of a run. States alternate in bouts of 6–12 trials in scored data, with the last bout possibly truncated. Boundaries are unmarked. A state affects both early regional activity and vascular responsiveness. It is independent of the trial's event pattern. There is no clean state annotation even in the paired run.

The activity includes a weak signed shift across two opposing networks, even in otherwise quiet trials. Three contiguous regions on the ring shift together in expectation and the other three shift oppositely. Membership is unknown and stable across runs. The state reverses the expected signs. This component is strongest at the start of the window and tapers to zero by t=6. Typical early mean magnitude per region is 0.10–0.21 modulation units, with trial scatter of order 0.08 and additional background and events that can overwhelm or reverse the apparent pattern. The sum including this component is clipped to [−2,2] to give A. It is genuine activity. The assignment of the two patterns to higher and lower vascular response is unknown and subject-specific.

## Required outputs and fixed operators

1. `restore(power, lead, spectra)` returns the estimated regional modulations A for **all** epochs in shape (N,6,10), aligned to the input times. Every value must be finite in [−2,2].
2. The fixed encoder applies `features(A, spectra)` with nominal profiles, including for spectrally displaced subjects. It returns float32 `response` of shape (N,6,10). The fixed spatial operator `maps(atlas, mask)` returns float32 `basis` of shape (6,6,16,16). The source order is unchanged.
3. `calibrate(response, basis, paired)` returns the query BOLD coefficients B in shape (N−M,6), in percent signal change. Row i corresponds to epoch M+i. Every value must be finite in [−4,4].
4. The fixed decoder produces `volumes(B, basis)`, the linear superposition of the six unit-peak maps weighted by B, with no clipping. Volumes must be finite and exactly zero off-mask.

The executable definitions in `instrument.py` are authoritative. Local convolutions use zero padding and attention spans all ten time positions within each frequency row. Spatial scans flatten each axial slice in row-major and transposed row-major order, both forward and reverse. State starts at zero for each traversal, carries across row boundaries, and never carries between slices. Maps are masked and normalized separately. There is no temporal padding of the returned features.

### Vascular coupling

Let R be features(A, spectra) evaluated on the clean modulations cast to float32. Subsequent target arithmetic uses float64. Regional drives share a fluctuating vascular gain. At fixed vigilance it decreases smoothly with recent network load, measured from the earlier part of each trial. The unknown history length H in {3,4,5,6,7,8} and sensitivity midpoint k in [0.25,0.52] are subject-specific.

```
load[n] = sqrt(sum over all r and 0 ≤ t < H of R[n,r,t]² / (6 H))
gain[n] = 0.28 + 0.72 / (1 + exp((load[n] − k) / 0.035))
D[n,r] = reactivity[n] × gain[n] × sum over t of W[r,t] R[n,r,t]
```

The high-reactivity state has reactivity 1+q and the other 1−q. The subject-specific contrast q lies in [0.44,0.54]. Reactivity acts on the drive, without rescaling the load.

At lags 25−2t seconds, each W is a positive Gaussian normalized to unit discrete sum minus a smaller Gaussian, all multiplied by a regional gain in [0.78,1.22]. The positive center is 6.5–13.5 seconds and width (standard deviation) 1.5–3.5 seconds. The rebound center is 14.5–24.5 seconds, width 2.5–4.5 seconds and continuous height 0.06–0.24 times the largest sampled positive weight. There is no intercept.

For each source r an unknown fraction p_r in [0.21,0.41] drains to one unknown adjacent territory j_r, either (r−1) or (r+1) modulo six. Multiple sources may drain to the same destination. Redistribution is simultaneous, with no recirculation.

```
C[n,r] = (1−p_r) D[n,r] + sum over i with j_i = r of p_i D[n,i]
B = C × min(1, 3.8 / max(abs(C)))
```

The maximum is over all epochs and regions (use scale one for an all-zero C). Before this common gain adjustment each row sum of C equals the corresponding row sum of D. All kernel, history, sensitivity and drainage parameters remain fixed across runs. This is a property of the hidden targets. Only the returned estimates are graded, with no auxiliary parameter or conservation-residual submission. Calibration images contain the corresponding clean volumes plus spatial noise, per-epoch common tissue offsets and occasional large signed corruptions in individual regional maps. Query targets are clean.

## Binary evaluation

There are four hidden regimes crossing two acquisition stress families with two vascular stress families. Each regime contains 27 subjects, with all six histories represented and nine subjects in each of three equal-width sensitivity bands covering [0.25,0.52]. Compute five errors per subject over **query epochs only**. A, B and V below denote clean modulation, clean coefficients and clean volumes. A hat denotes a prediction. RMS is the square root of the arithmetic mean of squared individual entries over the specified set. There is no additional centering, scaling or weighting.

| Error | Per-subject definition | Pooled maximum | Maximum for every regime |
|---|---|---:|---:|
| Source | RMS(Â−A) / RMS(A), all regions and times | 0.214 | 0.219 |
| Volume | RMS(V̂−V) / RMS(V), tissue voxels only | 0.314 | 0.335 |
| Structure | sqrt(max(0, mean of 1−SSIM over all query tissue centers)) | 0.234 | 0.243 |
| Active | sum(abs(B̂−B)) / sum(abs(B)), both sums where abs(B) ≥ its subject-wide query 90th percentile | 0.215 | 0.225 |
| Quiet | RMS(B̂) where abs(B) ≤ 0.04 | 0.0386 | 0.040 |

For SSIM let x and y be the clean and predicted percent-change volumes. At each voxel use a centered 3 × 3 × 3 box with unit stride, separately for each epoch. Include zero background and pad beyond the slab with zeros. Every local mean divides by 27. Use population variances and covariance from raw moments, e.g. var(x) = mean(x²) − mean(x)².

```
SSIM = ((2 mean(x) mean(y) + 0.01) / (mean(x)² + mean(y)² + 0.01))
       × ((2 cov(x,y) + 0.03) / (var(x) + var(y) + 0.03))
```

Use linear percentile interpolation on the sorted absolute query coefficients across all regions, at zero-based position 0.9 × (count−1), including ties at the cutoff. Each scoring set is nonempty and all three error denominators are positive. Regime values are arithmetic means over subjects. Pooled values are arithmetic means over regimes. Use float64 for scoring with no rounding or numerical tolerance on the five error limits. Equality passes every bound. Reward is 1.0 only when all interfaces and physical bounds hold, every pooled error is within its limit and every regime clears every regime limit. All other outcomes score 0.0.
