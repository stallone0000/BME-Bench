# Regional response reconstruction

## Execution boundary

Implement only the bodies of `SpectrogramEncoder.restore` and `VolumeDecoder.calibrate` in `model.py`. Keep all other Python syntax in that file intact. Imports and local helpers may go inside these methods. The verifier checks the enclosing syntax tree and the exact bytes of `instrument.py`. No other submission file is required. A separate entry point is ignored.

Each call covers one complete subject. The grader uses separate persistent Python processes for the two methods and the unmodified outer cascade. All arguments are NumPy arrays. Treat them as read-only. Return one NumPy float32 or float64 array per method, with no additional outputs. The grader converts results to float64 before the next operation. Make each call a deterministic function of its arguments. No cross-subject state, communication between processes, access to verifier files or metadata, external data, network, GPU, runtime patching or diagnostic output to stdout. CPU only, two CPUs, keep total working memory including the harness below 3 GiB. The entire verification has 600 seconds. The verifier starts numerical libraries with one thread per process.

## Acquisition

Each graded subject has N = 144 independent epochs. The first M = 48 have paired noisy images. The rest are query epochs. All arrays share the same ordering. All indices start at zero. The smoke example uses smaller N and M. Epochs are separate trials with no continuity requirement. Within a subject both stages are offline and may use their entire input, including unlabeled query observations. Each image is a single simultaneous snapshot at time zero of its epoch. There is no inter-slice timing offset. No samples after the EEG window are available.

| Argument | Shape | Meaning |
|---|---|---|
| power | N × 16 × 12 × 10 | Standardized signed changes in scalp log spectral power from rest, ordered by electrode, frequency and time. NaN means unavailable, never a measured zero. |
| lead | 16 × 6 | Nonnegative subject-specific scalp sensitivities per regional unit, in electrode order around the head. No extra referencing, scale normalization or permutation is implied. |
| spectra | 6 × 12 | Nominal positive spectral profile of each source, sampled from a unit-peak Gaussian in bin coordinates. |
| atlas | 6 × 6 × 16 × 16 | Nonnegative regional maps in source order, then z, y, x. |
| mask | 6 × 16 × 16 | Boolean tissue support. |
| paired | M × 6 × 16 × 16 | Noisy BOLD percent signal changes from rest, zero outside tissue. |

These inputs are float32 except for the mask. Bin f represents a 2 Hz band centered at 2(f+1) Hz, lower edge inclusive and upper exclusive. DC is absent. Time t covers the half-open interval [−26+2t, −24+2t) seconds. There is no overlap or padding in the acquisition. The last frame ends six seconds before imaging. Voxel centers have coordinates (x−7.5, y−7.5, z−2.5) times (4,4,8) mm along right, anterior and superior directions. The entire slab is in one aligned space. No motion transform, resampling or registration is required.

The phantom models spectral contrasts directly. In the absence of interference, each regional modulation contributes its signed scalar amplitude times the corresponding lead column times its spectral profile. Contributions add. A region's actual peak can differ from nominal by up to one frequency bin in either direction, fixed per subject, without changing its width or continuous peak height. Profiles are sampled at the given bins without wrapping or renormalizing. Modulations include smooth background activity and localized positive and negative events. Regional units are dimensionless, with magnitude at most 2.

Expect additive sensor-specific broadband offsets, unequal noise, unmarked high-energy transients and full-epoch electrode losses. Several unobserved coherent emissions have fixed spatial and spectral patterns within a subject, with intermittent envelopes whose variance changes through the run. They may overlap the neural bands and scalp fields. Missingness and artifact severity vary. No artifact annotations or calibration labels for the latent modulations are available.

## Required outputs and fixed operators

1. `restore(power, lead, spectra)` returns the estimated regional modulations A for **all** epochs in shape (N,6,10), aligned to the input times. Every value must be finite in [−2,2].
2. The fixed encoder applies `features(A, spectra)` with nominal profiles, including for spectrally displaced subjects. It returns float32 `response` of shape (N,6,10). The fixed spatial operator `maps(atlas, mask)` returns float32 `basis` of shape (6,6,16,16). The source order is unchanged.
3. `calibrate(response, basis, paired)` returns the query BOLD coefficients B in shape (N−M,6), in percent signal change. Row i corresponds to epoch M+i. Every value must be finite in [−4,4].
4. The fixed decoder produces `volumes(B, basis)`, the linear superposition of the six unit-peak maps weighted by B, with no clipping. Volumes must be finite and exactly zero off-mask.

The executable definitions in `instrument.py` are authoritative. Local convolutions use zero padding and attention spans all ten time positions within each frequency row. Spatial scans flatten each axial slice in row-major and transposed row-major order, both forward and reverse. State starts at zero for each traversal, carries across row boundaries, and never carries between slices. Maps are masked and normalized separately. There is no temporal padding of the returned features.

Clean target responses use the same fixed encoder on true modulations. Each regional BOLD coefficient is a subject-specific linear functional of that region's ten clean responses, with no intercept. Its weights have a smooth positive peak roughly 6–14 seconds before the snapshot and a smaller negative lobe at longer lags. Timing, width, rebound and gain vary across regions and subjects. Calibration volumes include spatial noise, common offsets and occasional large regional corruptions. Query targets are clean. There is no obligation to return a fitted kernel.

## Binary evaluation

There are 12 hidden acquisition regimes, each with ten independent subjects. Compute five errors per subject over **query epochs only**. A, B and V below denote clean modulation, clean coefficients and clean volumes. A hat denotes a prediction. RMS is the square root of the arithmetic mean of squared individual entries over the specified set. No subject centering, scaling or weighting is applied.

| Error | Per-subject definition | Pooled maximum | Maximum for every regime |
|---|---|---:|---:|
| Source | RMS(Â−A) / RMS(A), all regions and times | 0.250 | 0.294 |
| Volume | RMS(V̂−V) / RMS(V), tissue voxels only | 0.192 | 0.230 |
| Structure | Mean of 1−SSIM over tissue centers | 0.0205 | 0.0283 |
| Active | RMS(B̂−B) where abs(B) ≥ 0.5 | 0.126 | 0.155 |
| Quiet | RMS(B̂) where abs(B) ≤ 0.04 | 0.081 | 0.095 |

For SSIM let x and y be the clean and predicted percent-change volumes. At each voxel use a centered 3 × 3 × 3 box with unit stride, separately for each epoch. Include zero background and pad beyond the slab with zeros. Every local mean divides by 27. Use population variances and covariance from raw moments, e.g. var(x) = mean(x²) − mean(x)².

```
SSIM = ((2 mean(x) mean(y) + 0.01) / (mean(x)² + mean(y)² + 0.01))
       × ((2 cov(x,y) + 0.03) / (var(x) + var(y) + 0.03))
```

Each scoring set is nonempty and both RMS denominators are positive. Regime values are arithmetic means over subjects. Pooled values are arithmetic means over regimes. Use float64 for scoring with no rounding, ranking, tie breaking or tolerance. Equality passes every bound. Reward is 1.0 only when all interfaces and physical bounds hold, every pooled error is within its limit and every regime clears every regime limit. All other outcomes score 0.0.
