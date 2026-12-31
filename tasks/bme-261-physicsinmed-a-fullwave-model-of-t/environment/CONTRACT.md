# Transmission imaging contract

## Submission

Append Python source after the final comment in `/workspace/relaxation_parameters.py`. Preserve every existing byte, including the newline. Only this module is submitted. The evaluator checks its original prefix and executes the appended source separately in the same module namespace. Keep the supplied functions and globals intact. The entry point is the existing `reconstruct(rows, hertz, lengths, data, sigma)`. It computes the calibrated material responses and calls your function

```python
invert(spectra, hertz, lengths, data, sigma)
```

Return one plain NumPy float64 array of shape (N*N, 2). Its columns are volume fractions for constituents 1 and 2. Every value must be finite and nonnegative. Each row sum must be at most 1 + 1e-12. Constituent 0 occupies the remainder, computed as one minus the row sum without clipping. These are hard physical and interface checks for every scan. No rescaling or permutation is applied to submitted maps.

Use only the arguments for each scan. No file access, network, subprocesses, introspection of the evaluator, external state or inter-scan adaptation. Standard library numerical code, NumPy and SciPy are available. Any randomness must be reproducible. The grading process uses an isolated Python 3 worker in a temporary directory on two CPU cores. NumPy and SciPy BLAS thread pools start limited to one thread for numerical reproducibility. Keep total working memory under 3 GiB. Budget 540 seconds for worker startup and all 384 calls together, with a 600 second outer verifier timeout. Runtime within the budget carries no points.

## Coordinates and arrays

All inputs are real float64 arrays. All indices start at zero. The square field has N by N cells of side 2 mm. Cell (row i, column j) has flat index i*N+j and centre (2j+1-N, 2i+1-N) mm. The origin is the field centre, x points right and y points down. No padding, wrapping or exterior contribution. Infer N from the last dimension of lengths. Graded scans use N=12. Array sizes in the single smoke test are smaller.

* `lengths[V,D,N*N]` gives exact chord lengths in mm, indexed by view, detector channel and cell. Each view is a parallel bundle. Channels increase along the positive normal to the beam. The supplied lengths are authoritative, including partial intersections, limited coverage and zero-length reference paths. The exterior reference fluid is removed. Different views reuse detector indices. V is between 12 and 18 and D is 18 for graded scans.
* `hertz[F]` contains positive, strictly increasing, equally spaced frequencies in Hz, in the 1 to 15 MHz range. F is 9 for graded scans. These are co-registered measurements of a static cross-section. There is no time series, motion between bands, processing latency or causal window.
* `spectra[3,F,2]` contains the calibrated small-signal response of the three constituents in order 0, 1, 2. Component 0 is pressure loss in dB/mm, positive for attenuation. Component 1 is signed phase delay in ns/mm relative to 1540 m/s. Positive means slower. Delays are referenced to the incident carrier at the entrance plane, with the reference-fluid traversal time subtracted. They are phase delays, not group delays. The library processes one calibration row per constituent. A row holds speed in m/s, nominal loss coefficient in dB/cm at 1 MHz, dimensionless exponent, frequency scale, strength gain, then the 18 parameters in `_relaxation_param_keys(4)` order (dimensionless stretching, rates in inverse seconds). No row inference is required.
* `data[V,D,F,2]` contains measured path totals in dB and ns, in the same order and sign convention. `sigma` has the same shape and units. Positive entries are the standard deviations of independent zero-mean Gaussian read noise, excluding drift and corruption. Zero sigma means missing and the corresponding data value is a zero placeholder. A measured zero with positive sigma is valid. Entire paths may be missing.

## Measurement meaning

At each cell the clean per-mm response is the volume-weighted sum of the three material responses. The clean measurement is its line integral using the supplied lengths. Measurements contain additive instrument offsets common to a view and offsets common to a detector index, superposed. Each has a loss intercept in dB, a loss tilt in dB multiplying the normalized frequency coordinate from -1 at the first band to +1 at the last, and a frequency-independent clock offset in ns. Offsets vary across scans and can be several times the read noise. No gauge for separating view and channel offsets is evaluated.

Some paths suffer coherent delayed echoes across bands, including correlated gain and onset errors. Individual delay samples can also have a signed whole-cycle unwrapping error (one period in ns at that frequency). Missingness and corruption are unlabelled except for the sigma mask. Data are already in the specified log-amplitude and unwrapped delay units. Treat the submitted field as a single static specimen. Each constituent can have a low, gradually varying background fraction and localized positive enhancements. Irregular, partially filled cells and overlapping structures occur. No inclusion count, shape, instrument coefficients, angular range or homogeneous boundary values are supplied.

## Evaluation

Each of 12 acquisition regimes contains 32 independent phantoms. Define E as the estimated two-column array minus the true array U. The following six scan scores are **mean squares** over the entries specified, including both constituents wherever both are selected. All selections are nonempty. Comparisons are strict as printed. Equality with a mask boundary is excluded.

1. Quiet tissue uses both columns of E in cells where the maximum of the two true fractions is below 0.20.
2. Inclusion strength uses entries where the corresponding U exceeds 0.32.
3. Cross-talk uses entries where the corresponding U is below 0.16 and the other true fraction in the same cell exceeds 0.32.
4. Detail uses the differences between E values at adjacent cells in the same column of E, over all horizontal and vertical neighbours. Count each undirected pair once per constituent with equal weight, no diagonal, boundary extension or division by pitch.
5. Loss uses errors in clean path loss (dB) on an independent probe acquisition.
6. Delay uses errors in clean path phase delay (ns) on that same acquisition.

For the probe, the two maps use identical rows and the library responses at 11 linearly spaced frequencies from 1.5 through 14 MHz inclusive. For each of 16 independently sampled beam normals there are 15 parallel lines with signed offsets equally spaced from -12 to 12 mm inclusive. The normal is (cos θ, sin θ), with θ in [0, π). Each line contributes its exact intersection length per cell. Use the clean line integral above, without any instrument terms or noise, for both maps. All lines and bands count equally. Probe geometry and truths are held by the evaluator. There is no alignment, best shift, wrapping correction or gain matching before comparison.

Take the square root of the arithmetic mean of the scan scores on each axis, separately over all 384 scans and over each group of 32. This gives equal weight to scans even when masks differ in size. All six pooled RMSEs and every regime RMSE must be at or below their respective limits in float64, without rounding. The reward is binary. Any failed check, invalid output, exception or timeout earns zero.

| RMSE | Pooled limit | Limit in each regime |
|---|---:|---:|
| Quiet tissue fraction | 0.0153 | 0.0172 |
| Inclusion strength fraction | 0.059 | 0.0793 |
| Cross-talk fraction | 0.0159 | 0.0181 |
| Detail in fraction differences | 0.0368 | 0.045 |
| Loss in dB | 0.139 | 0.175 |
| Delay in ns | 3.44 | 4.07 |
