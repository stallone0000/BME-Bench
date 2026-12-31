# Quantitative brain spectroscopy

## Integration

Implement `Engine.predict_ensembles(self, y, tissue, gain, sigma)` in `engine.py` and the inverse model in `Model.py`. Keep `Encoder_Model` as a subclass of `core.Decoder`. Its internal methods may change. The two Python files are the entire submission. The verifier copies them alongside the fixed `core.py` and `interface.py` into a clean directory. Leave those fixed files unchanged. A fresh Engine is instantiated per call in one persistent Python 3 process. Use only the four input arrays, the public code, installed packages and embedded constants. Do not use external files, inspection of tests, network access, other processes, cross-call state or assumptions about test order. Return deterministic results, without writing to stdout. The CPU environment has two cores. Keep total memory within 3 GiB and the complete verification within 600 seconds. The scoring process has a 580-second watchdog within that budget, including imports, worker startup and all calls. The worker must exit cleanly within 10 seconds after its final response.

## Inputs

All inputs are finite real float64 NumPy arrays. One call provides a complete square patch of V voxels. Graded sides are 16, the smoke side is 2. Row index i corresponds to zero-based row i // side, column i % side. Both coordinates increase along the stored axes, at 3.4 mm spacing. All arrays are registered at voxel centers. There are no missing voxels or supplied samples beyond the edges. Opposite edges are distinct. There is no time ordering across voxels or calls. All voxels within a call are available together.

* `y[V,114]` contains one real spectrum per voxel in unnormalized Fourier units.
* `tissue[V,2]` gives gray matter and focal abnormal tissue fractions in that order. The remainder is white matter. Fractions are nonnegative and sum to one including white matter.
* `gain[V]` is dimensionless local sensitivity in [0.7,1.3]. Concentrations in the output include this gain. For example, a nominal unit of creatine observed at gain 0.8 has amplitude 0.8.
* `sigma[V]` is the standard deviation of independent zero-mean Gaussian noise per real spectral bin, in the same units as y. Sparse additional gross errors of either sign occur at unknown bins. All bins count in clean-spectrum scoring.

The numerical reference levels before gain are `SCALE` in core.py for metabolites and approximately one for the broad component. These are scales, not fixed compositions. Tissue-specific contrasts and patch offsets are unknown. Other variations include smooth spatial changes over several voxels, local variation at individual voxels and focal concentration changes without matching tissue labels. Shift and phase have broad gradients and local disturbances. Decay varies with anatomy and position. Background curves may vary between adjacent voxels. One unknown knot count is shared within each patch. No tissue labels encode exact concentration values.

## Forward convention

Indices are zero-based, intervals include both endpoints unless stated otherwise. The fixed model in core.py defines the effective multiplet basis at 298.08 MHz. The first seven columns of `basis()` follow `NAMES` and the eighth is macromolecular. Their intrinsic decay is already included. A member has one row z per voxel. Column meanings and inclusive bounds follow.

| Columns | Quantity | Range |
|---|---|---|
| 0 | total creatine (tCr) | 0.25 to 6 |
| 1 through 6 | tNAA, Glx, tCho, mIns, Tau, GSH | 0 to 6 |
| 7 | macromolecule amplitude | 0 to 6 |
| 8 through 19 | K spline ordinates then exactly zero padding | −300 to 300 |
| 20 | shift f in Hz | −50 to 50 |
| 21 | extra decay d in inverse seconds | 0 to 110 |
| 22 | zero-order phase p in radians | −1.5 to 1.5 |

There are 512 samples starting at t=0 with dwell 0.00036 s. No discarded samples, initial delay correction, apodization, periodic spatial extension or zero filling is applied. For each column j, its contribution is the basis FID times amplitude z[j] and the common factor exp(−d t + i(p − 2π f t)). A positive shift lowers Fourier frequency. Apply an unnormalized negative-sign DFT, fftshift, take the real part and retain indices 301 through 414 inclusive. This uses truncated endpoints of the 3.88 to 1.8 ppm window at water reference 4.7 ppm. Bin b of the crop corresponds to 4.7 − (301+b−256)/(512 × 0.00036 × 298.08) ppm. Let M sum the seven cropped contributions and B denote the eighth.

The additive real baseline C uses `spline_matrix(K)` and the K ordinates. With h=114/(K−2), the knots are equally spaced from 0 to 114+h inclusive. The second derivative vanishes at the two outer knots. Bin b evaluates at h+b, without extrapolation. The clean spectrum is M+B+C. There is no further normalization or phase correction.

## Return value

Return a Python list of one to five tuples `(weight, K, z, logvar)`. Each weight is a positive scalar, shared across the patch. The sum must be within 1e−8 of one. Each K is a scalar equal to 3, 6, 9 or 12. `z[V,23]` holds the member means above and `logvar[V,7]` holds natural logarithms of within-member amplitude variances in squared output units, each from −24 to 2. Use finite real arrays convertible to float64. The physical bounds apply to means, without truncating predictive distributions.

Weights are normalized by their sum. Repeated conditions and equal weights are allowed, with no ranking or tie breaking. Each member is decoded separately. The verifier takes weighted means of the three component spectra, the seven amplitudes A and the field vector F=(f,d,p). Each predicted amplitude standard deviation s is the square root of the weighted mean of exp(logvar) plus the weighted population variance of member means. Ratios use the resulting A, with tCr in the denominator. A single member is valid.

## Scoring

For one patch let Δ denote estimate minus noiseless truth. Let q be the seven entries of SCALE. RMS denotes the square root of the arithmetic mean of squared entries, equally over every voxel and every indicated component or bin. No masking, clipping, sample correction, fitting after submission or optimal realignment is applied.

1. **Amplitude** is RMS(ΔA[j]/q[j]) over all seven metabolites.
2. **Ratio** is RMS(T × Δ(A[j]/A[0])/q[j]) over j=1 through 6. Each ratio uses its own tCr denominator. T is the noiseless tCr amplitude of that voxel. This weights errors by the strength of the reference signal.
3. **Field** is RMS(ΔF/(1 Hz, 6 inverse seconds, 0.1 radians)) over the three coordinates. Phase differences are direct.
4. **Background** is RMS of the stacked arrays ΔB/sigma and ΔC/sigma over both components and all bins, with each voxel's sigma broadcast along its spectrum.
5. **Spectrum** is RMS(Δ(M+B+C)/sigma) over all bins, using the latent clean spectrum before noise and corruption.
6. **Uncertainty** is the arithmetic mean over voxels and metabolites of the Gaussian continuous ranked probability score divided by q[j]. For error e=ΔA[j] and u=e/s the score before division is s × (u erf(u/√2) + (√2 exp(−u²/2) − 1)/√π).

Each of 12 regimes contains three independent patches. Each regime score is the arithmetic mean of its three patch scores, computed separately for each metric. Pooled scores are the arithmetic means of the 12 regime scores. All comparisons use unrounded double precision and include equality. Reward is 1.0 exactly when the submission runs successfully, all schema and physical constraints hold and every limit below is met. Otherwise reward is 0.0.

| Metric | Pooled maximum | Each regime maximum |
|---|---:|---:|
| Amplitude | 0.0487 | 0.053 |
| Ratio | 0.06 | 0.066 |
| Field | 0.258 | 0.288 |
| Background | 0.295 | 0.358 |
| Spectrum | 0.329 | 0.381 |
| Uncertainty | 0.026 | 0.0284 |
