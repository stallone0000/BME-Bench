# Scan reconstruction contract

## Deliverable

Work in `/workspace` with Python 3, NumPy and SciPy on CPU. Implement `CalibrateRSC.maps` in `src/calibrate.py` and `Reverse.condition` in `sde_lib.py`. The two regions **below** the literal `# EDIT BELOW` lines are editable, including the constructor of `Reverse`. Helpers and imports can live there. Keep the markers, the bytes above them and `utils.py` unchanged. The verifier imports only those three source files with an empty `src/__init__.py` in an isolated directory. A separate executable or saved image is never called.

The fixed parts of these modules define the numerical engine, including the scaling of its conditional field. Do not replace, shadow, patch or intercept any fixed code or alter its state. The only information available for an acquisition is its scan and the engine arguments. Preserve input arrays and the calibration kernel. Keep working state local to one scan. Do not inspect the grader, files, process environment, seeds or other scans. Use deterministic numerical operations, no subprocesses, downloads or external files. The worker is persistent. Treat each scan independently, with no learning across scans.

## Acquisition

One scan is a square 2D phase-encode plane after transformation along readout. No slice or time interpolation is involved. Coordinates are zero-based and arrays use `[coil, row, column]` order with row increasing downward and column rightward. Both spatial dimensions have length N. Both image and frequency origins are at (N/2,N/2). Pixel spacing is 0.6 mm in each direction. Shifts in the data are in **pixels**. Fourier bins at (i,j) have frequencies `u=(i-N/2)/N` and `v=(j-N/2)/N` in cycles per pixel. F is the unitary centered 2D discrete Fourier transform with negative exponent and factor 1/N, independently per coil. The inverse uses the positive exponent. No padding, cropping or frequency extrapolation outside the N by N grid is scored. The Fourier grid is periodic. Calibration patches use only complete windows inside the central square. The fixed full-grid kernel uses circular boundaries.

The object has nonnegative magnitude, smooth spatial phase and piecewise smooth tissue with partial-volume boundaries, texture and small bright walls around dark lumens. The effective receive field includes the object phase. The complex coil truth T is the product of this field and the common magnitude. The sum of squared receiver magnitudes is one at each pixel. The nominal array can differ from the effective field by smooth coil-dependent amplitude and phase changes and common phase. There is no known phase reference for a separate single-channel object. T itself has an absolute complex reference. No post-hoc alignment, gain or phase correction is applied by the scorer.

Each sampled site belongs to exactly one segment, shared by all coils. If the segment has parameters (dy,dx,phi), its noiseless measurement at (i,j) equals

`F(T)[:,i,j] * exp(1j * (phi - 2*pi*(u*dy + v*dx)))`.

This describes an effective phase ramp of the entire coil signal. There is no extra transformation of the receiver map. Positive dy and dx mean increasing row and column. Phase is in radians. Segment zero is the central reference. Segment indices are identifiers, with no temporal smoothness guarantee. All samples are available together. There is no causal window or deadline within a scan.

The scan object contains the following fields. Floating arrays use native NumPy float64, complex arrays complex128 and labels int64.

| Field | Shape | Meaning |
|---|---|---|
| data | C,N,N | Complex measurement plus independent centered Gaussian noise on real and imaginary parts. Missing sites are exactly zero. |
| labels | N,N | Integer segment index from 0 through J, or -1 for absent. Use labels for support even when a measured value vanishes. |
| nacs | scalar int | Even side A of the fully sampled central square. Both axes use the half-open interval [(N-A)/2,(N+A)/2). Only these sites have label 0. |
| nominal | C,N,N | Complex prescan sensitivity, unit root sum of squares. |
| monitor | J+1,3 | Real approximate (dy,dx,phi) per segment, with additive error and exact zero first row. Values are unwrapped. |
| noise | scalar float | Standard deviation per real component in the same arbitrary linear units as data. |

Graded scans have even N from 64 to 96, 4 to 10 coils, A from 14 to 22, and 4 to 12 nonreference segments with measurements in each. Support outside the central square is irregular with variable density. The ratio of total to sampled sites lies between 4 and 10. Noise lies between 0.003 and 0.015. True shifts have component magnitudes at most 2 pixels and true phase offset at most 1.6 radians. Monitor error per component is bounded by 1.2 pixels or 1 radian. Independent scans can differ in anatomy, contrast, array, coverage and acquisition errors. The tiny smoke input is for interface checking only and falls outside the graded size range.

## Engine interfaces and hard requirements

* `maps(self, scan)` returns a finite complex128 ndarray of shape (C,N,N) in image coordinates. Every pixel must satisfy `abs(sum_c |maps_c|^2 - 1) <= 1e-7`. A common pixelwise phase convention is free. `self.img_kernel` is the calibrated image-domain symbol with output coil first and input coil second.
* The engine constructs `Reverse(scan, csm, calibration)` once per scan. The second argument is a copy of the returned maps. The last argument is the calibration instance. Each call to `condition(self, x, timestep, sigma, variance)` receives a copy of the current complex128 coil image, an integer level and two positive real scalars. All 56 levels are visited once in descending order from 55 to 0. The initial image is zero. Sigma is the engine's current noise scale and variance is the difference of squared scales `sigma_current**2 - sigma_next**2`, with next scale zero at level 0. These are engine parameters, distinct from acquisition noise.
* Return a pair of plain finite NumPy arrays. The first is the complex128 conditional score in coil image coordinates (C,N,N), in inverse signal units, with real and imaginary components corresponding to the respective image components. The second is a float64 array of segment parameters (J+1,3) in monitor order. Row zero must be exactly zero. Every row must satisfy `abs(dy)<=3`, `abs(dx)<=3`, `abs(phi)<=pi`. No wrapping is performed.
* Every engine iterate must be finite with individual complex moduli at most 4. The scored image X is the engine state after level 0. The scored parameters P are those returned at that level. No intermediate score field or pose is compared to a hidden trajectory.

## Image and physical acceptance

All norms below are Euclidean over every indicated coil, direction and site, with complex modulus. A site mask leaves other axes intact. Write `b=sqrt(sum_c |T_c|^2)`, `a=sqrt(sum_c |X_c|^2)`. Let B contain sites with `b > 0.10*max(b)`, U the sites labeled -1, and M the other sites. W is the hidden vessel neighborhood including wall, lumen and a perivascular rim. It contains pixels with at least half of their 3 by 3 equal-area phantom subpixel centers inside any outer vessel contour expanded by 1.1 pixels in its local elliptical radial coordinate. W is defined before partial-volume smoothing. D stacks forward differences of one pixel in row and column with wraparound, no division by spacing. Apply W to the difference origins after differencing. Let H(P,X) denote the noiseless measurement defined above for X with parameters P, using the observed labels.

| Error | Per-scan value | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Foreground | norm((a-b)[B]) / norm(b[B]) | 0.0668 | 0.0803 |
| Missing spectrum | norm(F(X-T)[U]) / norm(F(T)[U]) | 0.219 | 0.254 |
| Wall detail | norm(D(a-b)[W]) / norm(D(b)[W]) | 0.260 | 0.326 |
| Phase quadrature | norm(imag(X * conj(T))[B]) / norm((abs(T)^2)[B]) | 0.00640 | 0.00815 |
| Acquisition | norm((H(P,X)-data)[M]) / norm(data[M]) | 0.0359 | 0.0560 |

All denominators are positive. Norms are computed in double precision. For the missing spectrum the two transforms are evaluated separately before subtraction. No rounding, clipping or exclusion of outliers is applied. The 12 regimes have eight independent planes each. Each regime uses the arithmetic mean of its eight values for each error. The pooled value is the arithmetic mean of the 12 regime means. All comparisons are inclusive at equality. There are no ranking ties to resolve.

Reward is 1 only if all five pooled limits, every regime limit and all hard checks pass. Otherwise it is 0. The evaluation command has 570 seconds for the whole suite, including imports and scoring, within the 600-second verifier allocation. The worker must terminate normally within 10 seconds of receiving end of input. Use at most 3 GiB total memory, no GPU. There is no speed bonus.
