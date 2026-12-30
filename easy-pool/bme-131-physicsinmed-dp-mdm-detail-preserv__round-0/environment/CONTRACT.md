# Acquisition and reconstruction contract

## Deliverable

Edit the code **below** the line `# Editable implementation below` in both
`sampling.py` and `SAKE.py`. Helpers may live in either editable region.
Keep each prefix through that line byte-identical. Keep `engine.py` and
`physics.py` byte-identical. Each of these four modules must be a regular
file of at most 1 MiB. Only those files enter the scoring process.

Use standard Python, NumPy and SciPy in the installed CPU environment.
Each scan gets a fresh interpreter, with one BLAS thread and no writable
working directory. Return values in memory. Keep stdout empty. Treat the
inputs as read-only. Do not replace fixed functions at runtime, alter the
execution environment, inspect the verifier, use external data, identify
specific test cases or supply precomputed answers. A separate executable
or saved reconstruction has no effect on the result.

## Signal convention

The desired image X is a complex transverse signal on an H by W grid.
Magnitude is in normalized scanner units, phase in radians. The object
has compact support, piecewise smooth tissue, partial-volume boundaries,
fine structures and a spatially smooth background phase. No absolute
phase or scale fitting is performed during scoring.

Image indices start at the top left, row first. The coil spectrum K at a
frequency bin is the orthonormal two-dimensional DFT of the pointwise
product of X with that coil's sensitivity. The forward exponent has
negative sign. Only the frequency axes are shifted to put DC at
`(H//2,W//2)`. The coil index is always last. Coil sensitivities are
complex and their squared magnitudes sum to one at every pixel, to
floating-point precision. No additional receiver scaling applies.

A scan is a dictionary with the following entries. Let C be the coil count
and S the number of shots including the reference.

| Field | Type and shape | Meaning |
|---|---|---|
| y | complex64 H,W,C | Acquired spectrum, zero outside acquisition |
| sens | complex64 H,W,C | Known receive maps in image coordinates |
| shot | int16 H,W | -1 for absent bins, 0 for the central 9 by 9 reference, 1 through S-1 for peripheral shots |
| nav | complex64 S,5,5,C | Independent acquisitions of the central 5 by 5 bins, same order as y, one for each shot |
| noise | float64 C | Main noise standard deviation per real or imaginary component in each coil |
| nav_noise | float | Navigator noise standard deviation per component |

The supported grids are even with 16 to 112 samples along each axis,
4 to 12 coils and 2 to 9 shots. Both central squares include their
centers and are symmetric about DC. Sampling outside the reference
can be random, density-varying or periodic and can differ in coverage
and direction between scans. The shot map is authoritative. Each bin
has at most one main readout. Shot numbers index the navigator array
directly. No temporal interpolation, image padding or spatial resampling
is part of acquisition. The DFT uses the original grid with origin (0,0).

For row r and column c the dimensionless frequency coordinates in
cycles per pixel are `v=(r-H//2)/H` and `u=(c-W//2)/W`. The real array
`basis` of shape H,W,3 holds `(1,-2πv,-2πu)`. Shot s has unknown parameters
`P[s]=(offset,dy,dx)`, an offset in radians and two apparent shifts in
pixels. Its ideal sample is K multiplied by
`exp(1j * dot(basis[r,c], P[s]))`. The same modulation applies to its
navigator. It acts on the encoded signal, with no change in sensitivities.
Shot zero defines the phase reference, with all three parameters zero.

Real and imaginary noise components are independent centered Gaussian
draws with the stated scales. A minority of peripheral main samples can
also contain unflagged additive complex spikes affecting individual coils.
The central reference and navigators have no spikes. All shots use the
same underlying X. Navigator reads are additional observations, excluded
from the main acquisition mask.

## Interfaces

The fixed entry point is `engine.reconstruct(scan)`. It returns the final
complex image and last shot parameter array. Your classes are instantiated
once per scan. State can persist within a scan.

* `sampling.Prior(scan).estimate(image, k, band, sigma, step, stage, correct)`
  returns a finite H,W image estimate in the original object coordinates.
  The current complex image is `image`, its full encoded H,W,C spectrum is
  `k`, and `band` is the current real H,W spectral weight map. A zero
  weight excludes a frequency from this prior update. The estimate enters
  the fixed operator in `sampling.pc_mean`.
* `SAKE.Receiver(scan, basis).update(gen, sigma, step, stage, correct)`
  returns `(p, gain)`. The complex H,W,C proposal `gen` uses the reference
  phase convention. The real S,3 matrix `p` estimates P. The real H,W,C
  array `gain` specifies the fraction of the phase-corrected main measurement
  in the data-consistent spectrum, with the remaining fraction from
  `gen`. Gain at missing bins has no effect. The scanner decodes this
  result using the supplied maps.

Return ordinary NumPy arrays. Every entry must be finite on every call.
Gains must lie in [0,1] even at missing bins. Row zero of p must be exactly
zero, absolute offsets at most 1.5 and each absolute shift at most 2.
The same bounds apply to the true parameters. The fixed schedule has 25
levels indexed by `step` from 0 through 24. Each has stages 0, 1 and 2
with `correct` false then true in each stage. The positive scalar `sigma`
is the current model noise level, distinct from receiver noise. The fixed
code defines all state transitions. The provisional images are internal
estimates and have no separate quality target.

## Binary evaluation

There are 18 equally weighted hidden scans. The verifier reads the final
image Z as complex64 and p as float64. It evaluates in double precision
against the noise-free X, K and P. Define L as the full spectrum encoded
from Z using the provided sensitivities. Norms are Euclidean over all
selected entries including coils. RMS is the square root of mean squared
absolute value. All ratios have nonzero denominators.

* **Magnitude** measures `norm(abs(Z)-abs(X))/norm(X)`.
* **Detail** measures `norm(D(Z)-D(X))/norm(D(X))`. D applies
  `scipy.ndimage.gaussian_laplace` to the magnitude with sigma 0.85 pixels,
  reflect boundaries and truncation 4.0.
* **Unseen** measures `norm((L-K)[U])/norm(K[U])` where U selects
  all bins with shot -1.
* **Calibration** measures `sqrt((norm(Z-X)/norm(X))**2 + R**2)`.
  R is the RMS in radians of `dot(basis[r,c], p[s]-P[s])` over
  every nonreference shot and the entire grid, without wrapping.
* **Air** is RMS of `abs(Z)-abs(X)` outside the support of X expanded
  by two pixels. The support is `abs(X)>0`. Expansion uses two iterations
  of SciPy binary dilation with default connectivity and zero border.
* **Inlier** measures `norm((Yhat-y)[I])/norm(K[I])` where Yhat is L
  modulated using p at each acquired bin. I selects all main acquired
  coil samples without injected spikes, including the central reference.
  The injection labels and the exact object support are private.

| Error | Maximum arithmetic mean | Maximum on any scan |
|---|---:|---:|
| Magnitude | 0.00385 | 0.00531 |
| Detail | 0.0164 | 0.0237 |
| Unseen | 0.0156 | 0.0214 |
| Calibration | 0.0048 | 0.00672 |
| Air | 0.000435 | 0.000755 |
| Inlier | 0.0122 | 0.0221 |

Compare unrounded values. All limits are inclusive. Each scan must also have peak magnitude at most
1.12 and finite output. One scan is repeated in a fresh interpreter.
Both arrays must match byte for byte in row-major order at the stated
precisions. The full verification budget is 600 seconds on two CPU cores.
Keep total memory below 3 GiB. Every check must pass for reward 1.
Otherwise the reward is 0. These limits are synthetic reconstruction
criteria and carry no clinical safety claim.
