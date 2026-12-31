# Dynamic arterial reconstruction contract

## Scope and acquisition

This is a synthetic imaging benchmark. Each scan concerns one slab and four frames of arterial spin labeling. Recover the clean **complex control-minus-label image** on the dynamic grid, including its phase in the supplied coil convention. The target excludes background tissue, electronic noise and transient interference. Intensities are in scanner units with typical bright-vessel signal of order one. Do not apply a final display normalization. No clinical decision or scanner control is involved.

Each case is independent. Two paired examples come from different anatomies under the same protocol as the case. Each example contains a background-suppressed static time-of-flight survey and its aligned, fully sampled dynamic magnitude reference. A third survey belongs to the case being reconstructed. It has unknown translation relative to the dynamic grid, including fractional voxel shifts. No rotation or scale change occurs. A positive displacement along an axis moves signal toward larger indices. Survey resampling uses cubic spline interpolation with zero exterior and nonnegative clipping. Survey and dynamic signals differ in spatial resolution, vessel intensity, noise and visibility. A vessel can be present in either one alone. Protocol-specific spatial blur, timing, receiver configuration and acquisition quality vary across cases. Timing patterns may also be presented in reverse. The examples follow the same temporal convention as the case.

Use zero-based indexing. Spatial axes in order are readout X, phase Y and partition Z. Voxel (0,0,0) has its center at local position (0,0,0) mm. Spacing is 0.8 mm along each increasing axis, with no flips. Graded dimensions are X=24, Y=32, Z=12. The interface smoke uses a smaller grid and arbitrary numbers. The four nominal delays are 121, 362, 603 and 844 ms. Return frames in supplied order even for reversed dynamics. The reconstruction is offline, so all frames are available. There is no temporal wrap, padding, resampling or alignment in evaluation.

## Data interface

`physics.reconstruct(scan)` receives a dictionary of CPU torch tensors. Let D stand for (X,Y,Z), T=4 frames, C=4 virtual coils, N=2 example subjects. A shape ending with D expands those three axes in place.

| Key | Shape | Type | Meaning |
|---|---|---|---|
| control, label | (T,C,D) each | complex64 | Cartesian coil data with zero outside acquired lines |
| mask | (T,Y,Z) | bool | True for every acquired line, even if corrupted or numerically zero |
| maps | (C,D) | complex64 | Exact spatial receive sensitivities, unit sum of squared moduli over coils up to roundoff |
| sigma | scalar | float32 | RMS modulus of complex thermal noise after subtraction, per sampled coefficient |
| survey | D | float32 | Static magnitude for this case |
| examples | (N,D) | float32 | Calibration surveys |
| targets | (N,T,D) | float32 | Dynamic magnitudes paired by example index |

For a complex image u, define A(u) as coil multiplication by maps, followed by a centered unitary spatial Fourier transform and the supplied mask broadcast across coils and readouts. The Fourier transform is ifftshift, negative-sign orthonormal DFT, fftshift, all on the last three axes. DC is at floor(size/2) on each. The DFT has periodic boundaries and uses no padding or cropping. No FFT is taken along time or coils.

Control measures tissue plus arterial signal and label measures the same tissue. Both are encoded by A. Each acquisition has independent circular Gaussian thermal noise with standard deviation sigma/2 per real component. Some control readouts may also have additive transient interference correlated across coils. Unacquired entries stay zero. The line pattern varies by frame and includes central calibration. Tissue and arterial signal share a spatially varying phase with an additional frame-dependent offset. True arterial signal vanishes on the first and last X planes. No other spatial plane is guaranteed empty. Metrics use the native field of view without any registration, window taper, phase adjustment or scale fitting.

## Modules to implement

Keep the supplied `physics.py` byte-for-byte unchanged. The driver calls both hooks below once per case or stage as indicated. Implement them in the supplied modules. You may add local Python helpers. No alternate executable or saved reconstruction is consumed.

* `data.prepare(scan, measured)` runs once. Measured is masked control minus label, shape (T,C,D), complex64. Return (weights, state). Weights must be finite float32 of shape (T,1,1,Y,Z) in [0,1]. They control confidence on acquired lines. Values outside the mask have no effect. State is your own in-memory object.
* `model.VarNet(scan, state)` constructs a fresh callable with a Python int attribute `steps` from 2 through 128 inclusive. It receives four-frame data. The starter's three-frame component is replaceable. The driver calls the model as `model(image, gradient, residual, step)` for each zero-based step. Image starts at complex zero. Residual is the masked predicted coil data minus measured. Gradient is its weighted coil adjoint, i.e. inverse spatial transform of weights times residual followed by sum over coils with conjugated maps. Image and gradient have shape (T,D), residual has shape (T,C,D), all complex64.
* Return a finite Python float or int scalar and a complex64 correction of shape (T,D). The next image is the current image minus the scalar times gradient minus correction. Every iterate must be finite complex64 of shape (T,D). The final iterate is the submitted image. Its maximum modulus must be at most 2, and at X indices 0 and X−1 its modulus must be at most 0.000001 everywhere.

Inputs are read-only. No gradients are tracked by default. Modules must be deterministic, silent on stdout and independent of case order. Only the current scan and installed software may supply data. Do not access evaluator files, process state of other programs, external resources, seeds of hidden cases or other cases. Do not modify the driver or runtime, substitute imports for its operations, or interact with the scoring process. Stay within 2 CPU cores, 3 GiB total working memory and the 600 second verifier timeout including generation and scoring. Use no GPU. A single Python worker handles all scans. The checker uses Python 3, NumPy, SciPy and PyTorch.

## Binary evaluation

There are 12 hidden protocols of eight cases each. All six metrics are errors. For each protocol take the arithmetic mean of its eight case errors separately by metric. The pooled row is the unweighted arithmetic mean of the 12 rows. Every pooled entry and every individual protocol entry must be at or below its respective ceiling. An invalid case or failure of any check gives zero for the task. Otherwise the reward is one.

Let g be the complex reference, u the submitted image, a=abs(g), b=abs(u), and p the voxelwise maximum of a over time. Define V by p ≥ 0.12, W by 0.045 ≤ p < 0.12 and B by p < 0.045. These sets are common to all frames. P denotes maximum over Z, separately at each frame and XY pixel. Q consists of XY pixels where any Z belongs to V. Maxima use values only, so ties have no index convention. Define E(r,s) = sqrt(sum(abs(r−s)²) / sum(abs(r)²)) over every indicated sample including all frames or frame differences. All scored regions are nonempty with positive reference denominators.

| Error | Per-case definition | Pooled | Each protocol |
|---|---|---:|---:|
| Vessel projection | E(Pa, Pb) restricted to Q | 0.098 | 0.119 |
| Weak signal | E(a,b) restricted to W | 0.305 | 0.370 |
| Background | sqrt(mean((a−b)²)) on B | 0.00412 | 0.00500 |
| Temporal change | E(Δa,Δb) on V, Δr[t]=r[t+1]−r[t] for t=0,1,2 | 0.169 | 0.220 |
| Acquired signal | E(A(g),A(u)), including every acquired line with clean reference and no confidence weighting | 0.071 | 0.089 |
| Projection structure | sqrt(max(0, 1−mean(S))) as defined below | 0.206 | 0.291 |

For S use every fully contained 7 by 7 XY window at unit stride on Pa and Pb in each frame, including background. No padding. Let m,n be window means, v,w sample variances and c sample covariance with divisor 48. Equivalently compute each second moment minus the product of means, times 49/48. Clamp each variance to at least zero. With L=max(a) across the entire case, C1=(0.01 L)² and C2=(0.03 L)²,

    S = ((2mn+C1)/(m²+n²+C1)) ((2c+C2)/(v+w+C2)).

Average S equally across windows and frames before taking the square root. Metrics use double precision from the complex64 images and maps, without rounding before threshold comparisons.
