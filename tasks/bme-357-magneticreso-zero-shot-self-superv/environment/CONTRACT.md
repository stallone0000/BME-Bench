# Segmented 3D duct imaging

This is a research simulation. The reference is a complex phantom, with bright fluid, curved narrow branches, partial volume effects, weak textured tissue and spatially smooth phase. The scanner supplies sensitivity maps, a shot map and the noise scale. No reference image is available to the reconstruction.

## Editable interface

Use only the two indicated Python files. The grader imports the package afresh and checks the other Python sources under `recon/` byte for byte. Helpers belong in the two editable files. Only those files are submitted to the numerical pipeline.

* `recon/data/transforms.py` exports `align(y, sens, shot, sigma)`. Return a real NumPy array of shape (S,3) in shot ID order. The columns are displacement along the first and second encoding axes in pixels and a phase in radians. The values are converted to float64. The first row must be exactly zero. Each displacement must lie in [-3,3], and phase in [-1.5,1.5], endpoints included.
* `recon/models/resnet.py` exports `regularize(y, sens, shot, sigma)`. Here **y has already been corrected** by multiplying the original input by the conjugate of your estimated shot modulation. All other inputs are unchanged. Return a complex NumPy array of shape (3,D,H,W), converted to complex64. These are three image-domain feature volumes in the reference frame, in the same amplitude and phase units as the desired object. The fixed stage uses their learned convex combination as the image prior. Feature order is yours to choose and must have consistent meaning across masks.
* Both outputs must be finite after conversion. Inputs are read-only by convention. Both functions are pure, deterministic, independent across calls. Use only these inputs and in-module constants. No state carried between calls, file or network I/O, subprocesses, grader inspection, monkey-patching or side effects. No external data, checkpoints or GPU. Use the installed stack. The grading worker runs unprivileged with one numerical thread. The worker sets the standard Python, NumPy legacy and torch random seeds to zero before the pair. Explicitly seed any additional generators. Do not write to binary streams.
* Allow 600 s for the entire verifier including startup and fixed stages on two CPUs. Keep total memory under 3 GiB. A failed import or call, invalid array, alteration of fixed code, timeout, invalid reconstruction or failed quantitative limit yields zero. The one interface smoke uses arbitrary arrays and has no accuracy assertions.

## Data coordinates and signal

All indices are zero-based. Graded arrays have (D,C,H,W) = (8,5,36,36) and S = 4. The smoke has (3,4,16,16) and S = 4. Coordinates are in voxels. The first axis j is spatial readout after inverse transformation, sampled at unit intervals in increasing order. It has no remaining Fourier encoding. It is neither a time series nor a batch of independent subjects. The entire stack is available simultaneously. No temporal causality or padding is implied.

* `y` is complex64 (D,C,H,W) with phase then partition frequencies on its last axes. `shot` is int32 (H,W), shared by every coil and readout. Values 0 through S−1 denote the segment at each retained position, with each ID represented. A −1 denotes an unavailable position and all corresponding entries of y are exactly zero. No missing position contributes to a measured-data residual. The masks combine a central reference region with asymmetric and nonuniform coverage. Do not infer availability from complex values.
* `sens` is complex64 (D,C,H,W) in **image** coordinates, exact, repeated across j, with pointwise sum of squared magnitudes over coils equal to one to float precision. The object X has shape (D,H,W). Signal units are dimensionless, with peak fluid signal around one. No scan-dependent rescaling, phase alignment or cropping is applied at scoring.
* `sigma` is a positive Python float, the RMS modulus of the complex measurement noise in these units. Noise is independent circular complex Gaussian on acquired entries, with variance sigma²/2 per real component.
* Let (k,l)=(row−H/2,column−W/2) be signed frequency bins. F is the orthonormal centered 2D discrete Fourier transform over H,W, negative exponent, with spatial origin at (H/2,W/2). Equivalently apply ifftshift, orthonormal fft2 and fftshift on those axes. The grid is periodic for F, with no padding or interpolation. Define A(X) as F applied to the pointwise product of X with each coil sensitivity.
* For shot s with parameters (u,v,p), define R at an acquired position by exp(i[p−2π(ku/H+lv/W)]). The original measurement is R A(X) plus noise. The phase ramp acts on the coil-weighted object. No separate coil motion or unknown coil gain is present. The common shot offsets are constant across j and coils and may differ between shots. Shot 0 defines the frame. The true offsets lie within the output bounds. The image phase and shot parameters are unknown. Shot numbers encode membership only.

## Fixed stage and evaluation

`recon.pipeline.reconstruct` is the authoritative caller. Each scan gives four masked calls to the pair of functions, two for fitting, one for validation and one with all measured positions for final reconstruction. Withheld coordinates are indistinguishable from other missing positions. The fixed stage uses the training features and withheld complex samples to fit scan-specific weights and a positive consistency penalty. It retains the earliest checkpoint with minimum validation loss, including the initial state. Features stay fixed during fitting. The final call uses the same fitted stage. Only its image and the final call's shot estimate are scored. You need not export images, weights, masks or losses.

The following errors are computed separately per acquisition. Write Z for the final complex image, a = |Z|, b = |X|, and N for the Euclidean norm flattening all entries, using complex moduli where applicable. No region weighting is implicit. D₁ takes successive differences along j, next minus current, without wrapping or padding. M takes the maximum over the last spatial axis (partition), independently at each (j,row). Only the value matters for ties. Positive part is elementwise max with zero.

1. **Complex error** is N(Z−X)/N(X).
2. **Readout error** is N(D₁a−D₁b)/N(D₁b).
3. **Projection excess** is N(positive part of M(a)−M(b))/N(M(b)), with subtraction before taking the positive part.
4. **Fluid deficit** is N(positive part of b−a)/N(b), with both norms restricted to b ≥ 0.32.
5. **Acquired residual** is N(R_est A(Z)−y_original)/(sigma sqrt(D C L)), over acquired entries only. L is the number of retained encoding positions in the full scan. R_est comes from the final alignment.

All denominators are positive. For every acquisition Z must be finite with max |Z| ≤ 1.6. For each metric take the arithmetic mean of the two acquisitions in each of 12 regimes. The pooled statistic is the unweighted mean of those 12 means. The worst statistic is their maximum. Acceptance requires **all** pooled and worst statistics at or below the respective limits, without rounding or extra tolerance. The reward is 1.0 on acceptance and 0.0 otherwise.

| Limit | Complex error | Readout error | Projection excess | Fluid deficit | Acquired residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 0.111 | 0.390 | 0.036 | 0.059 | 1.040 |
| Worst | 0.132 | 0.449 | 0.041 | 0.074 | 1.100 |
