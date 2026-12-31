# Follow-up knee MRI

## Submission

Edit only `method.py`. The evaluator copies that file and the byte-checked original `engine.py` and `physics.py` into a clean directory and calls `engine.reconstruct` once per slice. Use installed Python 3 libraries on CPU. All work for a slice must use only that slice's inputs and the prescribed callbacks. No external files, network, cross-case inference, process inspection, engine modification, monkey-patching or interaction with grading code. No files are required as outputs. Use deterministic operations and local fixed seeds if needed. The entire verification has 600 seconds on two CPUs. Stay within 3 GiB total memory, including the verifier. Workers start with one Torch intra-op thread and single-thread BLAS.

### Interface

Implement `Search(prior, kspace, maps, mask, boxes, original)`. These arguments are CPU Torch tensors. Treat each as read-only.

| Tensor | dtype and shape | Meaning |
|---|---|---|
| prior | complex64 H×W | nominally aligned earlier scan P |
| kspace | complex64 C×H×W | acquired follow-up y, zero on missing lines |
| maps | complex64 C×H×W | known receive sensitivities S, sum of squared magnitudes over coils equals 1 up to roundoff |
| mask | float32 W | 1 for acquired columns, 0 for missing columns |
| boxes | int64 6×4 | six nonoverlapping 15×15 reader regions in arbitrary order |
| original | complex64 H×W | engine's fixed initial reconstruction from P and y |

Images and maps share the same grid. Index [row, column] starts at [0,0] in the upper left. Rows increase down, columns right. Each box [left, top, right, bottom] includes the left and top pixels and excludes right and bottom. All boxes lie inside the image. No display flip, padding, resampling or cropping. Lengths are pixels, phase is in radians, and image and coil signals are in common relative units with bright tissue near unity. Registration is approximate. There is no acquisition clock, temporal context or ordering information across cases.

The forward operator A multiplies by each sensitivity, takes a centered orthonormal 2D FFT over the last two dimensions and masks columns. Centering means ifftshift before the transform and fftshift after. DC is at [H//2,W//2]. The transform uses the finite periodic grid. Measured samples include complex noise. The returned images are single complex object estimates. Replacement of acquired coefficients in coil space followed by combination can leave a nonzero measurement residual.

### Search hooks

* `start()` returns two **absolute** proposal images stacked as [2,H,W].
* `update(step, proposal, image, grad)` returns one absolute replacement proposal [H,W]. It runs four times for steps 0,1,2,3 with variant index step modulo 2. Updates take effect immediately. The three image arguments have shape [H,W]. They give the current radius-bounded proposal, its data-corrected image and the complex Torch gradient with respect to that proposal of the engine's region distance. The distance sums Euclidean distances between flattened magnitude patches in matching boxes, against both the fixed original and the current other alternative. A zero feature difference contributes zero derivative.
* Return ordinary finite CPU torch.Tensor values of dtype complex64. The engine detaches returned tensors. After each hook it bounds each proposal's distance from P by 3 in complex Euclidean norm. It applies the same fixed acquisition correction for feature evaluation and final images. The engine projects each difference radially onto the closed ball using Torch renorm. The correction for proposal X starts CG at X with operator I+12 A* A and right hand side X+12 A* y. Here A* is the adjoint. The fixed implementation uses at most five iterations and stops for residual norm below 1e−5. It then replaces measured Fourier coefficients of the coil images by y and sums the inverse transforms weighted by conjugate sensitivities. The original uses X=P. The supplied engine and physics define the exact floating-point operations. The final pair after correction is scored, in either order. The fixed original is excluded.

Run `python3 smoke.py` to exercise the interface on a small input. Passing it does not test accuracy.

## Evaluation population

Four hidden strata each contain 48 simulated follow-ups, H=96, W=128. Acquisition settings span 3–4 coils and 17–25 sampled columns including central lines, with uneven, asymmetric and nearly periodic spacing. Multiple reader regions can overlap in row extent. Acquired samples are A(T) plus independent circular complex Gaussian noise conditional on the line scales. Typical complex RMS is 0.0013–0.0027. A few lines may have up to triple the typical RMS. The line scales, tissue parameters and stratum labels are unavailable.

T is the complex follow-up before receiver noise. It is the sum of P and the following contributions, with ‖T−P‖ ≤ 1.831.

* Smooth complex multiplicative drift on P and a first-order residual registration term. The latter is a real displacement field dotted with the complex image gradient of P (unit-pixel centered differences, one-sided at boundaries). These fields vary slowly on the scale of the field of view.
* A local phase contribution Q in every box. In the reference frame of P it is purely imaginary. This models first-order off-resonance. Its position, sign, amplitude and shape may differ from the contrast change.
* The signed contrast change D in three, four or five boxes. In the reference frame of P this is purely real. A box is active exactly when D is nonzero there. Q is part of the anatomy to preserve even when D is absent.

The reference phasor is exp(i arg P), taken as 1 at zero. Each local contribution is confined to its box. Each has one soft Gaussian-like focus, possibly curved or asymmetric, with arbitrary orientation, center offset up to three pixels along each axis and widths of roughly 0.9–2.1 pixels (standard deviations). Typical per-box norms are 0.4–0.6 for nonzero D and 0.2–0.5 for Q. The target contrast spread is a sensitivity analysis setting, without confidence interval interpretation.

## Acceptance

Use complex Euclidean norms and the real inner product ⟨a,b⟩ = Re sum(conj(a) b). Let U and V be the final alternatives, R the union of active boxes, E=(U+V)/2−T and s=‖D‖. For a grid Z, G(Z) concatenates forward differences to the right and down only where both pixels belong to R. Each edge occurs once. No wrap or padding in G. All denominators are positive.

| Loss | Per-slice definition |
|---|---|
| Detail | ‖E on R‖ / s |
| Edge | ‖G(E)‖ / ‖G(D)‖ |
| Spill | sqrt((‖U−T outside R‖² + ‖V−T outside R‖²)/2) / s |
| Bracket | Arithmetic mean of the active box errors below plus 0.10 × Detail |
| Residual | max over Z in {U,V} of ‖AZ−y‖ / s |

Within each active box B restrict all arrays to B. Compute q(Z)=⟨D,Z−T⟩/‖D‖². Sort q(U), q(V) to obtain low and high independently per box. Ties give identical endpoints. Define W_B=(U−V)/2 on B. The box error is

    max(abs(low+0.20), abs(high−0.20))
      + 0.15 × min(‖W_B−0.20 D‖, ‖W_B+0.20 D‖) / ‖D‖.

The first term checks endpoint readings along the contrast direction. The second checks the spatial pattern and phase of the half-difference. The Detail term charges for midpoint distortion once per slice.

Compute losses in double precision from the complex64 images and acquisition arrays and the hidden double-precision T and D. Average first across slices within each stratum, then equally across strata. The pooled row and every individual row must pass all five inclusive upper bounds.

| Scope | Detail | Edge | Spill | Bracket | Residual |
|---|---:|---:|---:|---:|---:|
| 1 | 0.0516 | 0.1215 | 0.244 | 0.0405 | 0.174 |
| 2 | 0.0618 | 0.1415 | 0.236 | 0.0338 | 0.155 |
| 3 | 0.0737 | 0.164 | 0.251 | 0.0397 | 0.228 |
| 4 | 0.085 | 0.183 | 0.262 | 0.039 | 0.2 |
| pool | 0.0665 | 0.149 | 0.243 | 0.0373 | 0.185 |

Every final image Z must also satisfy ‖Z−P‖ ≤ 2.49 and ‖AZ−y‖ ≤ 0.258 in unnormalized units.

## Verification

The hard per-image limits apply to both final images, after coil combination, on all 192 main slices and four extra probes (boxes at the boundary, wrapped phase, a thin focus of width about 0.56 px, and a box reordering). These probes count only toward validity, resources and hard limits. No equality across reordered boxes is required.

The two parallel main workers each receive 96 slices with a 480 second timeout per worker. Fresh processes replay six main slices in reverse batch order (120 seconds), one in isolation (60 seconds) and the four extra probes (120 seconds). For each replay of identical inputs the maximum Euclidean difference between corresponding output images, minimized over the two pair orderings, must be ≤ 1e−4 in worker tensor precision. These timeouts are subordinate to the 600 second total limit. The memory ceiling is 3072 MiB for the entire verifier and workers combined. Container peak accounting is used, with 50 ms sampling during verification if an earlier above-budget peak masks the verification peak.

The reward is 1 only if every check passes. A missing or invalid result, integrity failure, timeout or any failed bound yields 0. No rounding or extra tolerance is applied.
