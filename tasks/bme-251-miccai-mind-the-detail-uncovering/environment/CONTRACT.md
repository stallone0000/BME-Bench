# Follow-up knee MRI

## Submission

Edit only `method.py`. The evaluator copies that file and the byte-checked original `engine.py` and `physics.py` into a clean directory and calls `engine.reconstruct` once per slice. Use installed Python 3 libraries on CPU. All work for a slice must use only that slice's inputs and the prescribed callbacks. No external files, network, cross-case inference, process inspection, engine modification, monkey-patching or interaction with grading code. No files are required as outputs. Use deterministic operations and local fixed seeds if needed. The entire verification has 600 seconds on two CPUs. Stay within 3 GiB total memory, including the verifier. The worker starts with one Torch intra-op thread.

### Interface

Implement `Search(prior, kspace, maps, mask, boxes, original)`. These arguments are CPU Torch tensors. Treat each as read-only.

| Tensor | dtype and shape | Meaning |
|---|---|---|
| prior | complex64 H×W | aligned, earlier scan P |
| kspace | complex64 C×H×W | acquired follow-up y, zero on missing lines |
| maps | complex64 C×H×W | known receive sensitivities S, sum of squared magnitudes over coils equals 1 up to roundoff |
| mask | float32 W | 1 for acquired columns, 0 for missing columns |
| boxes | int64 6×4 | six nonoverlapping 15×15 reader regions in arbitrary order |
| original | complex64 H×W | engine's fixed initial reconstruction from P and y |

Images and maps share the same grid. Index [row, column] starts at [0,0] in the upper left. Rows increase down, columns right. Each box [left, top, right, bottom] includes the left and top pixels and excludes right and bottom. All boxes lie inside the image. No display flip, padding, resampling or cropping. Lengths are pixels, phase is in radians, and image and coil signals are in common relative units with bright tissue near unity. Each pair of scans is already registered. There is no acquisition clock, temporal context or ordering information across cases.

The forward operator A multiplies by each sensitivity, takes a centered orthonormal 2D FFT over the last two dimensions and masks columns. Centering means ifftshift before the transform and fftshift after. DC is at [H//2,W//2]. The transform uses the finite periodic grid. Measured samples include complex noise. The returned images are single complex object estimates. Replacement of acquired coefficients in coil space followed by combination can leave a nonzero measurement residual.

### Search hooks

* `start()` returns two **absolute** proposal images stacked as [2,H,W].
* `update(step, proposal, image, grad)` returns one absolute replacement proposal [H,W]. It runs four times for steps 0,1,2,3 with variant index step modulo 2. Updates take effect immediately. The three image arguments have shape [H,W]. They give the current radius-bounded proposal, its data-corrected image and the complex Torch gradient with respect to that proposal of the engine's region distance. The distance sums Euclidean distances between flattened magnitude patches in matching boxes, against both the fixed original and the current other alternative. A zero feature difference contributes zero derivative.
* Return ordinary finite CPU torch.Tensor values of dtype complex64. The engine detaches returned tensors. After each hook it bounds each proposal's distance from P by 3 in complex Euclidean norm. It applies the same fixed acquisition correction for feature evaluation and final images. See the supplied code for exact floating-point behavior. The final pair after correction is scored, in either order. The fixed original is excluded.

Run `python3 smoke.py` to exercise the interface on a small input. Passing it does not test accuracy.

## Evaluation population

The hidden suite contains 12 acquisition regimes of 12 follow-ups each, grouped by acquisition and tissue parameters. Anatomy can recur within a regime. H=96, W=128, C is 3 or 4. Scans cover roughly 5–8 fold acceleration, including uneven, asymmetric and nearly periodic sampling with central lines. Coil magnitudes and phases vary. The noiseless complex follow-up T comprises the aligned prior with a smoothly varying multiplicative complex field plus an unknown localized change D. Background drift is low spatial frequency on the scale of the field of view, with total change norm at most 1.65. Noise is independent circular complex Gaussian in acquired k-space with complex RMS in the range 0.001–0.004.

Four boxes contain changes and two are unchanged apart from background drift. Each active box contains one signed brightening or darkening in phase with P. It is confined to that box. Expect soft, roughly elliptical or curved profiles with Gaussian-like tails, arbitrary orientation, possible asymmetric shoulders, peak scale around 0.1–0.3 and widths of order 0.5–2.5 pixels (standard deviations). Centers may be displaced by up to 3 pixels on each axis from the middle pixel. Neither the active subset, exact profiles, field, noise realization nor true image is provided. These are simulated focal changes and the contrast range below is a design target for sensitivity analysis, not a statistical confidence interval.

## Acceptance

Use complex Euclidean norms over all indicated elements and real inner products Re(sum(conj(a) * b)). Let U and V be the final alternatives, R the union of the four active boxes, E=(U+V)/2−T, and s=‖D‖. For a grid Z, G(Z) concatenates forward differences to the right and down only where both pixels belong to R. Each edge occurs once. No wrap or padding in G. All denominators below are positive.

| Loss | Per-slice definition |
|---|---|
| Detail | ‖E on R‖ / s |
| Edge | ‖G(E)‖ / ‖G(D)‖ |
| Spill | sqrt((‖U−T outside R‖² + ‖V−T outside R‖²)/2) / s |
| Bracket | Mean of the four box errors below plus 0.10 × Detail |
| Residual | max over Z in {U,V} of ‖AZ−y‖ / s |

For each active box B compute q(Z)=Re(sum over B of conj(D) * (Z−T)) / sum over B of abs(D)². Sort q(U), q(V) to obtain low and high independently per box. Ties give identical endpoints. The box error is max(abs(low+0.20), abs(high−0.20)). Thus the alternatives should show less and more contrast along the unknown true change, while agreeing elsewhere.

Bracket includes a robustness allowance for regional readout error. Allow either endpoint to shift by an unknown linear reading of E restricted to R, divided by s, with reading vector of Euclidean norm at most 0.10. The largest additional absolute endpoint error is 0.10 × Detail. Add this once per slice. This penalizes a correct contrast reading obtained despite distorted anatomy.

Compute every loss in double precision from the complex64 images and acquisition arrays, using the hidden double-precision T and D. Average first over slices within each regime, then equally over regimes. Both the pooled row and every individual regime row must pass all five inclusive upper bounds. Regime numbers refer only to evaluation strata. They are not inputs.

| Scope | Detail | Edge | Spill | Bracket | Residual |
|---|---:|---:|---:|---:|---:|
| Pooled | .0975 | .1925 | .326 | .022 | .178 |
| Each of 2, 4, 6, 12 | .086 | .172 | .264 | .022 | .138 |
| Each of 1, 3, 7, 8, 9, 10, 11 | .116 | .264 | .409 | .026 | .214 |
| 5 | .136 | .305 | .495 | .0315 | .295 |

Every individual final image Z must also satisfy ‖Z−P‖ ≤ 2.55 and ‖AZ−y‖ ≤ 0.24 in unnormalized units. These are checked after coil combination. No extra tolerance or rounding applies. The reward is 1 only for a valid submission satisfying every bound and 0 otherwise.
