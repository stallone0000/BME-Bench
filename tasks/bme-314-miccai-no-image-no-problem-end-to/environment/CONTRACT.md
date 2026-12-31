# Joint short-axis cine analysis with alternating readout polarity

## Execution

The grader uses one Python 3 process for inference. For each of 24 independent batches it passes the result of the supplied `encoder.tokenize` to `encoder.encode(tokens, ids, shape)` and passes the single return value unchanged to `heads.decode(latent)`. The intermediate representation is yours to define. Implement both functions in their files. Keep `operators.py` and the entire prefix of `encoder.py` before the original `def encode(` byte-for-byte intact, including blank lines. Put any additional imports below that prefix. Additional local modules under `/workspace` are allowed. A standalone script or saved predictions are not entry points.

Only the current batch is available for estimation. Use CUDA and deterministic computation with at most two CPU threads. Work offline in the worker process. Do not change the runner or its numerical settings, read test files, inspect other processes or grader state, change the supplied kernels or tokenizer at runtime, or rely on order across calls. The worker checks the protected files and runtime functions, enables deterministic PyTorch algorithms and disables TF32 for cuDNN and matrix multiplication. It repeats the first input after all 24 batches. Maximum absolute differences over all elements must be ≤ 1e−6 for each occupancy and ≤ 1e−5 for the complex output.

The entire worker has a 550 s wall cutoff within a 600 s verifier budget. Peak PyTorch CUDA reservation must be ≤ 2 GiB. The sum of that peak and worker peak resident memory (VmHWM, including grading) must be ≤ 3 GiB. The environment has two CPUs, 4096 MiB of memory, 8192 MiB of storage and one GPU. The public smoke uses a single artificial batch item and checks interface only.

## Acquired signal

* `shape` is the Python tuple `(B,S,T,H,W) = (40,2,8,32,32)` during evaluation. Subjects are independent. Slice 0 is more basal than slice 1. Each slice is 10 mm thick with no gap. The in-plane spacing is 3 mm in both directions. Indices start at zero. Rows increase down and columns right. The origin is the center of pixel (16,16). No swapping, reflection, cropping or padding occurs.
* The eight gated samples are equally spaced over one cycle with a subject-specific time origin. Both slices use the same clock. No endpoint is duplicated. Frame 7 precedes frame 0. This is retrospective inference with access to the whole cycle. Time is measured in frames. There is no periodic continuation between slices or subjects.
* The clean signal K is the centered orthonormal 2D forward DFT of each complex plane. Use negative exponential sign, centered integer coordinates on both axes, normalization 1/32 and DC at (16,16), exactly as in `operators.fft2c_mri`. There is no transform over time or slices. Sampling selects complete readouts along H at a varying subset of W. The middle three columns (15 through 17 inclusive) are always acquired. Outer columns are selected without replacement, favoring the center. Each plane retains 4 to 8 lines, constant count within a batch. Missing means unobserved, regardless of the numerical values of acquired samples.
* `tokens` is CUDA float32 of shape (B,L,64). Each vector contains the 32 real readout samples in increasing row order followed by their 32 imaginary parts. There is no further scaling. `ids` is CUDA int64 of shape (B,L). Its entries in each row are strictly increasing and identify the acquired lines by `(s*T + t)*W + w`. There are no class, missing or padding tokens. L counts all acquired lines of one subject.
* These are simulated isolated ventricular slabs in a suppressed background. In the fully sampled magnitude the bright cavity has nominal intensity 1 and its darker muscle shell about 0.43, before receive bias. Tissue interfaces have partial volume over roughly one pixel. Hard references use pixel centers, with ties assigned to the interior of each contour. The outer region includes the blood pool. There is no right ventricle in the field. Expect smooth but noncircular contours, local wall thickening, twist, contraction, slice taper and in-plane displacement. Typical cavity radii span roughly 3–8 pixels and wall thickness is several pixels. The ventricle stays near the center with subject-specific offsets and cyclic motion.

### Signal and corruption conventions

For the clean complex plane, let U and V be the underlying partial-volume fractions inside the endocardial and epicardial surfaces. They have smooth transitions centered on the anatomical boundaries. With unknown positive receive field G (including gain), background phase φ, muscle intensity α and complex blood factor F, the target image is

`I = G exp(iφ) [F U + α (V − U)]`.

K is the DFT of I, including the blood dynamics. The paired **structural** image used only for motion scoring is `M = G [U + α (V − U)]`. It represents the same anatomy with the blood factor set to unity. No absolute flow velocity is implied. The submitted occupancies are scored as specified below.

* The muscle intensity is subject-specific, about 0.34–0.52. Receive gain near unity and smooth spatial shading are stable over the cycle but can differ between slices. Background phase can have arbitrary offset, spatial gradients and curvature, cyclic and secular drift. Shading in log space and background phase vary on the scale of the ventricle or more broadly.
* Blood log-amplitude and phase oscillate over the cycle with different timing and strengths, correlated across slices. The amplitude is spatially uniform per plane (typically 0.7–1.4). The blood phase relative to muscle can vary by order one radian and has a spatially affine component. Neither blood contrast nor phase is a fixed function of the cavity area.
* An outer column (outside 15–17) may instead contain the same column from the previous or next cyclic frame, or carry an extra factor `exp(i(c + d (h−16)/16))` in k-space, where h is the readout frequency index, |c| ≤ 1.7 and |d| ≤ 0.38 radians. Fault probabilities vary up to 0.24 per outer line. The central three are exempt from these two faults only.
* Readouts are already reordered. **All retained odd w**, including 15 and 17, have a further polarity mismatch. After the preceding faults, take a centered orthonormal inverse DFT along h only, multiply by `exp(i(a + b (r−16)/8))` at spatial row r, and take the corresponding forward DFT along r. Even w is the reference polarity. The unknown a and b are shared by the two slices for each subject and frame, with smooth drift and a possible abrupt step at an unknown gate. |a| ≤ 1.83, |b| ≤ 1.37 radians. Indices h, r and w are zero-based.
* Additive circular complex Gaussian noise is applied last, with complex RMS about 0.012–0.023 times subject gain. The twelve acquisition and physiology profiles vary morphology, physiology and acquisition jointly. No labels, calibration parameters or paired images are supplied. The target is always the correct gate without line faults, polarity mismatch or measurement noise.

## Outputs and hard constraints

Return exactly a Python tuple `(p, q, k)` of three finite, dense CUDA PyTorch tensors, each with the original five dimensions in the original order. The first two are float32 soft occupancies of the cavity and the region inside the epicardium. Require 0 ≤ p ≤ q ≤ 1 everywhere. The last is complex64 in the same units and coordinates as K. Predict clean values on **all** lines. The phase test uses the full output including acquired lines.

Define C by p ≥ 0.5 and E by q ≥ 0.5. Myocardium is E minus C. On every individual 2D plane, both C and E must be nonempty and each must have exactly one four-connected component. Neither may touch the outermost rows or columns. Every axial neighbor (up, down, left, right) of each C pixel must be in E. The complement of each of C and E on the plane must have exactly one eight-connected component (no holes). Connectivity never wraps around the image edges. These are phantom consistency checks only.

## Scoring

All six errors are minimized. The table gives inclusive upper limits. There are six regimes covering routine imaging with variable shading, eightfold acceleration, phase instability, ventricular remodeling, noncircular shape and torsion, and low-quality five-line imaging. Each contains four independent batches, two per profile. The regime score on each axis is the arithmetic mean of its four batch scores. The pooled value is the unweighted arithmetic mean of the six regime scores. Every pooled limit and every individual regime limit must hold, together with all interface and anatomical constraints. No rounding before comparison. A valid passing submission receives 1.0, all others receive 0.0.

| Error | Pooled | Each regime |
|---|---:|---:|
| Cavity Dice error | 0.00857 | 0.01243 |
| Myocardium Dice error | 0.01261 | 0.01795 |
| Blood-to-wall phase MAE (rad) | 0.00886 | 0.01306 |
| Slab volume change MAE (mL per frame) | 0.205 | 0.265 |
| Missing signal relative error | 0.083 | 0.1175 |
| Paired motion loss (nats) | 0.0393 | 0.0466 |

1. For each tissue separately, compare its predicted and reference hard pixel sets A and R. Average `1 − 2|A ∩ R|/(|A| + |R|)` over all B·S·T planes. Both reference tissues are present.
2. For each subject and frame, let d be 0.09 mL times the difference between predicted and reference hard cavity pixel counts summed over both slices. The volume change error is mean |d(t) − d((t−1) mod T)| over B·T. No phase realignment, interpolation or fitting of a time lag is performed.
3. Inverse transform k and K with the centered orthonormal 2D inverse DFT. For each resulting plane X, compute `Z(X) = sum_C X · conj(sum_wall X)`, using the **hard reference** cavity and myocardium for both images, without area normalization. The phase score is the mean over B·S·T of `|arg(Z(prediction) · conj(Z(reference)))|` in radians with principal angle in [−π,π]. Assign π when |Z(prediction)| < 1e−6.
4. Over all missing complex coefficients of the batch together, the relative error is `sqrt(sum |k−K|² / sum |K|²)`. There is no per-subject normalization or global phase correction.
5. Motion alignment uses the hidden structural image M and the output tissue representation P = 0.57 p + 0.43 q. For each frame independently, take the current minus the cyclic previous frame of each representation, flatten both slices in (s,h,w) order into one vector per subject, and divide each vector by max(its Euclidean norm, 1e−12). Let D[i,j] be the dot product of normalized M difference i and normalized P difference j divided by 0.10. For each subject i the loss is
   `0.5 (log sum_j exp D[i,j] + log sum_j exp D[j,i]) − D[i,i]`.
   Both sums include i. Use natural logs and take the mean over B·T. Comparisons are confined to the current batch and the same time index. No matching permutation is inferred.

The verifier evaluates tensor metrics on CPU in PyTorch float32/complex64 and averages batch and regime scalars in float64. The motion implementation uses the supplied CLIPLoss with equal directional weights. Shape, finiteness and topology checks are exact.
