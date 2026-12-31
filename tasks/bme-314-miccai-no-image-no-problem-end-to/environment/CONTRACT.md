# Joint short-axis cine analysis

## Execution

The grader uses one Python 3 process for inference. For each of 24 independent batches it passes the result of the supplied `encoder.tokenize` to `encoder.encode(tokens, ids, shape)` and passes the single return value unchanged to `heads.decode(latent)`. The intermediate representation is yours to define. Implement both functions in their files. Keep `operators.py` and the entire prefix of `encoder.py` before the original `def encode(` byte-for-byte intact, including blank lines. Put any additional imports below that prefix. Additional local modules under `/workspace` are allowed. A standalone script or saved predictions are not entry points.

Only the current batch is available for estimation. Use CUDA and deterministic computation with at most two CPU threads. Do not change the runner, read test files, use the network, inspect other processes, modify the supplied operators at runtime or rely on order across calls. The worker enables deterministic PyTorch algorithms and disables cuDNN TF32. The full check has a 550 s execution cutoff within a 600 s verifier budget. Stay within 3 GiB total including the grader and GPU, with at most 2 GiB GPU memory. The worker checks peak PyTorch CUDA reservation. The public smoke uses a single artificial batch item and checks interface only.

## Acquired signal

* `shape` is the Python tuple `(B,S,T,H,W) = (40,2,8,32,32)` during evaluation. Subjects are independent. Slice 0 is more basal than slice 1. Each slice is 10 mm thick with no gap. The in-plane spacing is 3 mm in both directions. Indices start at zero. Rows increase down and columns right. The origin is the center of pixel (16,16). No swapping, reflection, cropping or padding occurs.
* The eight gated samples are equally spaced over one cycle with a subject-specific time origin. Both slices use the same clock. No endpoint is duplicated. Frame 7 precedes frame 0. This is retrospective inference with access to the whole cycle. Time is measured in frames. There is no periodic continuation between slices or subjects.
* The clean signal K is the centered orthonormal 2D forward DFT of each complex plane. Use negative exponential sign, centered integer coordinates on both axes, normalization 1/32 and DC at (16,16), exactly as in `operators.fft2c_mri`. There is no transform over time or slices. Sampling selects complete readouts along H at a varying subset of W. The middle three columns (15 through 17 inclusive) are always acquired. Outer columns are selected without replacement, favoring the center. Each plane retains 4 to 8 lines, constant count within a batch. Missing means unobserved, regardless of the numerical values of acquired samples.
* `tokens` is CUDA float32 of shape (B,L,64). Each vector contains the 32 real readout samples in increasing row order followed by their 32 imaginary parts. There is no further scaling. `ids` is CUDA int64 of shape (B,L). Its entries in each row are strictly increasing and identify the acquired lines by `(s*T + t)*W + w`. There are no class, missing or padding tokens. L counts all acquired lines of one subject.
* These are simulated isolated ventricular slabs in a suppressed background. In the fully sampled magnitude the bright cavity has nominal intensity 1 and its darker muscle shell about 0.43, before receive bias. Tissue interfaces have partial volume over roughly one pixel. Hard references use pixel centers, with ties assigned to the interior of each contour. The outer region includes the blood pool. There is no right ventricle in the field. Expect smooth but noncircular contours, local wall thickening, twist, contraction, slice taper and in-plane displacement. Typical cavity radii span roughly 3–8 pixels and wall thickness is several pixels. The ventricle stays near the center with subject-specific offsets and cyclic motion.
* Relative tissue contrast, gain, spatial bias and smooth background phase are unknown. Phase can have an arbitrary offset, spatial gradients, curvature and temporal drift. Acquired samples contain additive complex Gaussian noise. Some peripheral lines have additional coherent phase errors. The clean target includes receive bias and the underlying smooth phase, excluding measurement noise and line faults. The twelve regimes vary morphology, physiology and acquisition jointly. No batch labels or paired full images are supplied.

## Outputs and hard constraints

Return exactly a Python tuple `(p, q, k)` of three finite, dense CUDA PyTorch tensors, each with the original five dimensions in the original order. The first two are float32 soft occupancies of the cavity and the region inside the epicardium. Require 0 ≤ p ≤ q ≤ 1 everywhere. The last is complex64 in the same units and coordinates as K. Only its missing lines enter the accuracy test. Values on acquired lines must also be finite.

Define C by p ≥ 0.5 and E by q ≥ 0.5. Myocardium is E minus C. On every individual 2D plane, both C and E must be nonempty and each must have exactly one four-connected component. Neither may touch the outermost rows or columns. Every axial neighbor (up, down, left, right) of each C pixel must be in E. No wraparound or diagonal connectivity is used. These are phantom consistency checks only.

## Scoring

All six errors are minimized. The table gives inclusive upper limits. Each of twelve regimes has two consecutive independent batches. The regime score on each axis is the arithmetic mean of those two batch scores. The pooled value is the unweighted arithmetic mean of the twelve regime scores. Every pooled limit and every individual regime limit must hold, together with all interface and anatomical constraints. No rounding before comparison. A valid passing submission receives 1.0, all others receive 0.0.

| Error | Pooled | Each regime |
|---|---:|---:|
| Cavity Dice error | 0.0262 | 0.0335 |
| Myocardium Dice error | 0.0430 | 0.0528 |
| Slab volume MAE (mL) | 0.387 | 0.505 |
| Slab volume change MAE (mL per frame) | 0.350 | 0.446 |
| Missing signal relative error | 0.196 | 0.232 |
| Paired motion loss (nats) | 0.0500 | 0.0610 |

1. For each tissue separately, compare its predicted and reference hard pixel sets A and R. Average `1 − 2|A ∩ R|/(|A| + |R|)` over all B·S·T planes. Both reference tissues are present.
2. For each subject and frame, let d be 0.09 mL times the difference between predicted and reference hard cavity pixel counts summed over both slices. The volume error is mean |d| over B·T. The change error is mean |d(t) − d((t−1) mod T)| over the same entries. No phase realignment, interpolation or fitting of a time lag is performed.
3. Over all missing complex coefficients of the batch together, the relative error is `sqrt(sum |k−K|² / sum |K|²)`. There is no per-subject normalization or global phase correction.
4. Motion alignment uses the hidden clean magnitude image M and the output tissue representation P = 0.57 p + 0.43 q. For each frame independently, take the current minus the cyclic previous frame of each representation, flatten both slices in (s,h,w) order into one vector per subject, and divide each vector by max(its Euclidean norm, 1e−12). Let D[i,j] be the dot product of normalized M difference i and normalized P difference j divided by 0.10. For each subject i the loss is
   `0.5 (log sum_j exp D[i,j] + log sum_j exp D[j,i]) − D[i,i]`.
   Both sums include i. Use natural logs and take the mean over B·T. Comparisons are confined to the current batch and the same time index. No matching permutation is inferred.

The verifier evaluates tensor metrics on CPU in PyTorch float32 and averages batch and regime scalars in float64. Shape, finiteness and topology checks are exact.
