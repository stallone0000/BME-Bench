# Bidirectional registration of cropped volumes

## Deployment

Implement `ProjectionLayer` in `projection.py` and `RegHead` in `fusion.py`. These two files are the submission. You may replace their internals and add helpers within them. Keep their class names, constructor call conventions and forward signatures. Both must be PyTorch modules. Python 3, PyTorch CUDA and the prebuilt native extension are available. The command `python3 smoke.py` exercises the normal call path on one small translated block. An unfinished starter raises an exception.

The verifier imports `pyramid.register` from the workspace using isolated Python. No CLI predictions, alternate registration functions, external weights or installation steps are consumed. `operators.py`, `local.cu` and `pyramid.py` are hash-checked. Keep the runtime, compiled operator and all other infrastructure intact. Use only supplied inputs for inference. Do not inspect caller state or test files, modify other modules, cache across cases, access the network or special-case fixtures. No access to the reference fields or tissue labels is available through the interface.

## Inputs and coordinates

A pair consists of two scalar volumes A and B on a common, axis-aligned voxel lattice. They depict the same anatomy in two states. Each pair is from one modality. The suite covers brain MR-like and abdominal CT-like phantoms with heterogeneous tissue, changes in scanner black level, gain and nonlinear response, acquisition artefacts and spatially varying motion. Grayscale values are normalized to [0,1]. Foreground need not have a fixed intensity range. Input dimensions D,H,W are multiples of four in [16,56]. Spacings are in [0.8,2.2] mm and may differ by axis. No orientation or scanner metadata beyond spacing is assumed.

All tensor values crossing a module boundary must be finite, dense strided CUDA device 0 float32. Spatial order is depth, height, width throughout. Index zero is the first voxel center. Flow components in channel order are displacements along increasing D,H,W in **current lattice voxels**. Output is a pull map. For direction 0 a point p of A corresponds to p + u₀(p) in B. Direction 1 goes from B to A. The two directions form a single batch in this order. Changing sign alone need not invert a spatially varying displacement.

## Module interfaces

The installed decoder supplies a fixed schedule at factors 4, 2, 1 with 4, 4, 5 calls respectively. Each level starts fresh modules in eval mode. Step numbers start at zero. Calls run under `torch.no_grad()`. The verifier resets the PyTorch seed to zero before each pair. No stochastic training is expected. Level inputs are block averages of the original volumes with equal stride and block size given by the factor. The immutable engine handles resizing, integration and composition. See `pyramid.py` for the exact interface implementation.

Let d,h,w denote the current dimensions. The common positional arguments are `fixed, warped, flow, spacing, factor, step`.

* `fixed` has shape [2,1,d,h,w] containing the fixed volumes in direction order.
* `warped` has the same shape and contains the opposite volumes pulled to the fixed lattice by the current displacement.
* `flow` has shape [2,3,d,h,w]. At the first call of the coarsest level it is zero.
* `spacing` is a Python tuple of three current voxel pitches in mm, already multiplied by the factor. `factor` and `step` are Python integers.

`ProjectionLayer(1, 32)` receives the common arguments. Return three tensors `q, k, bias`. Both feature tensors have shape [2,d,h,w,32]. The first 16 and last 16 channels belong to separate heads. The relative bias is [2,3,3,3] indexed by head and then D,H,W offsets shifted by one. It is shared by both directions. The installed matcher consumes fixed-side queries and warped-side keys. Off-lattice keys are zero. Its two local displacement estimates are in current voxels and ordered by head, then component. The native forward operation offers no backward pass.

`RegHead(6, 12)` receives `modes` of shape [2,6,d,h,w] followed by the common arguments. Return a single velocity tensor of shape [2,3,d,h,w], in current voxel units over a unit time interval. The decoder applies it as a residual in the fixed lattice. The decoder's trilinear samplers extend by the closest border value. The final tensors graded are the decoder's two full-resolution displacements.

Treat all arguments as read-only. Ordinary in-place writes are checked via tensor version counters. Make substantive use of the GPU estimates. For each level on each pair, the first velocity must differ from its counterpart under zeroed `modes` by an RMS strictly above 0.00001 voxel over all elements. For this check the engine restores the initial CPU and GPU PyTorch RNG states of that level, reconstructs both modules, repeats the projection and supplies zero estimates to the fresh head with the same common arguments. The smoke run skips this audit.

## Measurement

Sixteen hidden pairs across ten acquisition and motion regimes are scored separately. Each has known dense target displacements t in both directions generated by smooth material motion through a common anatomical frame. The grader has tissue compartments in that frame. For each direction the fixed tissue label at a voxel is the nearest label at its material coordinate. Zero denotes exterior. The tissue mask M includes all nonzero fixed labels whose target location p + t(p) lies in [1, n−2] on each axis of length n. The interface mask S is the subset of M with at least one of six axial neighbors carrying a different nonzero label. Only in-bounds neighbors count. The grading masks and targets are independent of the predictions.

For each pair pool voxels from both directions before reducing. Let s denote full-resolution spacing, ⊙ componentwise multiplication, and |·| the Euclidean norm. Scoring uses float64 arithmetic on submitted float32 fields. Let J(v) be the determinant of I plus the spatial derivative of v in voxel coordinates. Each derivative uses centered differences at unit index distance internally and a one-step one-sided difference at each outer face. Physical coordinate conversion leaves this determinant unchanged.

| Error (lower is better) | Pair definition | Mean limit | Any pair limit |
|---|---|---:|---:|
| Tissue RMS (mm) | Square root of the mean over M of the squared norm of s ⊙ (u − t) | 0.108 | 0.167 |
| Internal interface tail (mm) | 95th percentile over S of the norm of s ⊙ (u − t), linear interpolation at rank 0.95(N−1) with zero-based sorted ranks | 0.158 | 0.251 |
| Volume change | Mean over M of the absolute difference between ln J(u) and ln J(t), determinants floored at 10⁻¹² for the log | 0.0083 | 0.0154 |
| Round trip (mm) | Square root of the mean over M of the squared norm of s ⊙ (u(p) + u_opposite(p + u(p))). Opposite displacement is sampled trilinearly with border replication | 0.000405 | 0.00048 |
| Bending (mm⁻¹) | RMS of axial second differences as defined below | 0.00224 | 0.00470 |

For bending, for each direction and each axis j, take the vector s ⊙ (u(p + eⱼ) − 2u(p) + u(p − eⱼ)) / sⱼ². Use all centers in the full grid with both neighbors in bounds, including exterior tissue. Average the squared scalar entries over all three components and all such centers. Give the six direction/axis means equal weight, then take the square root.

## Acceptance

Reward is binary. All ten upper limits are inclusive. The mean column uses the unweighted arithmetic mean of the sixteen pair scores. Every pair must meet its own limits and have J(u) strictly positive at **every** voxel of both directions, including the exterior and boundary. A nonfinite tensor, failed interface or dependency check, execution error or missing CUDA result fails verification.

Run offline within 600 seconds total verification time (575 seconds for grading including at most 510 seconds for the inference subprocess), two CPUs and a 3 GiB combined working budget. Keep GPU use within 2 GiB. The verifier checks PyTorch peak CUDA memory reserved over the entire run against 2 × 1024³ bytes. The combined estimate adds the inference process peak resident bytes to its peak CUDA reservation and must be at most 3 × 1024³ bytes. Work on the provided GPU. Runtime is not a ranking metric. This is a synthetic engineering evaluation with discrete topology checks, with no clinical validation.
