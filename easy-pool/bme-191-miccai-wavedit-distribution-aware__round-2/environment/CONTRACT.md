# Progressive volumetric synthesis contract

One study consists of three irreversible previews of the same synthetic registered T1 brain. A new set of Cartesian phase encodes arrives before each preview. Receive sensitivity changes between shots. The supplied velocity service completes the unmeasured degrees of freedom. Its local uncertainty affects the trajectory, the next conditioning volume and the next preview's initial confidence state. The dimensionless phantoms have no diagnostic use.

## Execution and submission

Edit both `sampling.py` and `objective.py`. Each must differ from its starter. Keep `flow.py` and `haar.py` byte-for-byte unchanged and all four paths regular files. Local Python helpers are allowed. The evaluator runs the supplied `VolumeFlow.sample` once per preview, including its Haar transforms, one call to the integrator and one driver invocation of the objective per query. These calls are mandatory.

Use deterministic offline CPU computation with at most two compute threads. PyTorch runs with gradients off and default dtype float64. Combined peak RSS, the sum of service and candidate worker maxima, must be at most 1350 MiB. There is a 600 second verifier timeout including a 540 second Python watchdog covering imports, references and candidate computations. Do not write to stdout during evaluation, including imports. No training, network, accelerator or additional random draws.

Use only the arguments and the documented interface for data. Do not inspect the evaluator, service internals, processes, communication channels or files for information, alter the runtime or supplied operators, identify cases or use stored answers. Calls share a process. Retain no subject information or probes across previews. An interleaved repeat with the same inputs, possibly with different strides, must reproduce all three driver outputs within maximum absolute difference 1e-14. Only the current acquisition and state are available. The evaluator commits the outputs before revealing the next shot. There are no revisions, future measurements or reference feedback.

## Fields and coordinates

Unless specified otherwise all tensor inputs and outputs are finite, dense strided CPU `torch.float64`, possibly noncontiguous. Treat supplied data as read-only. Image shape is (1,1,D,H,W) in slice, row, column order with zero-based indexing and unit spacing. Spatial lengths are multiples of four in [8,48]. Write d = D/2, h = H/2 and w = W/2. Native Haar fields have shape C = (1,8,d,h,w).

The supplied one-level orthonormal transform T pairs adjacent even and odd samples along each axis. L is their sum divided by √2 and H their even-minus-odd difference divided by √2. Channel order is LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH in slice, row, column order. All channels remain signed.

For any field of shape C, a **block** at channel c and indices i < d/2, j < h/2, k < w is the four-vector with entries

```text
x[0,c,i + u*d/2,j + v*h/2,k]       at index 2u + v,   u,v in {0,1}.
```

This groups cells separated by half the field of view. Matrix expressions below act on these four-vectors independently. Scalar operations on native fields apply at each entry.

## Interface for one preview

`sampling.integrate_ode(probe, z0, mu, sigma, budget)` receives native fields of shape C. The unit Gaussian noise draw z0 and prior standard deviations sigma in [0.002,0.20] are fixed throughout a study. mu is T of the current conditioning image. All entries of sigma matter. The callable has these read-only attributes.

* `probe.acquired` is a CPU Boolean tensor of shape C. Each block is a mask of acquired row indices, identical across blocks. Shot 1 acquires row 0. Shots 2 and 3 each add a distinct row from {1,2,3}. Earlier rows and observations remain fixed.
* `probe.encoding` has shape (1,1,d/2,h/2,w,4,4). At each i,j,k the last two axes give a matrix shared by all eight channels. Row q = 2a+b corresponds to slice and row Fourier parities a,b. Column 2u+v has weight `0.5 (−1)^(a*u+b*v) g_q(u,v)`, where g is the real phase-corrected receive sensitivity on that cell, constant over its eight voxels and in [0.4,1.6]. Unacquired rows are entirely zero. The supplied entries already include the sensitivity and parity weights.
* `probe.observed` has shape C. Its block entries are measured row values in row order, zero for unacquired rows. For a true image Y they equal the encoding matrix times the block of T(Y). In formulas A is the matrix of acquired rows only, B is the corresponding vector of observations. A has full row rank.
* `probe.carry` is the previous preview's returned memory in native coordinates, shape C in [0,1], zero on the first preview.

`probe(t, x, history)` returns `(v, logs, density)`. Time is a finite real scalar convertible to float in [0,1], excluding booleans. Both x and history are native fields of shape C with maximum absolute values at most 32 and 4 respectively. Omitting history supplies zeros. At least one query in each preview must have max abs(history) > 1e-12. The service is deterministic and stateless within a preview. Queries may occur in any time order. The field is defined even away from the measured path. No batching or gradients. Use 1 through `budget = 32` calls total, counting repeats, shared across all outputs of that preview. No borrowing between previews.

Velocity v has shape C. The natural log velocity variances logs have shape (1,8) and range [−10,10]. The driver supplies v, mu and logs reshaped to (1,8,1,1,1) to `objective.weighted_velocity_loss(v_pred, v_target, log_vars_map)`. Leave the invocation to the driver. Return the full signed score field density of shape C. With broadcast log variance s the formula is

```text
density = 0.5 (exp(−s) (v_pred − v_target)² + s).
```

Absolute error must be ≤ 1e-10 (1 + |expected|) at every entry, including separate unit checks on strided inputs, equal velocities, s = ±10 and full-shape log variance maps.

The integrator returns a Python tuple `(middle, final, memory)` of three native fields of shape C. The driver returns middle, image J = T⁻¹(final), and memory. The target is signed with no clipping, magnitude conversion or quantization.

## Conditional flow and spatial risk

For each block let z be z0 and let D₀ = diag(sigma²). The Gaussian endpoint conditioned on the acquired rows has center m and covariance S. Define the orthogonal projector P onto the null space of A, and the matrix R on that space, by

```text
K = D₀ Aᵀ (A D₀ Aᵀ)⁻¹
m = mu + K (B − A mu)
S = D₀ − K A D₀
P = I − Aᵀ (A Aᵀ)⁻¹ A
R(t) = [(1−t)² P + t² S]^(1/2).
```

Square roots of positive semidefinite matrices are the symmetric positive semidefinite roots. A superscript + means Moore–Penrose inverse, zero on the kernel. These conventions also apply to repeated eigenvalues. The service velocity for block x at time t is

```text
v = m − (I−P) z
    + (R(t)⁺)² [ (t S − (1−t) P) (x − t m) + (1−t) S^(1/2) Δ ].
```

Δ is a native four-vector of conditional partial-volume offsets with each absolute entry ≤ 1.27. It and logs are private smooth model responses available only through the probe. The service uses two local tissue modes with state-dependent odds, free-mode evidence, spatial neighbors, detail energy, band moments through fourth order, depth, time features and supplied history. The time features include Fourier components in log time ln(1.004/(1.004−t)) with angular frequencies up to 5.2. Tissue priors and calibration vary. Changing history can change velocity at fixed time and x. The probe response is authoritative.

Let E average native coefficients down the slice axis with weights (1/4,1/2,1/4) at offsets (−1,0,1), replicating the edge at either boundary. H is a fast local risk and L is a slow through-plane response. On the target path, v and s are evaluated at (t, X, Cₜ) with logs broadcast as above. All three states evolve together.

```text
X(0) = z0                     H(0) = 0             L(0) = probe.carry
Cₜ = 0.6 H(t) + 0.4 L(t)
e = exp(−s) (v − mu)²         F = e / (1 + e)
dX/dt = v
dH/dt = 10 (F − H) / (1.006 − t)
dL/dt = 1.75 (E(H) − L) / (1.006 − t)
middle = X(0.9)               final = X(1)         memory = C₁
```

## Irreversible commits

At t = 0.9 use each block x of middle. At t = 1 use each block x of T(J). Both must satisfy

```text
max abs(A x − (1−t) A z − t B) ≤ 1e-9
‖R(t)⁺ (x − t m) − P z‖₂ ≤ 2.7.
```

All memory entries must be in [0,1]. These checks include background and all channels, also on unscored interface and replay previews. An invalid scored commit aborts that study.

The initial atlas V is in [0,1]. Write p = T(V). The first conditioning image is V. Each subsequent conditioning image is

```text
T⁻¹(p + 0.8 (1 − memory_previous) (T(J_previous) − p)).
```

This image may leave [0,1]. Candidate and dense reference advance independently, each using its own image and memory for both conditioning and carry. Measurements, initial atlas, noise draw, scales and underlying model parameters are shared.

## Accuracy and reward

Two independent studies in each of six regimes yield 36 scored previews. The regimes cover standard anatomy, fine cortical detail, focal contrast, thick slices, elevated noise and multiscale anatomy. The evaluator computes dense float64 solutions of the stated system with 312 service evaluations per preview. Denote reference middle, image and memory by M, Iᵣ and Cᵣ. Let D = J − Iᵣ. All means are arithmetic means in float64. Block norms are Euclidean, with one value per block and channel.

| Axis | Error for one preview |
|---|---|
| Intensity | Sum of w abs(D) divided by sum of w over the image, with w = 2 where V > 0.12 and 1 elsewhere. |
| Detail | Mean of ‖R(1)⁺ T(D)‖₂ over blocks of channels 1 through 7. |
| Monitor | Mean of ‖R(0.9)⁺ (middle − M)‖₂ over blocks of all channels. |
| Memory | Mean of abs(memory − Cᵣ) over all native entries. |
| Axial | Mean of abs(D at slice i+1 minus D at slice i) over all adjacent slice pairs and all rows and columns, without wrapping. |

Each axis must meet **both** its pooled mean ceiling over all 36 previews and its worst-preview ceiling in every regime. Each regime maximum is taken separately per axis over all six previews. All ceilings are inclusive.

| Lock | Intensity | Detail | Monitor | Memory | Axial |
|---|---:|---:|---:|---:|---:|
| Pooled mean | 1.65e-06 | 9.34e-05 | 2.05e-05 | 2.34e-06 | 2.01e-06 |
| Standard | 1.51e-06 | 0.00012 | 1.7e-05 | 2.38e-06 | 1.87e-06 |
| Cortical | 7e-07 | 0.000139 | 8.1e-06 | 6.51e-06 | 7.74e-07 |
| Focal | 2.01e-06 | 0.000133 | 2.11e-05 | 2.57e-06 | 2.48e-06 |
| Thick | 1.28e-06 | 8.61e-05 | 1.72e-05 | 1.92e-06 | 1.77e-06 |
| Noisy | 3.76e-06 | 7.36e-05 | 6.61e-05 | 1.72e-06 | 4.9e-06 |
| Multiscale | 2.57e-06 | 0.000121 | 3.77e-05 | 2.62e-06 | 2.55e-06 |

Reward is 1.0 if every requirement is met and 0.0 otherwise. Invalid calls, missing outputs, nonfinite values and budget violations fail. The sole `python3 smoke.py` fixture checks the interface using a dummy field.
