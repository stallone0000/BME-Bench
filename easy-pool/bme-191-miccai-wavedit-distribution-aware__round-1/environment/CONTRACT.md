# Progressive T1 synthesis contract

Generate three previews of the same synthetic, registered brain as successive Cartesian phase encodes arrive. Each preview completes missing data from the supplied noise draw. Its image and local risk change the conditioning of the next preview. These dimensionless phantoms have no diagnostic use.

## Submission and execution

Edit both `sampling.py` and `objective.py` in place. Each must differ from its starter. Leave `flow.py` and `haar.py` byte-for-byte unchanged. Keep these four files regular files. Local Python helpers are allowed. The evaluator calls the supplied `VolumeFlow.sample` for each preview. A standalone reconstruction cannot substitute for these calls.

Use deterministic offline CPU computation with at most two compute threads and 3072 MiB combined peak RSS (sum of service and worker maxima). Verification has 600 seconds overall with a 540 second watchdog for the Python suite including imports, service and targets. Python runs with PyTorch gradients off and default dtype float64. Use only the arguments and documented service interface as data. Do not inspect service internals, the evaluator, processes, files or communication channels for information, modify the runtime or supplied operators, use cached case answers or identify test cases. Do not write to stdout. No network, accelerator, training or additional draws.

Calls share a process. Each preview must be a function of its supplied inputs alone. Do not retain or reuse a previous probe or information about subjects across calls. An interleaved repeat of a preview must reproduce all three driver outputs within maximum absolute difference 1e-14. The evaluator commits each returned triple before revealing another acquisition. There is no access to future measurements, past revisions or reference feedback.

## Coordinates and acquisition

All numeric tensor arguments and results are dense strided real CPU `torch.float64`, possibly noncontiguous, and must be finite. Treat supplied inputs as read-only. Image shape is (1,1,D,H,W), in slice, row, column order, with zero-based voxel centers, unit grid spacing and no resampling. Spatial sizes are multiples of four in [8,48]. Coefficient shape C is (1,8,D/2,H/2,W/2).

Write W for the supplied one-level orthonormal Haar transform. It takes adjacent even/odd pairs on each axis. L is the sum divided by √2 and H the even-minus-odd difference divided by √2. The signed channels are LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH, letters in slice, row, column order. There is no implicit band scaling.

Q is a second orthonormal map on C. On the slice axis split the field into contiguous first and second halves a,b. Replace them by (a+b)/√2 and (a−b)/√2 in that order. Apply the same rule to the row axis. Q is its own inverse. There is no change of the column or channel index. The four quadrants of QW correspond to even/odd Fourier line parities along slice and row, respectively, in a real representation. Number them 0,1,2,3 by twice the slice half index plus the row half index. Each acquisition adds one whole quadrant. Previously acquired quadrants remain fixed.

## Required interfaces

`sampling.integrate_ode(probe, z0, mu, sigma, budget)` receives the following data for **one** preview.

* z0 is the unit Gaussian draw in native Haar coordinates. The same draw and sigma apply to all three previews of one study. mu is W of the current conditioning image.
* sigma is the within-component endpoint standard deviation in **Q coordinates**, shape C, in [0.002,0.20]. Values on acquired entries are placeholders. `probe.acquired` is the only Boolean tensor, a CPU mask of shape C in Q coordinates. `probe.observed` is B of shape C, the QW coefficients of the acquired image on this mask and zero elsewhere.
* `probe(t, x, history)` returns `(v, logs, density)`. Time is a finite real scalar convertible to float in [0,1], excluding booleans. Both x and history are native Haar fields of shape C with maximum absolute values at most 32 and 4 respectively. Omitting history supplies the zero field. Each call is deterministic and has no internal memory. Time order within this preview is unrestricted. No batching or gradients are available. Use 1 through `budget = 32` calls in total, including repeats, for all outputs together. No borrowing between previews.
* v is the native Haar velocity, shape C. logs is (1,8), with natural log velocity variances in [−10,10]. The driver calls `objective.weighted_velocity_loss(v_pred, v_target, log_vars_map)` exactly once per query with v, mu and logs reshaped to (1,8,1,1,1). Leave this invocation to the driver. Return the full field of signed Gaussian scores, shape C. For each coefficient with broadcast log variance s the required score is `density = 0.5 * (exp(−s) * (v_pred − v_target)² + s)`. Absolute error must be ≤ 1e-10 × (1 + |expected|) at every entry. This also applies to separate strided unit checks including s = ±10 and equal velocities.

Return a Python tuple `(middle, final, memory)` of three fields of shape C in native Haar coordinates. The driver reconstructs J = W⁻¹(final). No intensity clipping, quantization or magnitude conversion is part of the target.

## Coupled trajectory

Let X(t) be the coefficient state and H(t) the local risk memory. The probe at (t,X,H) defines the right-hand side. In native coordinates the joint initial value problem is

```text
X(0) = z0                     H(0) = 0
dX/dt = v
e = exp(−s) (v − mu)²         F = e / (1 + e)
dH/dt = 8 (F − H) / (1.006 − t)
```

All field operations are pointwise unless a transform or reduction is specified. Memory is dimensionless. Its relaxation rate increases as synthesis approaches the measured image. The required outputs are X(0.9), X(1) and H(1) on this same path.

The service describes a linear noise-to-data interpolation with two local partial-volume modes and state-dependent mixture odds. Write Z = Q(z0), b = Q(mu), a = Q(x), r² = (1−t)² + (t sigma)², with positive r. In Q coordinates its velocity is

```text
acquired     Q(v) = B − Z
free         Q(v) = b + ((t sigma² − (1−t)) (a − t b) + (1−t) sigma Δ) / r²
```

Δ is the conditional mean endpoint offset in local standard deviations, bounded by 2.15 in magnitude. Δ and s are outputs of the underlying state-dependent model, accessible only through the probe. They are smooth within a preview. The model uses current free-mode evidence, neighboring rows, columns and slices, high-frequency energy, band statistics through fourth order, time and the supplied risk memory. In particular, changing history can change the velocity at fixed t and x. Private tissue priors, subband scales, confidence calibration and depth coupling vary among acquisitions. The service response is authoritative.

## Commit and physical checks

At both t = 0.9 and t = 1, write A = Q(middle) or A = QW(J) respectively. Each acquired entry must satisfy |A − ((1−t) Z + t B)| ≤ 1e-9. Each free entry must satisfy |(A − t b) / r − Z| ≤ 2.15. Every reported memory entry must lie in [0,1]. These checks include background and all channels. An invalid preview fails the study immediately.

Let P be the initial atlas, in [0,1], and p = W(P). At the first preview mu = p. For each subsequent preview the evaluator supplies the conditioning image

```text
W⁻¹(p + 0.8 (1 − memory_previous) (W(J_previous) − p)).
```

The conditioning image can leave [0,1]. Each preview restarts X and H at the specified initial conditions. The submitted trajectory and the dense reference each advance using **their own** previous outputs. Errors in one commit therefore affect later comparisons. The same measured data, P, z0 and sigma underlie both streams.

## Accuracy and reward

There are two independent studies in each of six regimes. The 36 scored previews cover standard anatomy, fine cortical detail, focal contrast changes, thick slices, elevated noise and multiscale anatomy. The first quadrant is 0. The two subsequent quadrants are distinct members of {1,2,3}. Only the current mask and observations are supplied. The evaluator computes dense float64 numerical solutions of the joint system with 384 field evaluations per preview. Reference values M, I and R denote its intermediate native coefficients, reconstructed image and terminal memory. Use float64 reductions. MAE is the arithmetic mean of absolute entries in the indicated set.

| Axis | Error for one preview |
|---|---|
| Intensity | Sum of w × abs(J − I) divided by sum of w over the entire image. w = 2 where P > 0.12 and 1 elsewhere. |
| Detail | MAE of QW(J − I) / sigma on free entries of channels 1 through 7. |
| Monitor | MAE of Q(middle − M) / √(0.01 + 0.81 sigma²) on free entries of all channels. |
| Memory | MAE of memory − R over all native entries, including background. |

Every axis must meet **both** the pooled unweighted arithmetic mean ceiling over all 36 previews and the corresponding regime ceiling for the **maximum** over all six previews in that regime. The maximum is taken separately per axis. All inequalities are inclusive.

| Lock | Intensity | Detail | Monitor | Memory |
|---|---:|---:|---:|---:|
| Pooled mean | 3.28e-6 | 4.90e-5 | 2.05e-5 | 1.31e-6 |
| Standard | 2.30e-6 | 5.91e-5 | 1.79e-5 | 1.51e-6 |
| Cortical | 1.86e-6 | 9.64e-5 | 1.41e-5 | 5.59e-6 |
| Focal | 2.99e-6 | 4.50e-5 | 1.97e-5 | 1.57e-6 |
| Thick | 2.65e-6 | 4.05e-5 | 2.19e-5 | 9.04e-7 |
| Noisy | 8.27e-6 | 3.63e-5 | 4.51e-5 | 1.21e-6 |
| Multiscale | 4.59e-6 | 5.18e-5 | 2.75e-5 | 1.78e-6 |

Reward is 1.0 for meeting every requirement and 0.0 otherwise. Invalid calls, missing results, nonfinite values and budget violations fail. The sole `python3 smoke.py` fixture uses a dummy field to check the interface only.
