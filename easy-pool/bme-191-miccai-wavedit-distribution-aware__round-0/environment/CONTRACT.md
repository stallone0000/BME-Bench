# Conditional volume service

## Execution

Edit both `sampling.py` and `objective.py` in place. The grader requires both files to differ from the starter. Keep `flow.py` and `haar.py` byte-for-byte unchanged. The entry point is the supplied `VolumeFlow.sample`. It transforms the atlas, calls your integrator through the interface below and reconstructs the final image. Standalone programs are ignored. You may add local Python helpers. Use deterministic CPU computation, offline, with at most two threads and 3 GiB for the complete run including the service. Verification has 600 seconds for all cases. Use only the supplied function arguments as data. Do not inspect or modify the verifier, its process, files or communications, the probe implementation, or any state outside your calculation. Do not replace the driver, transform or probe. Do not use case tables or saved solutions.

Python 3 and PyTorch run with gradients off and the default floating type set to float64. Every tensor in the following interfaces is a dense real CPU torch.float64 tensor. Inputs are read-only. Strided tensors are allowed. Cases share a Python process but must be solved independently. Do not print to standard output.

## Data and coordinate system

Each case is one registered, skull-stripped, normalized T1 brain phantom. All intensities are dimensionless. The atlas has shape (1,1,D,H,W), with positive multiples of four from 8 through 48 on each spatial axis. Coordinates are voxel centers indexed from zero in increasing slice, row and column order. Spacing is one grid unit in all directions. There is no patient-space transform or time series of acquired frames. Array alignment is exact. No cropping, interpolation between slices, boundary extension, shifting or padding occurs in the transform or metrics.

Write W for the single orthonormal transform in `haar.py`. Along each axis consecutive pairs begin at even indices. L uses the sum and H the even-minus-odd difference, both divided by sqrt(2). Channel order is LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH with letters in slice, row, column order. A coefficient field has shape C = (1,8,D/2,H/2,W/2). All quantities in this basis use signed coefficients. No band normalization is implicit.

## Service and required interfaces

`sampling.integrate_ode(probe, z0, mu, sigma, budget)` receives three coefficient fields and an integer budget of 32.

* z0 is one supplied draw of unit normal noise. The synthesis must preserve this particular draw.
* mu is W(atlas). The atlas is in [0,1]. sigma is the local within-component endpoint standard deviation in the same basis, positive in [0.002,0.3]. The nominal population model interpolates linearly in dimensionless time between independent standard noise and a Gaussian with mean mu and diagonal variance sigma squared. The actual service includes additional partial-volume modes with state-dependent probabilities. Its velocity is a conditional mean of endpoint minus initial coefficients. Component centers can differ from mu by up to three local standard deviations. Spatial and inter-slice context and current band statistics influence the component probabilities. The returned velocity is authoritative.
* `probe(t, x)` takes a finite real scalar convertible to a Python float in the closed interval [0,1] and a finite coefficient field with maximum absolute entry at most 32. It returns `(v, logs, density)`. The velocity v has shape C in coefficient units per unit time. Natural log velocity variances logs have shape (1,8) and lie in [-10,10]. Both depend on time and the entire state. Density is defined below. No gradients, batched queries or other service outputs are available. The service is deterministic and memoryless. Call it at least once and at most 32 times per case. Every call counts, including repeats. Calls may be in any order. There is no causal sampling window.
* The driver invokes `objective.weighted_velocity_loss(v_pred, v_target, log_vars_map)` on each query. Here v_pred is v, v_target is mu, and log_vars_map is logs reshaped to (1,8,1,1,1). Return the full coefficient field of Gaussian negative log scores relative to the atlas velocity, omitting the constant. At each coefficient with log variance s the required density is `0.5 * (exp(-s) * (v - mu)^2 + s)`. No averaging or masking. This score can be negative. Each returned entry must agree to absolute error at most 1e-10 + 1e-10 times the absolute expected value.

Let X(t) be the solution with X(0) = z0 and derivative equal to the velocity returned at (t,X(t)). Return a tuple `(middle, final, cost)` of three finite coefficient fields of shape C. The required values are X(0.9), X(1) and the componentwise integral of density along X from 0 to 1 with respect to t. Both times refer to the same continuous trajectory. No additional draws, clipping, magnitude conversion or quantization are applied. The driver supplies the inverse transform of final to the evaluator. Generated intensities may extend outside the atlas range.

## Physical bounds

Enforce the model’s bounded component displacement on the reported states. At both t = 0.9 and t = 1 every entry of

`(X_reported(t) - t mu) / sqrt((1-t)^2 + (t sigma)^2) - z0`

must lie in [-3,3]. The endpoint check uses W of the reconstructed image. Every integrated risk entry must be at least -5, the floor implied by the variance range. All checks include background and all eight bands. These are numerical safeguards for synthetic volumes. The task has no diagnostic use.

## Evaluation

The evaluator computes independent dense numerical targets (float64, 288 velocity evaluations) for the same field, atlas and initial noise. Denote its intermediate coefficients, reconstructed image and integrated density by M, I and A. Write J for the reconstructed submission. All reductions use float64. RMS means square root of the arithmetic mean of squared entries over the indicated array. Products, division, powers and absolute value inside RMS are pointwise. Only the first metric uses a foreground mask. All other reductions include the full spatial grid.

| Axis | Error for one volume | Mean ceiling | Individual ceiling |
|---|---|---:|---:|
| Tissue intensity | RMS of J − I where atlas > 0.12 | 2.39e-6 | 6.78e-6 |
| Directional detail | RMS of W(J − I) / sigma over channels 1 through 7 | 6.04e-5 | 1.31e-4 |
| Intermediate state | RMS of (middle − M) / sqrt(0.01 + (0.9 sigma)²) | 9.10e-6 | 2.18e-5 |
| Integrated risk | RMS of (cost − A) / (1 + abs(A)) | 1.67e-3 | 1.94e-3 |

There are 12 independent test volumes. Each axis uses the unweighted arithmetic mean of its 12 errors. Every mean and every individual error must be at or below its ceiling. Ties pass. The mask excludes entries exactly equal to 0.12. The reward is one for meeting all requirements and zero otherwise. Invalid calls, nonfinite values, budget violations and missing results fail the run.

The single `python3 smoke.py` fixture checks the software interface using a dummy field. It is independent of the evaluation population and does not approximate the score.
