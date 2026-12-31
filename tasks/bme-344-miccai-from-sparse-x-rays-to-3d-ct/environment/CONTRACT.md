# Bench scanner contract

## Deliverable

Complete Detector in ct2xrays.py (retain get_residual as estimate minus reference) and Guidance below the edit marker in image_noise_diffusion.py. Preserve the marker and every byte above it. Put any helpers in those two files. All other runtime Python files (excluding smoke.py) and both weight files are integrity checked. Leave the worker, model, RNG state, import system and sampling path intact. Work through the given detector and conditioning interfaces on each case. No direct submission files are read.

This is offline CPU inference. The driver uses a single persistent Python process with single-thread numerical libraries. No network, external data, retraining, access to the grader, subprocesses, cross-case learning or reading other cases. Use only the current input, fixed model, supplied statistics and deterministic computations. Treat all arguments as read-only and do not write to stdout (binary worker channel). Use stderr sparingly for diagnostics. Stay under 3 GiB total memory. The verification budget is 600 s including startup, with a 575 s numerical process limit. There is no speed score.

## Coordinates and signal

All arrays at the Python interface are CPU torch.float32 tensors unless noted. The volume has shape (24,24,24) indexed [z,y,x], with increasing indices inferior, posterior and patient left. Voxel centres in mm are 10 times (index minus 11.5) on each axis. Each voxel holds a dimensionless relative water attenuation u, with HU = 1000(u−1). The volume is zero outside its grid. The target is the voxel array including partial volumes, without any extra rendering filter. Simulated anatomy varies in position, shape, density, bone patterns, branching structures and focal pulmonary opacities. No patient data are used.

Inputs to diffusion.reconstruct after the frozen net are

* angles (V,) in radians, V from 4 to 8 inclusive. The first two views are 0 and π/2 to float precision. Other angles are in [0,π) and can have irregular spacing or limited coverage. Use the supplied order and values.
* blank (V,24,1) incident counts per pixel, broadcast along columns. Positive and between 3000 and 130000.
* counts (V,24,40) observed counts, nonnegative except −1 for missing samples (isolated or whole columns).
* scatter, a scalar tensor in [0,0.1], giving additive background as a fraction of blank.

Rows correspond exactly to increasing z without tilt, resampling or reversal. Columns increase along (cos θ, sin θ, 0) in (x,y,z) coordinates. Detector pitch is 10 mm. Let c be an integer column 0 through 39 and p = 19.5 + (x−11.5) cos θ + (y−11.5) sin θ for voxel indices x,y. The ideal water path P at a view, row and column is the sum over x,y of u[z,y,x] times max(0,1−|p−c|). Units are 10 mm water equivalents. No other normalization, pixel spread, path extension or angular weighting applies.

The measured water path S is P sampled at column c−d[view,z] by linear interpolation between integer centres, with zero-valued samples beyond the detector. At integers use the sample itself. Positive d moves the image right. The shift is applied to the completed ideal image. It lies in [−2,2] pixels and is exactly zero for the two reference views. A view can have a different drift trace from every other view. Besides slow changes there can be oscillations and abrupt slips. There is no temporal ordering, causal restriction or padding across cases. The entire acquisition is available at once.

Before faults, counts are independent Poisson draws conditional on mean blank times (exp(−0.183 S) + scatter). Unmarked outliers can multiply counts by factors in [0.1,4] on a sparse subset (nominal rate below 4%). Masked samples carry no measurement. No additional scan of this subject is available.

## Service API

* Detector(angles).get_xrays_from_ct(volume, offsets) returns S of shape (V,24,40) for the given volume and (V,24) offsets. Must support differentiation with respect to every voxel using PyTorch autograd. It is linear in volume even for negative or above-range denoiser predictions. No derivative with respect to geometry is required. For every case an independent detector instance is checked on a random bounded volume and legal shifts including integer values. Maximum absolute forward error must be ≤0.00015. For each of two unit-variance Gaussian volume probes h, the absolute difference between ⟨h, grad_u ⟨S(u),w⟩⟩ and ⟨S(h),w⟩ must be ≤0.005 for a detector array w with entries uniform on [−1,1]. Products are sums over all elements. Reference path sums and check inner products use double precision with sine and cosine evaluated at input precision.
* Guidance(detector, angles, blank, counts, scatter) is constructed once per case. Maintain valid = counts >= 0 and paths = −log(max(counts/blank−scatter,0.0001))/0.183, both full detector shape, valid boolean. The installed driver supplies these path residuals even when individual observations are corrupted.
* At each integer i from 900 to 0 descending by 100, offsets(i, clean) returns d. Then correct(i, clean, offsets, residual, gradient) returns a conditioned volume. clean is a detached, unclipped prediction in relative water units with volume shape. residual is S(clean) minus paths on valid pixels and zero elsewhere, shape (V,24,40). gradient is the volume gradient of the unsquared Euclidean norm of residual at fixed shifts (zero at zero norm). Use the frozen predictions and measurement information in your conditioning. State may persist within this case.
* Every returned shift field and conditioned volume must be a finite detached CPU float32 tensor of the specified shape. Every volume entry must be in [0,2], every offset in [−2,2], reference offsets exactly zero, at every step. These are hard physical limits. The fixed sampler consumes the corrections and runs both outputs of the frozen network. The final i=0 pair alone supplies the estimated volume and drift for scoring. No post-alignment, clipping or search over sign conventions occurs.

prior.f32 holds the fixed dual-output model loaded by prior.frozen(). It was trained once on separate simulated anatomy. stats.f32 contains population statistics from that same training set, in little-endian float32 C order (98,24,24,24). Channel 0 is the mean, 1 the voxel standard deviation remaining after removing 96 leading covariance components, and 2 through 97 the corresponding orthogonal spatial vectors scaled by square roots of their variances, smallest retained first. All are in relative water units. These are descriptive statistics, with no requirement that a test volume lie in their span.

## Acceptance

There are 12 hidden acquisition regimes with six independent cases each. Compute the following errors separately per case. A mean includes every element of the stated support with equal weight. The reference masks are established during anatomical construction before partial-volume blur.

| Error | Definition | Pooled cap | Any regime cap |
| --- | --- | ---: | ---: |
| Volume | RMS HU error over all voxels | 70 | 76 |
| Lung | Mean absolute HU error inside the union of reference lung envelopes (including embedded structures and opacities) | 80 | 90.5 |
| Bone | Mean absolute HU error inside reference rib and vertebral material | 133 | 149 |
| Projection | RMS of ideal path differences over all pixels and angles at 13, 52, 77, 103, 127 and 161 degrees, without shifts, scatter or noise | 0.241 | 0.280 |
| Drift | RMS offset error in pixels over all rows of views with zero-based index ≥2, including missing-data rows | 0.104 | 0.160 |

RMS means square root of mean square. Pool by arithmetic mean of case scores, per regime and across all cases separately. All five pooled means and all 60 regime means must be at or below their caps in unrounded double precision. Ties pass. Any failed interface check, exception, timeout, integrity failure, hard limit violation or missed cap gives zero. Otherwise reward is one. The smoke command checks only the service interface.
