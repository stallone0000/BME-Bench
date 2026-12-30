# Two-view cranial reconstruction

This is a static phantom experiment. Each call concerns one skull and two exposures in the same coordinate system. There is no prior case history, clock, slice timing, temporal window or access to a third exposure. Infer a volume from the supplied tensors only. Do not persist state between cases, train on verifier inputs, inspect the caller or verifier, alter the scanner or scoring process, or use external files or services. Use deterministic computations. Fix any random seeds.

## Integration

Implement the existing interfaces in `back_pro.py`. Additional local Python helpers are allowed. Keep the camera and compiled scanner intact. The verifier imports your classes directly in one process on CUDA device 0. All floating tensors below are finite CUDA float32. Channels come first, with no batch dimension. Indexing starts at zero. Inputs, including camera state, are read-only. Return plain tensors on the input device.

* `DRRBackProject.apply(projection, camera)` takes [C,2,D,D] and returns [C,N,N,N]. Its output is the sum of both views' responses. Each detector element contributes its value distributed among voxels in proportion to that ray's forward weights. For each ray with total weight greater than 0.001 mm, these proportions must sum to one. At or below this cutoff the response must vanish. Channels are independent. The gradient with respect to the detector tensor must be the adjoint of this mapping. No geometry derivatives or higher derivatives are requested.
* `bp = Backprojector(camera)` followed by `bp(first, second)` takes two [C,D,D] tensors in acquisition order. It returns [C,N,N,N], the arithmetic mean of the two individual calibrated responses. Preserve differentiability with respect to both inputs. The verifier checks the summed and averaged operators and their vector-Jacobian products with signed features, including noncontiguous inputs. C is 1 to 3. Elementwise absolute error must be at most 0.000002 + 0.0002 times the absolute expected value. The scanner response to the unit volume defines each total ray weight.
* `bp.refine(prior, data, valid, atlas, modes, sigma)` is called under `torch.no_grad()`. The prior is the above two-channel average for data and the validity flags converted to float, in that order. Data [2,D,D] is in normalized bone-equivalent mm. Valid [2,D,D] is boolean. False samples are missing and filled with zero. True samples may be negative. Sigma is a Python float giving the per-pixel Gaussian noise standard deviation in the same units. Atlas [N,N,N] is a normalized attenuation map. Modes [378,N,N,N] are signed changes in these units. Return one reconstructed volume [N,N,N] with values in [0,1], **exactly zero wherever atlas is zero**. There is no rounding or clipping by the verifier.

Graded dimensions are N = 40 and D = 52. The smaller smoke case is for interface checks only. The whole run must fit the 600 second verifier window. Budget 3 GiB combined memory including up to 2 GiB on device. CUDA execution is mandatory. The verifier checks output devices and PyTorch peak reserved device memory.

## Scanner

The supplied `geometry.py` and `rays.cu` define the numerical scanner. `camera(x)` maps [C,N,N,N] to [C,2,D,D] with integrated lengths in mm. `camera.adjoint(y)` accepts [C,2,D,D] and returns the unnormalized transpose, without detector calibration. Both support multiple feature channels. Use modest magnitudes for the fixed-point transpose (signed 64-bit accumulation in units of 2^-38). The camera is already set up for the current poses.

Volume order is x,y,z, with x lateral, y anterior-posterior and z superior. The origin is the volume center. Axis index i has physical coordinate (i + 0.5 − N/2) × 3.5 mm. Each detector is indexed by row u then column v, pitch 3.7 mm in each direction, principal point (D/2,D/2) in edge coordinates. Pixel centers add 0.5 to each index. Source-to-isocenter and source-to-detector distances are 780 and 1020 mm. The first and second views are approximately frontal and lateral. Exact source positions and direction matrices supersede nominal orientation. In voxel edge coordinates the ray starts at `camera.source[view]` and points along `camera.mat[view]` times the column (u+0.5,v+0.5,1). Positive ray parameters only.

The scanner uses unit directions in voxel coordinates and midpoint samples over the ray intersection with [0,N] cubed. Step is 0.65 voxel with the last interval shortened at exit. Integrals use actual interval widths in mm. Trilinear interpolation uses floor after subtracting 0.5 from each sample coordinate. If any lower index is outside [0,N−2], that sample is zero. A miss contributes zero. The two given matrices already include all static obliquity and translation. Motion below acts on detector images only.

## Phantom family

The atlas describes partial volume in a thin asymmetric shell with a basal opening. It is supplied in the correct frame. The target is the atlas plus a linear combination of modes plus weak texture, clipped once to [0,1]. The first 18 modes describe density and the next 10 describe inner and outer wall variation. Their independent coefficients are zero-mean Gaussian with standard deviation 0.85 clipped to [−1.85,1.85].

The remaining 350 modes are local attenuation deficits. Their order after the first 28 is [5 suture regions, 5 nearby candidate tracks per region, 14 consecutive sites per track], site varying fastest. In each region either every coefficient is zero or one contiguous interval on one track is active. An active interval has 6 to 12 sites inclusive, no wrapping, with a single common coefficient uniformly drawn from [0.52,0.76]. All other coefficients are zero. Active regions are sampled without replacement. Track, integer length and then permissible start are uniform. The number of active regions varies. Texture equals the atlas times a 3×3×3 arithmetic mean of independent Gaussian samples of standard deviation 0.085 and mean zero, using zero padding and divisor 27. It is not among the supplied modes.

## Observation family

For either view, p is the clean forward projection of that same target. The pre-motion response in mm is g p / (1 + k p), pointwise, with unknown gain g in [0.9,1.1] and hardening k in [0,0.04] per mm. The observed image mixes two translated copies of this response. The main exposure has a continuous displacement in [−0.75,0.75] pixels on each axis. The secondary exposure has integer displacement with maximum absolute component from 3 through 5 pixels. Both displacements are absolute relative to the clean detector. Secondary weight is in [0.17,0.49] and main weight is its complement. A positive shift moves content toward larger indices. Sample at output index minus displacement by bilinear interpolation with zero extension of each out-of-bounds neighbor. No wrap or renormalization.

Add independent Gaussian offsets per row and per column, independent Gaussian pixel noise of known sigma, and occasional unflagged impulses of either sign, before masking. The offsets have zero mean and unknown common standard deviation up to 0.6 mm. Sigma lies in [0.25,0.5] mm. Impulses add 2 to 6 mm in magnitude, with probability at most 0.15 per pixel. Exposure, shifts, offsets and corruption realizations can differ between views. The provided mask is definitive, including any missing bands. No further scaling, quantization or saturation applies. These are modeling bounds, not a list of hidden settings.

## Scoring

For reconstruction X and target T, relative error R(U,V) is the Euclidean norm of U−V divided by the Euclidean norm of V, flattening all entries together. All denominators are positive. Let E concatenate first forward differences along x, y and z, with unit index spacing and the last index omitted on each differenced axis. No boundary padding. Let L select the arithmetic mean of the 24 largest entries of a flattened tensor, counting ties with multiplicity. Equal entries are interchangeable. A denotes both supplied views together and B one withheld oblique view of the same scanner. Projection metrics compare clean line integrals over all detector pixels, including positions missing in the observations.

Each metric is computed per case in float32. Each of 12 regimes contributes 12 cases. Take float64 arithmetic means within each regime and then the equal-weight mean across regimes. Pooled limits apply to those means without adjustment. For each regime, write H for its mean edge error. The two local bone checks also account for boundary damage. Add 2H to each of that regime’s mean excess and missing bone errors before comparing with their regime limits. The other four regime checks use the unadjusted regime means. Every comparison must be at or below its limit. Comparisons use unrounded scores. All operator, schema, physical and quantitative tests must pass for reward 1. Any failure gives 0.

| Error | Definition | Pooled limit | Regime limit |
|---|---|---:|---:|
| Volume | R(X,T) | 0.0386 | 0.044 |
| Local excess bone | L(X−T) | 0.0607 | 0.202 |
| Local missing bone | L(T−X) | 0.0676 | 0.212 |
| Edges | R(E(X),E(T)) | 0.054 | 0.062 |
| Measured directions | R(A(X),A(T)) | 0.02115 | 0.0254 |
| Withheld direction | R(B(X),B(T)) | 0.0236 | 0.0276 |
