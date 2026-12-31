# Two-contrast recovery contract

## Execution

Use Python 3 in `/workspace`. Edit only the bodies of `Diffusion.correct_source` in `diffusion.py` and `MedicalRunner.predict` in `runner.py`. The verifier checks the Python syntax trees outside those bodies, including `interface.py`. Put your imports and any nested helpers inside the two bodies. Replace both stubs. Work only from the provided tensors and immutable schedule, using installed libraries. No external data, auxiliary scripts, hidden file access, process inspection, simulator replay, protocol or sample lookup, state across calls, or modifications to the engine, inputs or execution environment. The methods must be deterministic and perform the image inference themselves. Use the first estimate as input to the second stage.

The entry point is `interface.reconstruct`. It makes a new runner and calls the two methods once per batch under no-grad. Results are evaluated after detaching. A single CPU worker handles all 12 batches with two threads. Stay within 3 GiB total including the harness. The full verification timeout is 600 seconds. There is no speed score. Run `python3 smoke.py` for a single shape and range check on a small illustrative input.

## Coordinates and tensors

Each batch represents one imaging protocol. It contains 48 independent axial 96 by 96 slices. No through-plane adjacency, anatomical pairing across samples or temporal history is implied. Smoke uses one 24 by 24 slice. The shape convention throughout is `B,1,H,W`. Indices are zero-based pixel centers, origin at top left, row increasing down and column increasing right. Spacing is 2 mm in each direction. All widths and distances below are in pixels. Intensities are dimensionless. No display window, signed rescaling, spatial crop or hidden intensity normalization is applied.

All method arguments are CPU torch tensors. Unless specified otherwise each is float32 with image shape.

| Argument | Meaning |
|---|---|
| x1 | Measured fast T1-weighted magnitude, zero outside body. Nonnegative and possibly above one. |
| pet | PET counts divided by acquisition exposure. Nonnegative, possibly above one. Includes spillover outside the body. |
| body | Boolean common MR support, including subcutaneous tissue. |
| scale | Exact spatial standard deviation multiplier computed by the provided frozen PET and region encoder, within [0.2, 2]. |
| table | Float32 `B,7,3` scanner references. Columns give unblurred source, T2 and uptake tissue means, in that order. |
| step | Int64 `B`, one zero-based index into the installed 200-entry schedule per slice. Interior states only, between 70 and 105 inclusive. |
| xt | Signed noisy state at that index on the same pixel grid. Do not assume a display range or zero exterior. |
| sigma | Float32 `B`, single-quadrature standard deviation of MR magnitude acquisition noise, between 0.015 and 0.032. |
| clean | Second method only. A copy of your first return value. |

The wrapper also receives `region` (int64 B, 1 through 5 for head/neck, thorax, abdomen, pelvis and thighs) and `organs` (float32 B by 4 presence indicators for table rows 2 through 5). Their effect on corruption is already in `scale`. The methods receive exactly the parameters in their signatures. The runner exposes its schedule as `self.diffusion`, the first method as `self`.

## Phantom and measurement semantics

Each phantom contains contiguous deformed tissue compartments, smaller structures and partial-volume interfaces. The thigh view can have two disconnected components. Table rows 0 through 6 denote peripheral fat, muscle, solid parenchyma, water-rich soft tissue, fluid-like material, marrow-like material and lesion. These are signal classes in a simplified phantom. In particular the body has a predominantly fatty outer rind, typically several pixels thick. Not every class need appear in every scan. Reference levels vary between scans. Within-class MR signals have partly shared, spatially correlated texture with typical deviations of 0.01 to 0.025, on scales from one to several pixels. There are multiple compact focal lesions and separate compact physiologic hotspots in otherwise normal tissues. Both can be avid. Only lesions change the MR tissue class. Focus diameters are of order 3 to 14 pixels. Positions, boundaries, tissue identities and the assignments of hotspots are unavailable.

Both ideal MR images are formed with a Gaussian point spread of standard deviation 0.72, applied to the textured tissues with exterior zero, then masked to the body. The clean source S is this noise-free magnitude before coil shading. The T2 endpoint T is the corresponding second contrast clipped to [0,1]. These two targets are registered exactly. The measured x1 has a positive smooth multiplicative receive field on S followed by independent equal-variance Gaussian noise on real and imaginary channels and magnitude formation, with the noiseless signal on the real channel. The exterior is then reset to zero. Log gain includes an offset, a broad gradient, quadratic variation and a weak smooth residual. Relative sensitivity can vary by tens of percent across a slice. Target T has no such field.

PET uses the uptake references before MR texture and blur. Normal hotspots replace only the local uptake with lesion-like values. The continuous mean image has isotropic Gaussian blur of roughly one to three pixels standard deviation and a residual in-plane translation of up to two pixels per axis, in either direction. Positive displacement moves content toward increasing indices. Translation uses bilinear interpolation with zero outside the sampled domain. PET noise is independent Poisson counting noise with a common exposure per protocol in the range 30 to 120 counts per unit. Exposure, PET displacement, blur width and the MR receive field are unknown. The supplied scale uses the observed PET exactly as delivered, even when displaced.

All acquisition Gaussians use discrete unit-sum separable weights truncated at radius floor(4 times standard deviation + 0.5). PET blur and random field filtering use half-sample reflection, with index -1 mapping to 0. MR blur uses zero padding without renormalization at the boundary. There is no periodic wrap. Internal estimation and padding choices are yours.

The noisy state is generated by the existing `q_sample` with x0 equal to T, x1 equal to the **measured** source, the supplied scale as noise_scale and ot_ode false. The Gaussian realization is independent across pixels and slices and unavailable. Both cumulative schedule sums include the current step. The measured state is a translation intermediate, not a third scanner acquisition. Recovery is evaluated at that single step. No trajectory extrapolation or future samples are supplied.

## Returns and invariants

1. Return your estimate of S as a finite CPU float32 torch.Tensor of image shape in [0,1].
2. Return the finite standardized residual R in [-50,50], also a CPU float32 torch.Tensor of image shape. The wrapper converts it to Y = xt − std_fwd[step] × R using `compute_pred_x0`, without clipping. It scores Y against T. The allowed Y interval is [-0.00001, 1.00001].

Both the source estimate and Y must have absolute value at most 0.00001 everywhere outside body. This constraint applies to Y, not R. Bounds are inclusive. Invalid outputs, missing implementations, exceptions and timeouts fail the task.

## Quality gates

Let E = Y − T. Each row below produces one number per protocol. Means within a protocol include all selected pixels or pairs across the batch with equal weight per element, without a separate per-slice average. L is the hidden lesion class before blur. H is the hidden physiologic hotspot mask within the body excluding L. The masks are defined on the original MR grid before PET displacement. Every protocol has nonempty selections.

| Measure | Protocol calculation | Mean limit | Individual limit |
|---|---|---:|---:|
| Corrected source | Mean over body of ((estimate − S) / sigma)² | 0.458 | 0.530 |
| T2 fidelity | Mean over body of E² | 0.00152 | 0.00180 |
| Interface detail | Mean of (E[j] − E[i])² over selected neighbor pairs | 0.00190 | 0.00213 |
| Lesion | Mean absolute E on L | 0.077 | 0.1138 |
| Physiologic hotspot | Mean absolute E on H | 0.0377 | 0.0434 |

For interface detail take each rightward and downward unit pair exactly once, both centers inside body, with absolute T difference **at least** 0.055. Combine the two directions before averaging. There are no diagonal, outside-image or cross-slice pairs. No tie breaking or ranking is involved. Metrics convert the float32 outputs, targets and sigma to float64 before subtraction and reduction. There is no rounding, clipping or tolerance on scores. Each of the five unweighted arithmetic means across 12 protocols must be at or below the corresponding mean limit. Every protocol must also satisfy each individual limit. All ten gates and the invariants are required for reward 1.0, otherwise reward is 0.0.
