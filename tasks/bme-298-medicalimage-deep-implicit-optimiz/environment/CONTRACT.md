# Paired short-axis MR registration

## Deliverable

Edit `models/lku2d.py` in place. Supply the no-argument PyTorch module `FeatureBank` with `forward(self, scan)`. You may change its architecture and add helpers in `models/`. The verifier checks that this file changed and the supplied Python files under `solver/` are byte-identical. It imports your module from the workspace in a separate process. Only the returned feature values reach the registration engine. There is no displacement-file entry point.

The worker creates a fresh `FeatureBank().eval()` for each pair and calls it once under `torch.no_grad()`. The worker resets Python, NumPy and PyTorch seeds to zero before each pair. On a repeat in a different order each feature tensor must keep its shape and agree within an absolute tolerance of 1e-5 per element. Use deterministic CPU computations independent of call order, no cross-pair state, external data, network access, test inspection or changes to the runtime or evaluator. Work within two CPU cores, 3 GiB combined memory and 480 seconds for all feature extraction including imports and transfer to disk. Total verifier timeout is 600 seconds. No speed bonus.

## Acquisition

Each pair is a simulated short-axis slice. The fixed scan is end systole. The moving scan is a reference tag acquisition at end diastole. Both use a 96 by 96 field of view with square 1.4 mm pixels. Coordinates are **(x,y)** in full-resolution pixels, with (0,0) at the center of the upper left pixel, x increasing right and y down. Array indexing is [y,x]. The unknown correspondence is q(p) = p + u(p) from fixed locations p to moving locations q. This is a two-state pullback. All observations for this pair are available together. No intermediate frames, history, wraparound or time extrapolation are involved.

The input is a dictionary of NumPy arrays.

| Key | Shape and dtype | Meaning |
|---|---|---|
| mask | (96,96) bool | Fixed myocardial wall M, a nonempty annulus with both boundaries inside the image. No moving segmentation is supplied. |
| tags | (2,96,96,4) float32 | Fixed then moving. Components are real x, imaginary x, real y, imaginary y, in arbitrary signal units. |
| pitch | (2,) float32 | Nominal horizontal and vertical tag periods in pixels, each in [4,9]. |
| marks | (K,4) float32 | Rows (fixed x, fixed y, measured moving x, measured moving y). K is 12–32. Fixed coordinates are integer wall centers. Moving coordinates are noisy subpixel observations. Row order has no significance. |

The tags are reconstructed complex harmonics. For direction j the ideal unit signal at reference location z is exp(i θⱼ(z)), with θⱼ(z) = 2π zⱼ / pitchⱼ + bⱼ(z) in radians. The acquisition-specific phase offset field b includes arbitrary constant phase and smooth spatial deviations (gradient magnitude below 0.05 rad/pixel). The reference provides a noisy unit-amplitude measurement over the entire frame. The fixed wall carries the same phases at q(p), with unknown nonnegative spatially varying amplitudes up to 1.2. Both states have additive complex noise (per real component standard deviation at most 0.3). There may also be a superposed tag signal from other tissue with different motion. Outside M the fixed data are background. Intensities are unbounded by clipping. A hidden sector W within M has severe attenuation of the principal signal in both directions. W is defined by the acquisition's dropout region before contamination and noise.

The wall undergoes smooth translation, rotation, differential thickening and regional variation in motion. The true wall displacement has magnitude under 17 pixels. Tracks have subpixel-scale measurement noise and up to one third can carry gross errors of several pixels. No per-track reliability or true phase offsets are supplied. Phase agreement alone cannot distinguish locations a whole period apart.

## Returned features and registration

Return a list or tuple of two dense CPU float32 tensors, coarse then fine. At side length n = 48 and 96 respectively each must have shape (2,C,n,n), with 2 through 8 channels inclusive independently at each level. Stream 0 represents fixed, stream 1 moving. All entries must be finite and in [-128,128]. Channel semantics and feature construction are your choice. Each call must return both streams together.

The supplied `solver.diffeo.register(features, marks)` defines the downstream operation exactly. Its final full-resolution float32 displacement field U has shape (96,96,2) in (x,y) pixel units. Only this field is scored. The engine uses both levels, with a pair-specific linear feature readout calibrated from sparse correspondences. Inputs are detached at the worker boundary. For local inspection call the engine with gradients enabled outside the encoder's no-grad block.

Both levels cover the same pixel-edge extent. Index i at side n has full coordinate (i+0.5)96/n − 0.5 and normalized coordinate 2(i+0.5)/n − 1. Displacements in normalized coordinates scale by 48 to full pixels at either level. Feature sampling uses bilinear interpolation with replicated borders. Level transfer uses bilinear interpolation with half-pixel centers and edge replication. The gradient and displacement filters use zero padding. Track interpolation uses bilinear sampling with zero extension. The shipped functions define all floating-point operations, including derivatives at lattice points. No rounding to nearest centers is applied to the final field or predicted tag locations.

## Binary evaluation

There are 12 hidden acquisition regimes of six pairs each. For each pair evaluate the following losses in float64 after converting the returned displacement field. Norms of vectors are Euclidean. The **interior** I consists of pixels of M with all four axial neighbors in M. Let D be the centered first difference in pixels, using (value at +1 minus value at −1)/2 along each axis. Derivatives use the full image, including samples outside M at its boundary. Define J(V) = identity + DV with rows in component order and columns in derivative order (x,y). Define E(V) = (J(V)ᵀJ(V) − identity)/2. Strain thus describes the fixed-to-moving map. No mask touches the image border.

| Loss | Per-pair definition | Pooled limit | Each regime limit |
|---|---|---:|---:|
| Wall error, mm | 1.4 times mean norm of U − u over M | 0.0947 | 0.178 |
| Area change error | Mean absolute difference between det J(U) and det J(u) over I | 0.01486 | 0.02055 |
| Strain error | Mean Frobenius norm of E(U) − E(u) over I | 0.0185 | 0.0262 |
| Tag mismatch | Mean of 2 abs(sin((θⱼ(p+U) − θⱼ(q(p)))/2)) over both directions and all pixels in M excluding W | 0.0425 | 0.081 |
| Roughness, pixels | Mean over I of the norm of the sum of U at the four axial neighbors minus 4U at the center | 0.0188 | 0.0256 |

Tag mismatch uses the continuous noise-free phase fields, extended without coordinate clipping. Each regime score is the arithmetic mean of its six per-pair losses. Pooled scores are arithmetic means of the 12 regime scores. All limits are inclusive and applied before any display rounding. There is no ranking or tie-breaking.

Every U must be finite on the full frame. At **every** pixel in M require det J(U) ≥ 0.39 and norm of U ≤ 17 pixels. These discrete checks apply separately to each pair. They do not certify clinical safety. Reward is 1.0 only if the interface, integrity checks, every physical bound and every pooled and regime limit pass. Otherwise reward is 0.0.

`python3 smoke.py` exercises one small interface fixture. It supplies no accuracy target or estimate of hidden performance.
