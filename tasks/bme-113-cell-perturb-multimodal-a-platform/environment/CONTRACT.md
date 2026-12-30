# Reconstructing a multiplexed tissue tile

Recover point emitters in a cropped, fixed-tissue fluorescence volume. Each emitter has one spectral label and a continuous location in the coordinates of the first round. Its label is measured across seven rounds of three colours each. A separate reference image records common fiducials in each round. A cell mask already exists in first-round coordinates. All data are simulated. The output is for quantitative imaging research.

## Integration

Only `processing/registration.py` and `processing/spot_decoding.py` are submitted, each at most 1 MiB of Python source. Add helpers within them. Preserve the fixed files `processing/{__init__,kernels,tile}.py` byte for byte. Extra files, cached results and standalone programs are ignored. The harness imports these modules as a package in a fresh directory, with isolated Python 3, and calls both functions once per tile. The same process can serve all tiles. Treat inputs as read-only. Return NumPy floating arrays. The harness converts them to float64 before evaluation.

Use deterministic CPU computation within 2 CPUs and 3 GiB combined resident memory. The complete test has a 580 s internal deadline within the 600 s verifier budget. Only the installed libraries and staged package are available to the worker. It runs without elevated privileges, with file reads restricted to the package and system runtime. Use no network, external data, auxiliary files, cross-tile information, verifier access or changes to the runtime. All answers must be computed from the current inputs.

## First stage

`processing.registration.imagestack_compute_registration(fiducials, coarse)`

* `fiducials` is float32 shaped (7,H,W). Each frame is a 2D exposure of a common population of bright, compact, approximately Gaussian fiducials. The population spans the field. Visibility and brightness vary by round. Extra peaks, spatially varying background, overlapping fiducials and shot noise are possible. The fiducials share the lateral motion of the sample.
* `coarse` has shape (7,2) and holds floating translation estimates in pixels from the fixed registration kernel. They indicate displacement **from reference to detector** in (y,x) order. The estimate for round zero is zero.
* Return residual displacement coefficients of shape (7,2,3). For a reference pixel (y,x), define u = 2y/(H−1)−1 and v = 2x/(W−1)−1. The two rows of coefficients for round r multiply (1,u,v) to give a vector added to coarse[r]. Call this total vector D[r,y,x]. The corresponding detector pixel is (y,x) + D[r,y,x]. Axial displacement is zero. All channels of a round share one affine map.
* Round zero must remain exactly fixed. The absolute value of each displacement component must be at most 8 pixels everywhere. The determinant of the Jacobian of the reference-to-detector map must be at least 0.90 in every round. Ground truth satisfies these bounds.
* The fixed resampler uses this map for every plane of every channel, with cubic interpolation and reflected borders as defined in `tile.py`. Registration error therefore propagates into all downstream measurements.

## Second stage

`processing.spot_decoding.extract_spot_traces(stack, codes, n_active, psf, gains, mixing, read_noise, mask)`

| Input | Definition |
|---|---|
| stack | Registered float32 array (Z,21,H,W) in detector counts. Bit b = 3r+c for zero-based round r and colour c. Negative readings are possible. |
| codes | Float32 binary array (K,21). Each row has four ones. Distinct rows differ in at least four positions. |
| n_active | Python integer. Rows 0 through n_active−1 are signal labels. Remaining rows are blanks. |
| psf | Float64 vector (3,) of Gaussian standard deviations in (z,y,x) sample units. Lateral widths are equal. |
| gains | Positive float64 vector (21,) of bit sensitivities. |
| mixing | Float64 matrix (3,3) with unit diagonal and small nonnegative off-diagonal entries. Entry (i,j) describes detector i's response to source colour j in the same round. |
| read_noise | Positive Python float giving the standard deviation of additive detector noise in counts. |
| mask | Int32 array (Z,H,W) of positive cell IDs, with zero reserved for background. IDs may be absent from individual planes. |

Held-out fields have 4–5 optical sections cropped from a stack, H and W between 96 and 160, K between 210 and 250 and n_active = 209. A plane step is 1.5 µm. Lateral pixels are 108 nm square. Coordinates measure indices, starting at zero at the first sample centre on each axis. Each field contains hundreds of emitters, up to 1,000. The smaller smoke fixture exercises the same interface.

### Acquisition

Each field has N true sources inside cells. Label frequencies vary by cell. Multiple emitters can fall within one optical resolution element. The following laws describe individual sites before superposition, detector effects and field selection.

* A source starts with the four on bits of its active label. Each independently disappears with the same field probability in [0.04, 0.085], independent of brightness and label. Missing bits emit zero. Every source remains in the scoring denominator.
* There are floor(cN) unrelated debris sites with c in [0.28, 0.61]. These sites can lie inside cells and have no true label. Each emits on one, two or three bits with probabilities 0.54, 0.42 and 0.04 respectively. Given the size, the subset is uniform without replacement among all 21 bits, independent of the panel. A triple can therefore be a subset of an active label.
* Both populations share the same brightness law. In unmixed unit-gain counts, A equals a common field scale in [85, 145] times exp(X) clipped to [0.37, 2.7] before scaling, with X normal of mean zero and standard deviation 0.42 per site. Each emitting bit has peak A times exp(Y) with independent zero-mean normal Y of standard deviation 0.135. All other peaks are zero. Identical three-bit emissions have no intrinsic brightness distinction.

Every held-out field satisfies these additional bounds on realized site counts, expressed as fractions of N. Exactly one bit is missing at 10–30% of sources, and no more than 5% of sources lose two or more bits. Debris triples contained in any active label number at most 2.1% of N and at most 12% of the number of sources missing exactly one bit. These bounds apply to underlying emissions, before noise or overlap.

Detector samples before registration are sums of continuous Gaussian spots centred at the displaced positions, evaluated at voxel centres with the specified widths and unit peak. The tails are truncated beyond the local detector stencil. The bit gains act before the colour mixing. A smooth background varies by bit and position. Each detector count has Poisson shot noise followed by independent zero-mean Gaussian read noise. Calibration values describe the detector before interpolation. No bitwise ground truth, exact source count or position list is supplied.

### Spot table and fixed export

Return (P,24) with 1 ≤ P ≤ 4096. Each row contains (z,y,x) followed by a fitted ideal trace of 21 peak heights in unmixed unit-gain counts. Supply one row per accepted emitter. Estimates may represent the ideal four-bit signal even when some observations are missing. Coordinates must lie in the closed sample-centre bounds [0,Z−1] × [0,H−1] × [0,W−1]. At the voxel obtained by taking floor(coordinate + 0.5) on each axis, the cell ID must be positive. Each trace entry must lie in [0,4096]. All returned values in both stages must be finite.

The fixed export uses the Euclidean norm of each trace as its magnitude (a zero norm is replaced by one). Its label is the nearest row of codes/2 in Euclidean distance to the trace divided by that magnitude. If several rows are equally nearest, choose the lowest zero-based row index across the full panel before checking for a blank. Compare distances mathematically using the submitted float64 trace values, with no tie tolerance. The magnitude must be at least 1 and the chosen distance must be at most 0.66. A chosen blank is invalid. The reported brightness is half the magnitude. Each valid row increments exactly one (cell ID, label) count. Any invalid row or violation of a stage or interface requirement fails the whole submission.

## Scoring

Each of 12 held-out acquisition regimes contributes one field. Let N be its true source count. Pair predictions with truths of the same label at distance d ≤ 1.25, where d² = 4(Δz)² + (Δy)² + (Δx)². This is an optical localization score in weighted index units. Matching is one-to-one, first maximizing cardinality and then minimizing total d². For ties the verifier uses SciPy linear assignment on each label in original row order with prediction rows and truth columns, and cost 1,000,000 for inadmissible entries, discarding those entries after assignment. At least one pair must exist. Let M be the number of pairs.

| Error (lower is better) | Definition per field | Mean limit | Any field limit |
|---|---|---:|---:|
| Registration | Square root of mean squared Euclidean error of D over all reference pixels and rounds 1–6, in pixels | 0.013 | 0.0175 |
| Miss fraction | 1 − M/N | 0.066 | 0.083 |
| False discovery fraction | 1 − M/P | 0.015 | 0.029 |
| Localization | Square root of mean d² across pairs | 0.143 | 0.168 |
| Photometry | Square root of mean squared natural log of (reported brightness / true A) across pairs | 0.133 | 0.143 |
| Cell profile | Sum over all cells and active labels of absolute predicted minus true count, divided by N | 0.086 | 0.105 |

True counts use the same nearest-voxel rule with true positions. Unmatched rows count in the predicted profiles. The mean is the unweighted arithmetic mean of the 12 field scores on each axis. Limits are inclusive, without rounding. Reward is 1.0 only if all validity requirements, all six mean limits and all six limits in every field pass. Otherwise it is 0.0.
