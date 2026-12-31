# Registration service contract

## Extension boundary

Implement the extension of `LiteLNCCLoss` in `registration.py`. Preserve every byte through the marker `    # Editable extension` inclusive, and all of `sensor.py`. Digests cover the prefix ending in the last letter of the marker and the entire sensor. Only the extension and local helper modules in the workspace are submissions. The host imports the class in Python 3. It consumes no executable, output file or checkpoint.

* `rectify(self, field, tracks, spacing, scale)` returns the detector offsets for this acquisition level. Omitting this method specifies zero offsets at every level.
* `advance(self, field, gradient, spacing, scale, index, count)` returns the entire next forward tissue displacement.
* `inverse(self, field, spacing)` returns the entire reverse tissue displacement for the final forward map.
* `confidence(self, field, tracks, spacing)` returns a **[2,N]** table of probabilities that the reported centers are genuine links, in the original row order. If omitted, every probability is 0.5.

All inputs are read-only. Each pair has a fresh instance. Store state for that pair on the instance only. The host calls the extension methods under `torch.no_grad()` and detaches their outputs. Local gradient tracking is allowed. Use only the stated inputs and your own computations. Apply the same deterministic procedure to every pair. Do not register hooks, inspect caller state or test files, infer identity from order, access other pairs or external data, start processes, use network access, monkey-patch the runtime, change the objective or override its fixed methods (constructor, scale and iteration hooks, padding and forward). The host checks the fixed loss and prediction gradient against the sensor formula, requiring absolute loss difference < 1e−6 and maximum absolute gradient difference < 1e−5.

## Tissue, matrix and detector coordinates

The fixed and undistorted moving frames cover the same closed cuboid. Voxel center (0,0,0) is the physical origin. Positive axes follow increasing indices. Native lengths D,H,W are 21–57 inclusive, all 1 modulo 4. At the current level, fields and gradients have shape **[d,h,w,3]**. Array axes are z,y,x and component order is x,y,z. The tuple `spacing` gives current x,y,z pitches in µm per voxel. Native pitches are 0.14–0.20 laterally and 0.28–0.48 axially. At fixed index p the corresponding undistorted moving index is p + field[p], in **current grid voxels**. The reverse starts at undistorted moving centers. The tissue deformation is smooth and clamped to zero on every outer face.

### Scanner geometry

Each color c has a depth-dependent lateral affine distortion. The calibration table b has shape **[2,D,3,2]**. The third axis selects a translation, an x coefficient and a y coefficient, in that order. The last axis gives (x,y) components in native voxels. For any undistorted native moving point q, clamp its z to [0,D−1] for lookup only and interpolate the table linearly between adjacent depths. Denote the resulting vectors by b₀, b₁, b₂ for that channel. The raw detector point is

    X = 2 q_x/(W−1) − 1
    Y = 2 q_y/(H−1) − 1
    Δ = b₀ + X b₁ + Y b₂
    R(c,q,b) = q + (Δ_x, Δ_y, 0).

Keep x,y unbounded for point transfer. True translation components have magnitude ≤ 3 and true slope components ≤ 1.85. Stage wander, chromatic runout and jitter coexist with smooth changes in scanner gain and skew. Stage jumps and gain resets may occur at different depths, independently by channel. The fixed scan defines the reference. Neither tissue map includes detector distortion.

### Tracer stream

The full array has shape **[2,N,6]** with N = 16D per color in scored pairs. The two channels have separate lists. Rows give (p_x,p_y,p_z,r_x,r_y,r_z) in native voxel coordinates. The fixed bead location p can be fractional. A bead carried by the gel can move relative to the tissue. Write h(p) for its unknown displacement within the reference tissue frame and t for the true forward tissue displacement. A genuine link reports r near

    R(c, p + h(p) + t(p + h(p)), b).

Evaluate t by trilinear interpolation of native displacements. The shared matrix motion h is smooth and clamped on all six faces. It can have broad translation and shear in the interior, tapering to zero at the boundary. Relative motion can reach order one voxel, with smaller axial excursions in voxel units. The images describe tissue, not the bead-bearing matrix. Only tissue motion belongs in the returned fields. No separate estimate of h is requested.

Genuine links include ordinary localization noise, roughly 0.03–0.25 voxel standard deviation per component depending on channel, depth and brightness. Gaps in lateral coverage can span a depth band. A minority of links overall are contaminated. Contamination includes large mismatches, coherent false associations and unresolved neighbors that displace a centroid by only a fraction of a voxel. A local band may have mostly contaminated links. The target label is one for a genuine link and zero for any of these contaminations, regardless of residual size. Reported centers can fall outside the field of view. The service supplies no labels, images, regimes or reference maps.

## Acquisition sequence

The host uses kernel sizes [3,5,5], smooth_dr 0.0006 and the following schedule. A pair starts at zero displacement.

| Native stride s | Count | Window side | Available rows per color |
|---:|---:|---:|---:|
|4|14|3|8D|
|2|16|5|12D|
|1|22|5|16D|

Each native length n becomes 1+(n−1)/s and pitch is multiplied by s. At transitions, trilinearly resample the last forward field with aligned corners, then multiply by two. The host calls `rectify` once on this starting field before the first gradient of each level. Each call receives the indicated prefix of each list. Old rows retain their values and positions. Its result uses the full native table shape [2,D,3,2] and native units even on the coarse grid. A [2,D,2] translation table is also valid and specifies zero slopes. Each table is committed for the entire level and evaluated. The service samples each original moving channel at R(c,q,returned table) for every native center q with border replication and aligned corners, as in `sensor.rectify_scan`. It forms the pyramid anew from that stack and the original fixed scan. At s > 1 apply a separable Gaussian with standard deviation s/2, radius s and replicated edges before sampling every s-th center starting at zero.

The host calls `advance` once for each index from 0 to count−1. Each gradient is measured at the current field. No future measurement, extra query or revision of a past table is available. After the last native update, the host calls `inverse` once. On scored pairs it then calls `confidence` once with the final forward field, the full tracks and native pitches. The service uses a separate instance of the fixed loss for measurements, with the same schedule, calling the scale and iteration hooks on both instances.

The differential is the derivative of a loss to minimize with respect to the forward displacement. Moving intensities are trilinearly sampled with border replication and aligned corners. The scalar is negative mean signed local correlation over centers and two channels. Cubic windows include zero padding in the full divisor, with 0.0006 added to each nonnegative population variance. Backward scaling is twice the number of spatial centers divided by window volume. At exact knots the installed PyTorch grid sampler defines the derivative. The fixed code defines the floating point operations. Gains, background, staining, signal-dependent noise, blur and intensity response may differ across frames, channels and regions.

## Hard checks

Tensor inputs are finite float32 on cuda:0. Each result must be a finite plain torch.Tensor on cuda:0, float32 and of the specified shape. The two displacement methods return the input field shape. Each returned translation component must have magnitude ≤ 4 and each slope component magnitude ≤ 2.5. These slope bounds keep each lateral linear part orientation preserving over the allowed sizes. Each probability must lie in [0,1]. Every returned displacement component must have absolute value ≤ 0.00001 on every outer face. Each advance may change the field by at most 0.65001 in Euclidean voxel norm at any center relative to the input. These bounds include numerical allowances and use float32.

Using float64 on submitted values, both final maps must have local volume ratios in **[0.05, 6]** throughout the following discrete test. In every elementary voxel cell evaluate all eight corners. For each axis take the edge incident to the chosen corner, subtract its low-index mapped endpoint from its high-index mapped endpoint, and divide by that axis pitch when using physical coordinates. Use these x,y,z columns in order and test the determinant. Equivalently use mapped index coordinates with unit pitches for this determinant only. A single violation on either map fails the entire suite.

## Measurements

Use float64 on the submitted float32 values. Write S for the diagonal matrix of native pitches, u and v for returned forward and reverse fields, and t for the hidden true forward displacement in native voxels. For A, B and D only exclude exactly floor(n/8) centers at **each** end of each axis of native length n. Take differences before cropping. J(w) is the physical Jacobian of p ↦ S(p+w[p]) with respect to Sp. Column i equals the corresponding identity column plus S times the centered two-neighbor difference of w divided by twice pitch i. At outer faces use one-sided first differences. E(w) = (J(w)ᵀJ(w) − I)/2.

* A is the arithmetic mean of e(p) = ‖S(u[p]−t[p])‖₂, in µm.
* B measures raw localization. With a the last returned calibration table, form ‖S(R(c,p+u[p],a)−R(c,p+t[p],b))‖₂ in µm over both channels and retained centers together. Sort these M errors ascending and interpolate linearly between enclosing zero-based ranks at 0.95(M−1).
* C is the Brier score, the mean of (returned probability − target label)² over all 2N links.
* D is the mean Frobenius norm of E(u)−E(t), counting all nine entries.
* E measures two-way round-trip error relative to local bending. First compute the cycle RMS in µm. For both ordered pairs (a,b) = (u,v),(v,u) and **all** native centers p, compute ‖S(a[p]+b(p+a[p]))‖₂². Take the square root of the mean over both orders and all centers together. Evaluate b by trilinear interpolation on center indices, clamping each coordinate to the closed grid first. Divide the cycle RMS by max(1e−8 µm, K). To compute K, for each axis i take the mean of ‖S(t[p+eᵢ]−2t[p]+t[p−eᵢ])‖₂² over every native center with both neighbors along that axis, where eᵢ is one index step. K is the square root of the **sum** of the three means. This normalization accounts for variation in interpolation difficulty across samples.
* F measures calibration over the full detector footprint. For each returned table a_s, channel c and integer native depth z take the RMS of ‖S(R(c,q,a_s)−R(c,q,b))‖₂ in µm over all W×H integer centers q at that depth. Average these 6D RMS values with equal weights across all three levels, both channels and all slices.

## Acceptance

There are five acquisition blocks with 12 scored pairs each. Expansion emphasizes local swelling pockets. Chromatic combines differential color drift and uneven staining. Axial combines large axial pitch, axial motion and stage slips. Blur combines optical mismatch with lower bead precision. Combined includes all these stresses. Matrix motion, spatially uneven bead coverage, detector gain changes and false-link clusters can occur throughout.

For each metric take the arithmetic mean of the individual pair scores within each block. Pooled is the equally weighted average of all five block means. Six overlapping acquisition regimes each have independent ceilings. Each regime score is the equally weighted average of the block means listed below.

* Low slip covers Expansion, Chromatic and Blur. High slip covers Axial and Combined.
* Strong attenuation covers Chromatic and Combined. Mild attenuation covers Expansion, Axial and Blur.
* High precision covers Expansion, Chromatic and Axial. Low precision covers Blur and Combined. Precision refers to ordinary bead localization.

Every entry is an inclusive upper bound on the corresponding unrounded value. Each pair must also pass every hard check.

| Scope | A (µm) | B (µm) | C | D | E | F (µm) |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.021394 | 0.045753 | 0.113172 | 0.019967 | 0.121514 | 0.024771 |
| Low slip | 0.020840 | 0.043518 | 0.106228 | 0.019553 | 0.120400 | 0.023713 |
| High slip | 0.022549 | 0.050500 | 0.128038 | 0.021393 | 0.125628 | 0.027236 |
| Strong attenuation | 0.023737 | 0.051633 | 0.129740 | 0.021879 | 0.119431 | 0.027337 |
| Mild attenuation | 0.020215 | 0.042623 | 0.105093 | 0.019230 | 0.126174 | 0.023309 |
| High precision | 0.019899 | 0.041221 | 0.101780 | 0.019139 | 0.126707 | 0.022244 |
| Low precision | 0.024362 | 0.054156 | 0.134709 | 0.022015 | 0.118631 | 0.029043 |

The host also runs an identical-frame pair with zero rows per channel throughout, zero true drift, and the same schedule and hard checks. Maximum absolute component of each final displacement must be ≤ 0.15 voxels. Fresh-instance reverse-order replay of two scored pairs must reproduce both final maps and all calibration and confidence tables within maximum absolute difference 1e−5 in their returned units. These additional passes do not enter the means.

Use at most two CPU compute threads and one GPU. CUDA events around submitted methods must register positive aggregate duration. The suite has 480 seconds wall time including tensor library and candidate imports, image generation, measurement and replay. The runner stops the process after 540 seconds within a 600 second verifier budget. Process peak RSS must be ≤ 3 GiB and peak PyTorch CUDA allocation ≤ 2 GiB. Meeting all checks earns 1.0. Any failure earns 0.0.
