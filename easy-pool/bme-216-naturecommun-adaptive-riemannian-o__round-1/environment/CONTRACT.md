# Registration service contract

## Extension boundary

Implement the extension of `LiteLNCCLoss` in `registration.py`. Preserve every byte through the marker `    # Editable extension` inclusive, and all of `sensor.py`. Digests cover the prefix ending in the last letter of the marker and the entire sensor. Only the extension and local helper modules in the workspace are submissions. The host imports the class in Python 3. It consumes no executable, output file or checkpoint.

* `rectify(self, field, tracks, spacing, scale)` returns the detector offsets for this acquisition level. Omitting this method specifies zero offsets at every level.
* `advance(self, field, gradient, spacing, scale, index, count)` returns the entire next forward tissue displacement.
* `inverse(self, field, spacing)` returns the entire reverse tissue displacement for the final forward map.

All inputs are read-only. Each pair has a fresh instance. Store state for that pair on the instance only. The host calls these methods under `torch.no_grad()` and detaches their outputs. Local gradient tracking is allowed. Use only the stated inputs and your own computations. Apply the same deterministic procedure to every pair. Do not inspect caller state or test files, infer identity from order, access other pairs or external data, start processes, use network access, monkey-patch the runtime, change the objective or override its fixed methods (constructor, scale and iteration hooks, padding and forward). The host checks the fixed loss and prediction gradient against the sensor formula, requiring absolute loss difference < 1e−6 and maximum absolute gradient difference < 1e−5.

## Two coordinate systems

The fixed and undistorted moving frames cover the same closed cuboid. Voxel center (0,0,0) is the physical origin. Positive axes follow increasing indices. Native lengths D,H,W are 21–57 inclusive, all 1 modulo 4. At the current level, fields and gradients have shape **[d,h,w,3]**. Array axes are z,y,x and component order is x,y,z. The tuple `spacing` gives current x,y,z pitches in µm per voxel. Native pitches are 0.14–0.20 laterally and 0.28–0.48 axially. At fixed index p the corresponding undistorted moving index is p + field[p], in **current grid voxels**. The reverse starts at undistorted moving centers. The tissue deformation is smooth and clamped to zero on every outer face.

For each channel c the raw moving detector sees undistorted native point q at

    R(c,q,b) = q + (b_x(c,q_z), b_y(c,q_z), 0).

The unknown b is a **[2,D,2]** table of native x,y offsets in voxels. Evaluate it by clamping z to [0,D−1] and linearly interpolating adjacent rows. Keep x,y unbounded for point transfer. The scan can include common stage wander, color-dependent runout, jitter and abrupt slip at different depths in each channel. True components are bounded by 3 native voxels. The fixed scan defines the coordinate reference. Neither tissue map includes detector offsets.

At each level `tracks` contains the same **[2,N,6]** array in native voxel coordinates, with N = 16D per channel in scored pairs. A row holds (p_x,p_y,p_z,r_x,r_y,r_z). The fixed bead center p can be fractional. A correct link reports a noisy raw moving center r near R(c,p+t(p),b), where t is true tissue displacement trilinearly interpolated at p. Reported coordinates may fall outside the field of view. Subvoxel localization noise varies with depth and channel. A minority of links overall may be spurious, including coherent false associations and concentrated bursts in dim regions. Channels have separate bead lists. No validity labels, image arrays, regime labels or reference maps are provided.

## Acquisition sequence

The host uses kernel sizes [3,5,5], smooth_dr 0.0006 and the following schedule. A pair starts at zero displacement.

| Native stride s | Count | Window side |
|---:|---:|---:|
|4|14|3|
|2|16|5|
|1|22|5|

Each native length n becomes 1+(n−1)/s and pitch is multiplied by s. At transitions, trilinearly resample the last forward field with aligned corners, then multiply by two. The host calls `rectify` once on this starting field before the first gradient of each level. Its result must always have **native** shape [2,D,2] and units. Each table is committed for the entire level and evaluated. The service samples each original moving channel at R(c,q,returned table) for every native center q with border replication and aligned corners, as in `sensor.rectify_scan`. It forms the pyramid anew from that stack and the original fixed scan. At s > 1 apply a separable Gaussian with standard deviation s/2, radius s and replicated edges before sampling every s-th center starting at zero.

The host calls `advance` once for each index from 0 to count−1. Each gradient is measured at the current field. No future measurement, extra query or revision of a past table is available. After the last native update, the host calls `inverse` once.

The differential is the derivative of a loss to minimize with respect to the forward displacement. Moving intensities are trilinearly sampled with border replication and aligned corners. The scalar is negative mean signed local correlation over centers and two channels. Cubic windows include zero padding in the full divisor, with 0.0006 added to each nonnegative population variance. Backward scaling is twice the number of spatial centers divided by window volume. At exact knots the installed PyTorch grid sampler defines the derivative. The fixed code defines the floating point operations. Gains, background, staining, signal-dependent noise, blur and intensity response may differ across frames, channels and regions.

## Hard checks

Tensor inputs are finite float32 on cuda:0. Each result must be a finite plain torch.Tensor on cuda:0, float32 and of the specified shape. The two displacement methods return the input field shape. Every returned offset component must have absolute value ≤ 4. Every returned displacement component must have absolute value ≤ 0.00001 on every outer face. Each advance may change the field by at most 0.65001 in Euclidean voxel norm at any center relative to the input. These bounds include numerical allowances and use float32.

Both final maps must have local volume ratios in **[0.05, 6]** throughout the following discrete test. In every elementary voxel cell evaluate all eight corners. For each axis take the edge incident to the chosen corner, subtract its low-index mapped endpoint from its high-index mapped endpoint, and divide by that axis pitch when using physical coordinates. Use these x,y,z columns in order and test the determinant. Equivalently use mapped index coordinates with unit pitches for this determinant only. A single violation on either map fails the entire suite.

## Measurements

Use float64 on the submitted float32 values. Write S for the diagonal matrix of native pitches, u and v for returned forward and reverse fields, and t for the hidden true forward displacement in native voxels. For A through D exclude exactly floor(n/8) centers at **each** end of each axis of native length n. Take differences before cropping. J(w) is the physical Jacobian of p ↦ S(p+w[p]) with respect to Sp. Column i equals the corresponding identity column plus S times the centered two-neighbor difference of w divided by twice pitch i. At outer faces use one-sided first differences. E(w) = (J(w)ᵀJ(w) − I)/2.

* A is the arithmetic mean of e(p) = ‖S(u[p]−t[p])‖₂, in µm.
* B measures raw localization. With a the last returned table, form ‖S(R(c,p+u[p],a)−R(c,p+t[p],b))‖₂ in µm over both channels and retained centers together. Sort these M errors ascending and interpolate linearly between enclosing zero-based ranks at 0.95(M−1).
* C is the mean absolute difference between ln(max(det J(u), 1e−10)) and ln(det J(t)).
* D is the mean Frobenius norm of E(u)−E(t), counting all nine entries.
* E is the two-way round-trip RMS in µm. For both ordered pairs (a,b) = (u,v),(v,u) and **all** native centers p, compute ‖S(a[p]+b(p+a[p]))‖₂². Return the square root of the mean over both orders and all centers together. Evaluate b by trilinear interpolation on center indices, clamping each coordinate to the closed grid first.
* F measures scan calibration. With a_s the offsets returned at stride s, average ‖diag(sx,sy)(a_s[c,z]−b[c,z])‖₂ in µm over all three levels, both channels and all D native slices with equal weights. Here sx,sy are native pitches.

## Acceptance

There are five blocks of 12 pairs each. Block 1 emphasizes local expansion, 2 chromatic drift and uneven staining, 3 axial anisotropy and slip, 4 mismatched optical blur and 5 combined stress. For each metric take the arithmetic mean within each block. The pooled score averages all five block means equally, counting each pair once.

Five overlapping acquisition regimes have independent limits. For each regime average the indicated block means equally. Low slip covers 1, 2 and 4. High slip covers 3 and 5. Strong channel attenuation covers 2 and 5. Mild channel attenuation covers 1, 3 and 4. High precision refers to lower bead localization noise and covers 1, 2 and 3. Each entry below is an inclusive upper bound on the corresponding unrounded mean. Hard checks apply separately to every pair.

| Scope | A (µm) | B (µm) | C | D | E (µm) | F (µm) |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.02621 | 0.05335 | 0.02107 | 0.03758 | 0.001594 | 0.01584 |
| Low slip | 0.02557 | 0.04622 | 0.02133 | 0.03624 | 0.00142 | 0.01416 |
| High slip | 0.02823 | 0.0662 | 0.02153 | 0.0411 | 0.001905 | 0.01899 |
| Strong attenuation | 0.03129 | 0.06498 | 0.02439 | 0.04323 | 0.001639 | 0.01715 |
| Mild attenuation | 0.02354 | 0.04703 | 0.01942 | 0.03482 | 0.001607 | 0.01543 |
| High precision | 0.02447 | 0.05003 | 0.01986 | 0.0355 | 0.001641 | 0.01527 |

The host also runs an identical-frame pair with N = 0, zero true drift, and the same schedule and hard checks. Maximum absolute component of each final displacement must be ≤ 0.15 voxels. Fresh-instance reverse-order replay of two scored pairs must reproduce both final maps and all offset tables within maximum absolute difference 1e−5 in voxel units. These additional passes do not enter the means.

Use at most two CPU threads and one GPU. CUDA events around submitted methods must register positive aggregate duration. The suite has 480 seconds wall time including tensor library and candidate imports, image generation, measurement and replay. The runner stops the process after 540 seconds within a 600 second verifier budget. Process peak RSS must be ≤ 3 GiB and peak PyTorch CUDA allocation ≤ 2 GiB. Meeting all checks earns 1.0. Any failure earns 0.0.
