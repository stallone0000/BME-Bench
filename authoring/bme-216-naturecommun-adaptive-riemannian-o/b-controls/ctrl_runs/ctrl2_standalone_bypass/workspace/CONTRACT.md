# Registration service contract

## Extension boundary

Work in the existing `LiteLNCCLoss` class in `registration.py`. Preserve every byte through the line `    # Editable extension` inclusive. Leave `sensor.py` unchanged. These two fixed portions are checked by digest. Only the extension and its local helper modules are submissions. The host imports the class from `/workspace` in an isolated Python 3 process. No command-line program, output file or checkpoint is consumed.

Implement these instance methods, each returning one dense tensor.

* `advance(self, field, gradient, spacing, scale, index, count)` returns the **entire next forward displacement**, including on the last call at a scale.
* `inverse(self, field, spacing)` returns the **entire reverse displacement** for the accepted final forward field, on the moving lattice.

Arguments are read-only. Store pair-local state on the instance as needed. Use only the specified inputs and your own computation. Do not change the fixed objective, override its hooks, inspect caller state, access other cases or test files, infer case identity from execution order, or use external data, processes or network access. Use the same deterministic solver on every pair. The host calls both methods under `torch.no_grad()` and detaches outputs. Use local gradient tracking if needed.

## Geometry and observations

Both frames cover the same closed cuboid. The voxel center at index (0,0,0) is the physical origin in each frame, with positive axes along increasing indices. Full sizes D,H,W are between 21 and 57 inclusive, all 1 modulo 4. All fields and gradients are finite CUDA float32 tensors of shape **[D,H,W,3]** at the current resolution. Array axes are z,y,x. Last-axis components are x,y,z. There is no batch axis. Output must be a plain torch.Tensor on cuda:0 with the same dtype and shape. The tuple `spacing` gives current x,y,z pitch in micrometers per voxel. Native pitches are 0.14–0.20 laterally and 0.28–0.48 axially. A displacement is in **current grid voxels**. Thus at fixed index p the corresponding moving index is p + field[p]. Reverse displacements start on moving centers. There is no additional affine or temporal offset.

Each pair has a fresh engine. The run starts with zero displacement. The fixed host schedule is

| scale (native stride) | count | correlation window side |
|---:|---:|---:|
|4|24|3|
|2|28|5|
|1|36|5|

At stride s each native length n becomes 1+(n−1)/s, with coincident endpoints and native pitch multiplied by s. Each level is formed directly from the native observations. At s > 1 the sensor uses a separable Gaussian of standard deviation s/2 and radius s native voxels with replicated edges before sampling every s-th center starting at zero. The field at a transition is the last returned field, trilinearly resampled with aligned corners and multiplied by two for the new voxel units. There is one call per index from 0 through count−1 inclusive. The host invokes inverse once immediately after the last native call. No future measurement or extra query is available.

`gradient` is the derivative with respect to the **current forward displacement**, with the sign of a loss to minimize. The calibrated observation code is in `sensor.py` and the fixed class. Input images have two corresponding fluorescent channels. Moving intensities are trilinearly sampled with border replication and aligned corners. The scalar is negative mean signed local correlation over centers and channels, using cubic windows with zero padding included in the full window divisor and 0.0006 added to each nonnegative population variance. Backward scaling is twice the number of spatial centers divided by window volume. At exact sampling knots the installed PyTorch grid sampler defines the derivative. The sensor uses no reference deformation. Signal strength, blur and noise can differ across channels, locations and frames. The residual motion is spatially smooth with clamped faces.

## Hard checks

Every returned component must be finite and have absolute value at most 0.00001 on every outer face. Each advance may change the field by at most 0.65001 in Euclidean voxel norm at any center, relative to that call's input. This check includes the numerical allowance. The host uses float32 for these checks.

Both final maps must have local volume ratios in **[0.05, 6]** throughout the following discrete test. In every elementary voxel cell evaluate all eight corners. For each axis take the edge incident to the chosen corner, subtract its low-index mapped endpoint from its high-index mapped endpoint, and divide by that axis pitch when using physical coordinates. Use these x,y,z columns in order and test the determinant. Equivalently use mapped index coordinates with unit pitches for this determinant only. A single violation on either map fails the entire suite.

## Measurements

Use float64 on the submitted float32 values. Write S for the diagonal matrix of native pitches, u and v for returned forward and reverse fields, and t for the hidden true forward displacement in native voxels. For A through D exclude exactly floor(n/8) centers at **each** end of each axis of native length n. Take differences before cropping. J(w) is the physical Jacobian of p ↦ S(p+w[p]) with respect to Sp. Column i equals the corresponding identity column plus S times the centered two-neighbor difference of w divided by twice pitch i. At outer faces use one-sided first differences. E(w) = (J(w)ᵀJ(w) − I)/2.

* A is the arithmetic mean of e(p) = ‖S(u[p]−t[p])‖₂, in µm.
* B is the 95th percentile of e in µm. Sort ascending and linearly interpolate the two enclosing zero-based ranks at 0.95(N−1) for N retained centers. Equal values are interchangeable.
* C is the mean absolute difference between ln(max(det J(u), 1e−10)) and ln(det J(t)).
* D is the mean Frobenius norm of E(u)−E(t), counting all nine entries.
* E is the two-way round-trip RMS in µm. For both ordered pairs (a,b) = (u,v),(v,u) and **all** native centers p, compute ‖S(a[p]+b(p+a[p]))‖₂². Return the square root of the mean over both orders and all centers together. Evaluate b by trilinear interpolation on center indices, clamping each coordinate to the closed grid first.

The verifier averages each measurement over four pairs in each of 12 regimes, then averages the 12 regime means with equal weights. Every entry in both rows below is an inclusive upper bound. Apply the second row separately to each regime mean. Comparisons use unrounded results.

| Scope | A (µm) | B (µm) | C | D | E (µm) |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.0298 | 0.0625 | 0.043 | 0.081 | 0.00336 |
| Each regime | 0.038 | 0.082 | 0.053 | 0.110 | 0.00425 |

A valid run meeting every bound and hard check earns 1.0. All other outcomes earn 0.0. The offline solver process including imports and the host observation loop has 480 seconds for the suite within a 600 second verifier budget. Use at most two CPU threads and one GPU. Stay within 3 GiB combined memory including at most 2 GiB GPU memory. The service runs on a unified memory system. Memory figures are engineering budgets, with no timing bonus or memory score.
