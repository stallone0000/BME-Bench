# Three-plane cardiac MR reconstruction contract

## Study and submission

One call covers a tracked midventricular material slab through a heartbeat. It consists of three contiguous, equally thick short-axis layers indexed by z = 0, 1, 2 from apical toward basal. Each layer is represented by its midplane. The slab follows longitudinal shortening. Myocardium may redistribute between layers, but none enters or leaves the slab. This is a synthetic imaging model. The tolerances are benchmark specifications.

The fixed entry point is `cine.reconstruct(image, labels, confidence, spacing, dt, mixing, depth)`. Only code **below** the line `# === CINE EXTENSION ===` in `component.py` is editable. Both required methods belong to the supplied class. Class and module helpers may follow. Only this module is submitted. Keep the original prefix through the marker, driver, priors and other supplied files intact. All frames must pass through the existing component analysis and both extension methods in the driver. No standalone entry point or result files are used.

## Inputs

There are T synchronous phases per layer. T is 10–16, H and W are 64–192. Let F = 3T. **Frame f = zT + t** is phase t of layer z, with t from 0 to T−1. Time wraps *within each layer* from T−1 to 0. Layer indices never wrap. Phase zero is arbitrary. Phase t is at t·dt seconds and the period is T·dt. All observations are available together.

| Argument | Specification |
|---|---|
| image | uint8 [F,H,W] simultaneous magnitude images, values 0–255 |
| labels | uint8 [F,H,W] coarse predictions, 0 background, 1 cavity, 2 myocardium |
| confidence | float32 [F,2,H,W] independent probabilities in [0,1], cavity then myocardium |
| spacing | float s, 1.2–2.0 mm per pixel, isotropic in plane |
| dt | float, 0.04–0.11 seconds per phase |
| mixing | float64 [T,3,3] calibrated slice response at each phase |
| depth | float64 [T] navigator measurement h[t], 6–10 mm per layer, also the separation of adjacent midplanes |

Both methods receive the last two arrays as `self.mixing` and `self.depth`. Pixel centers are at integer (row, column) coordinates from (0,0) at top left to (H−1,W−1). Rows increase down, columns right. All planes share axes and sampling grid. No padding, spatial wrap or unknown inter-array rescaling. Labels need not follow probability thresholds and probabilities need not sum to one.

### Observation model

For a fixed phase and pixel let S be the three unmixed real nonnegative slice signals including local receive sensitivity and partial volume. In the common-phase model, u = mixing[t] S. The magnitude observation in channel z is the nearest integer to sqrt((u[z] + n₁)² + n₂²), clipped to [0,255]. The two noise components are independent centered Gaussian samples. The matrix is nonnegative, symmetric and tridiagonal with rows summing to one and each off-diagonal at most 0.25. Cross-talk acts at the same scanner pixel before magnitude formation. The prediction maps are coarse estimates of the corresponding layer's anatomy. The matrix applies only to the MR signals. The navigator gives physical layer thickness directly.

Blood generally appears brighter than muscle, as does tissue immediately outside the wall. Include papillary structures in the blood pool and exclude adjacent cavities and exterior tissue. Expect transitions blurred on roughly a one-pixel scale, spatial gain variation, magnitude noise, dark papillary bundles and moving bands of very low contrast. A broad sector can lose both interfaces for much of a cycle in one plane while remaining visible in its neighbors. Smooth interlayer taper, twist, regional dysfunction and motion can change radii and centers across the slab. There is no assumption of identical contours, constant cross-sectional wall area, or a fixed center. Initial interfaces can be displaced by several pixels over correlated arcs and phases. Under protocol shift, both excessive and low confidence occur. The supplied component densities are informative jointly across the slab and cycle. A mimic may be preferred in individual frames or across a single layer.

## Required outputs

`associate(self, frames, spacing, dt)` receives a tuple of F tuples, each containing one to three candidate (cavity, wall) pairs of dictionaries.

* `component` is an 8-connected component ID within a label and frame, numbered from 1 by first pixel in row-major order. The exterior is background. The driver orders pairs by cavity ID. The paired wall is nearest to the cavity in Euclidean centroid distance with ties going to the smaller wall ID.
* `center` is the unrounded arithmetic mean (row, column) of the component pixels. `size` is their count. `log_score` is the supplied model's natural log density and `keep` its Boolean screening decision. All pairs are available. IDs and tuple positions have no identity across frames.

Return a NumPy integer array [F] of **zero-based indices into the supplied tuples**. At each frame exactly one cavity centroid is within 6 pixels inclusive of the latent LV center in Euclidean distance. This is the required target. One wrong assignment anywhere fails the suite. The assignment fixes the measurement origin and cannot be revised during delineation.

`delineate(self, image, labels, confidence, centers, spacing, dt)` receives the original arrays and selected cavity centroids as float64 [F,2] in (row, column) order. Return a finite NumPy float32 or float64 array [F,2,72] of radii in **pixels** about these exact origins. Boundary b = 0 is endocardial (inner) and b = 1 epicardial (outer). Ray j, 0 through 71, points at angle θ = 2πj/72, clockwise from right. Radius r gives the offset (r sin θ, r cos θ). The continuous hidden surfaces supply the corresponding target intersections on these same rays.

## Mandatory geometry and conservation

Evaluate in float64. Require inner radius ≥ 3, outer radius ≤ 33 and outer minus inner ≥ 1.5 pixels at every ray. On each boundary require absolute difference ≤ 4 pixels between consecutive radii including rays 71 and 0. In each frame the largest outer radius must be ≤ min(row, column, H−1−row, W−1−column) at the selected center. These constraints preserve a single closed cavity surrounded by a connected annulus in the continuous radial model.

Write R[z,t,b,j] for the radii. Define A[z,t,b] = π s² mean_j(R[z,t,b,j]²) in mm². Define the slab cavity volume V[t] = h[t] sum_z A[z,t,0] and myocardial volume M[t] = h[t] sum_z (A[z,t,1] − A[z,t,0]) in mm³. Use this midpoint quadrature without endpoint weights or caps. The **hard conservation check** on each study is

    max_t | M[t] / mean_t M[t] − 1 | ≤ 0.001

It applies at every phase including the first. Targets meet the same constraints. This numerical tolerance allows for sampling a continuous surface on finite rays. No such conservation condition applies to cavity volume.

## Measurements

Use the same definitions on prediction and target, without any alignment or scaling. The difference Δ of a quantity denotes predicted minus target. All means and root mean squares (RMS) are unweighted over the stated indices.

1. **LV loss**. At every pixel center evaluate radius at its polar angle by periodic linear interpolation of the two adjacent ray radii. LV contains distances strictly below the inner radius, including the origin. Wall contains distances at least the inner radius and strictly below the outer radius. Other pixels are background. In each frame divide the size of the symmetric difference of predicted and target LV masks by the sum of their pixel counts. Average over all F frames. Empty LV or wall masks are invalid.
2. **Wall loss**. Apply the same Dice loss to the wall masks.
3. **Emptying-rate error** (1/s). Take RMS over t of (ΔV[(t+1) mod T] − ΔV[t]) / (dt · mean_t V_target[t]). Use the continuous areas above, independent of rasterization.
4. **Sector thickness error** (mm). Sector k = 0,…,5 uses rays 12k through 12k+11. Let Q[z,t,b,k] be s times the mean radius on these rays. Use RMS over z,t,k of Δ(Q[z,t,1,k] − Q[z,t,0,k]).
5. **Through-plane slope error** (dimensionless). For each boundary and fixed scanner sector define G[z,t,b,k] = (Q[z+1,t,b,k] − Q[z,t,b,k]) / h[t] for z = 0,1. Use RMS of ΔG over z,t,b,k. Each layer uses its own assigned center. No additional rotation or centroid displacement term is applied.

## Execution and acceptance

Treat all inputs as read-only. Return deterministic, bit-identical results per study irrespective of order, with no state across calls. Use the installed CPU stack, at most two cores and 3 GiB total memory. No network, external weights, hidden-data access, changes to analysis or evaluation machinery, or reliance on case order. The 600 s verification timeout includes generation and scoring. Exceptions, interface violations, nonfinite results, missing outputs or any failed hard check give zero reward.

There are six regimes of 36 independent studies each. Each regime value is the arithmetic mean of its study metrics. Each pooled value is the arithmetic mean of the six regime values. Compare without rounding. Reward is 1 only if every mandatory check passes, every pooled metric is at or below its pooled limit and **each regime** is at or below every corresponding regime limit. Otherwise reward is 0.

| Metric | Pooled limit | Limit for each regime |
|---|---:|---:|
| LV loss | 0.0112 | 0.0131 |
| Wall loss | 0.0230 | 0.0269 |
| Emptying-rate error (1/s) | 0.0448 | 0.0538 |
| Sector thickness error (mm) | 0.270 | 0.314 |
| Through-plane slope error | 0.0370 | 0.0445 |
