# Registration contract

## Execution

Implement two Python methods in this package. The interface is `engine.estimate(raw)`. The caller supplies independent synthetic acquisitions, with no reference solution, patient history or case identity. Each frame must be processed on its own. Results must be deterministic. Seed any randomness. No training downloads, network access, GPU, external services, file-based answers or interaction with the grader are permitted.

The runner copies regular `models/*.py` source files to a clean directory. Edit `models/matching.py` and `models/deform.py` and add sibling Python modules as needed. Use package imports. The empty `models/__init__.py`, `models/operators.py` and `engine.py` are fixed and checked byte for byte. Your code runs as an unprivileged user with a read-only source directory, writable temporary storage, two CPU cores and single-threaded numerical libraries by default. Python 3, NumPy, SciPy, PyTorch and Numba are available. Use at most 3 GiB combined working memory including the grader. The complete batch of 36 frames has a 480 s worker timeout within a 600 s verification timeout. There is no speed score.

A fresh instance of each class is used per frame in a single Python process. Inputs must be treated as read-only. Only the returned numbers are passed to the independent reconstruction. Invalid outputs, nonfinite values, exceptions, timeouts, missing methods, modifications to fixed components or any missed limit score zero. All limits are inclusive.

## Geometry and observation

The right-handed camera coordinates are x right, y down, z forward. Distances are mm unless indicated. Integer pixel centers start at (0,0) in the upper left. For point (X,Y,Z), the column is fx X/Z + cx and the row is fy Y/Z + cy. There is no lens distortion. A positive entry of the observed depth is axial range in relative units, with one unknown positive multiplier in mm per unit. A 3D transform uses column convention R x + t. Arrays of row vectors use `x @ R.T + t`.

Both methods receive the same `frame` dictionary. Floating arrays are NumPy float64. Indices are zero-based int64. Let N be the number of vertices, L the number of nonzero depths, M the number of descriptor samples. The graded meshes are closed triangulations with 1,000–1,600 vertices and 2N−4 faces. Images have H = 132 and W = 180. There are 800 samples per acquisition. The tiny smoke fixture only checks interface wiring.

| Key | Shape | Meaning |
|---|---|---|
| V | N × 3 | Preoperative vertex coordinates in the centered CT model frame |
| material | N × 3 | Dimensionless unit directions in the preoperative material coordinate system |
| F | (2N−4) × 3 | Vertex indices per triangle. No consistent winding is promised |
| K | 3 × 3 | Intrinsics with diagonal fx, fy, 1 and last column cx, cy, 1 |
| mask | H × W bool | Visible organ region excluding occluders |
| depth | H × W | Relative range, zero for unavailable samples. Positive values can include gross errors |
| cloud | L × 3 | Backprojected positive depths in row-major order, still in relative units |
| sample | M | Distinct indices into cloud, in descriptor order |
| target | M × 3 | cloud[sample] |
| src, dst | N × 32, M × 32 | Unit descriptors at V and target respectively |
| confidence | N × M | Fixed bidirectional match scores from the descriptor interface, larger suggests more likely |
| bulk | N × 3 × 6 | Broad displacement responses in object coordinates, mm per coefficient |
| local | N × 3 × 16 | Local displacement responses in the same units, before gating |
| gate | N | Dimensionless local tissue response in [0,1] |

Each view is partial, with arbitrary roll, possible clipping, occlusion and missing samples. The mask marks first hits outside the tool footprint before range dropout. The multiplier s* is in [0.7,1.4]. Each anatomy has one fixed acquisition. The following are generation guarantees for the graded suite. They impose no additional return values.

### Measurement uncertainty

After multiplication by s*, non-spike depths equal first-hit Z plus independent zero-mean Gaussian noise and a spatial sinusoidal drift of amplitude at most 0.024 mm. There is no additional offset or gain. The realized non-spike errors have absolute mean bias at most 0.002 mm, RMS at most 0.070 mm and magnitude at most 0.32 mm. At most 20% of positive depths have an extra independent spike of magnitude up to 18 mm.

Source descriptors are independent normalized isotropic Gaussian vectors. For a reliable sample the clean descriptor is the normalized blend of the three source descriptors with the first hit's 3D barycentric weights. Decoys substitute an unrelated source vector. Both receive independent isotropic Gaussian perturbations with component standard deviation at most 0.025 before renormalization. At least 300 samples per frame are reliable and spike-free together. Membership, clean hits and clean descriptors are latent. Noise is stochastic in the acquisition model and fixed for scoring. It cannot be chosen to compensate for a different pose or deformation.

### Metric anchor and hidden tissue

The true object coordinates use the same two displacement terms as X below, with one shared coefficient vector per frame (absolute entries at most 2) and an additional residual E. In each coordinate j, Eᵢⱼ = 0.006 sin(6 materialᵢⱼ + φⱼ) mm with one unknown phase per axis shared across all vertices. Thus every vertex has residual norm below 0.0104 mm. The absolute fractional dilation |Σᵢ Vᵢ·Eᵢ| / Σᵢ ‖Vᵢ‖² is at most 0.00005. There is no independent posterior motion.

The metric reference is the part of the visible CT geometry that no permitted displacement or translation can reproduce. The following bounds hold on the m jointly reliable samples defined above, before measurement noise. Evaluate each vertex field at the clean hits by 3D barycentric interpolation. Stack the resulting triples in sample order.

* Let D contain the six broad and sixteen gated local fields, six residual fields (sin and cos of 6 materialᵢⱼ along axis j for each j, with unit amplitude), and three unit translations. The RMS distance of interpolated V from the column space of D is at least **1.5 mm**, using the stacked Euclidean distance divided by √m.
* Let U be the m clean camera hits in mm. Append to D the nine fields obtained by taking each coordinate of (U − mean(U))/50 mm along each of the three axes. With distances expressed numerically in mm, this 3m × 40 matrix divided by √m has smallest singular value at least **0.0018**.

These conditions exclude a free dilation and any combination of responses supported only behind the visible surface. Even allowing a general linear change of camera coordinates, the clean material hits and relative ranges constrain all shared coefficients. These are properties of the phantoms, not accuracy guarantees for arbitrary noisy data.

## Returned state

`Matching.forward(self, frame)` must return `(s0, index, weight)`. Each of the M samples nominates one source vertex. `index` is an integer vector of length M in [0,N−1]. `weight` has shape (M,), entries in [0,1], sum at least 1, and positive support on at least 12 distinct nominated vertices. Zero weights still require valid indices. The scalar s0 must be in [0.5,2].

The fixed pose operator returns the proper rotation R0 and translation t0 minimizing the weighted sum of squared distances from transformed V[index] to s0 times target. The largest to smallest singular value ratio of the weighted centered cross covariance must be finite and at most 100000. The initial pose is scored directly.

`Deformation.register(self, frame, initial)` receives the tuple `initial = (s0, R0, t0)` with shapes scalar, (3,3), (3,). The instance also has CPU tensors `src_pcd` for the rigidly placed vertices, `tgt_pcd` for s0 times cloud and `assign_mat` for confidence. Return `(s, angles, dt, bulk_coeff, local_coeff)`.

| Output | Shape | Allowed values |
|---|---|---|
| s | scalar | Final absolute depth multiplier in [0.5,2] |
| angles | (3,) | Angular correction in radians, each in [−π,π] |
| dt | (3,) | Camera translation correction in mm, each in [−120,120] |
| bulk_coeff | (6,) | Dimensionless coefficients in [−4,4] |
| local_coeff | (16,) | Dimensionless coefficients in [−4,4] |

All outputs must be real numeric scalars or arrays convertible to NumPy float64. The final rotation R is Rx(angles[0]) Ry(angles[1]) Rz(angles[2]) R0 with standard right-handed active rotations. The output camera vertices are

    X = V + bulk @ bulk_coeff + gate[:,None] * (local @ local_coeff)
    P = X @ R.T + (t0 + dt)

The final depth multiplier calibrates the observation. It does not rescale P. Vertex identity and triangle connectivity are fixed.

## Evaluation

A hidden clean acquisition supplies the imposed rigid transform R*, t*, deformed camera vertices P* in mesh order and true multiplier s*. Render P and P* separately at the given intrinsics on the full H × W image. Each pixel takes the closest positive intersection with a triangle, including both sides. Projected barycentric coordinates may be as low as −1e−10 for numerical tolerance. Depth is perspective correct. The binary mask contains exactly the hit pixels. Unproject their depths to obtain camera point sets U and U*. The clean evaluation includes areas covered by tools or missing from the input. It excludes geometry outside the image for rendering only.

For each frame, RMS means the square root of the arithmetic mean of squares. All spatial distances and lengths are Euclidean. Each of the following errors is minimized.

1. **Initial pose** is RMS over all vertices of the distance between R0 Vᵢ + t0 and R* Vᵢ + t*.
2. **Material error** is the 95th percentile of vertex distances between P and P*, including the back surface. Use linear interpolation at zero-based sorted index 0.95(N−1).
3. **Visible error** is the square root of half the sum of two means. One averages squared nearest distances from U to U*, the other from U* to U.
4. **Silhouette loss** is 100 times one minus the Dice coefficient, i.e. 100(1 − 2|A ∩ A*|/(|A|+|A*|)) for rendered masks A and A*.
5. **Strain error** is 100 times RMS over unique undirected mesh edges of (length in P − length in P*) divided by length in V, with the division applied per edge.
6. **Scale error** is 100 |s/s* − 1|.

The suite has 12 groups with three distinct acquisitions each. Pooled and group errors are unweighted arithmetic means of the frame errors. All three columns must hold for every metric, with no rounding before comparison.

| Error | Pooled maximum | Each group mean maximum | Each frame maximum |
|---|---:|---:|---:|
| Initial pose (mm) | 2.85 | 3.85 | 5.3 |
| Material error (mm) | 0.083 | 0.13 | 0.22 |
| Visible error (mm) | 0.05 | 0.11 | 0.176 |
| Silhouette loss (%) | 0.0034 | 0.009 | 0.0165 |
| Strain error (%) | 0.074 | 0.097 | 0.167 |
| Scale error (%) | 0.022 | 0.054 | 0.087 |

Every final mesh must have a nonempty rendered mask, all vertices at Z ≥ 105 mm, every deformed to original edge length ratio in [0.52,1.64], and no degenerate face. For each face the cosine between its normal in P and its normal in V rotated by R must be at least 0.59. Use the same vertex order for both cross products. These are local distortion checks for this phantom benchmark. They establish no clinical safety guarantee.

The reward is 1.0 only if every check passes, otherwise 0.0.
