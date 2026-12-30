# Registration contract

## Execution

Implement the two methods specified below. A single Python worker processes 18 independent synthetic anatomy sequences of five consecutive epochs each. The runner uses a fresh `engine.Sequence()` for each anatomy. At each epoch it calls `engine.estimate(state.frame(raw))`, commits the resulting numeric state and only then receives the next raw acquisition. Past commitments cannot be changed. No future observations, patient IDs, clean geometry or calibration labels are supplied. Use only the current sequence and the supplied inputs. Results must be deterministic. Seed any randomness. No training downloads, network, GPU, external services, file-based answers or interaction with the grader are permitted.

The runner copies regular `models/*.py` source files to a clean directory. Edit `models/matching.py` and `models/deform.py` and add sibling Python modules as needed. Use package imports. The empty `models/__init__.py`, `models/operators.py` and `engine.py` are fixed and checked byte for byte. Your code runs as an unprivileged user with a read-only source directory, writable temporary storage, two CPU cores and single-threaded numerical libraries by default. Python 3, NumPy, SciPy, PyTorch and Numba are available. Use at most 3 GiB combined working memory including the grader. The memory check sums cgroup anonymous, shared and kernel bytes at roughly 40 ms intervals during worker execution and again after replay. The container allocation is 4096 MiB. The complete batch of 90 frames has a 480 s worker timeout within a 600 s verification timeout. There is no speed score.

A fresh instance of each class is used per frame in a single Python process. Both methods must run for every frame. Treat all inputs as read-only. The runner checks the frame keys and array contents across each method call. Only the returned numbers are passed to the independent reconstruction. Invalid outputs, nonfinite values, exceptions, timeouts, missing methods, modifications to fixed components or any missed limit score zero. All limits are inclusive.

## Geometry and observation

The right-handed camera coordinates are x right, y down, z forward. Distances are mm unless indicated. Integer pixel centers start at (0,0) in the upper left. For point (X,Y,Z), the column is fx X/Z + cx and the row is fy Y/Z + cy. There is no lens distortion. A positive entry of the observed depth is axial range in relative units, with one unknown positive multiplier in mm per unit. A 3D transform uses column convention R x + t. Arrays of row vectors use `x @ R.T + t`.

Both methods receive the same `frame` dictionary. Floating arrays are NumPy float64. Indices are zero-based int64. Let N be the number of vertices, L the number of nonzero depths, M the number of descriptor samples. The graded meshes are closed triangulations with 1,000–1,600 vertices and 2N−4 faces. Images have H = 132 and W = 180. There are 800 samples per acquisition. The tiny smoke fixture only checks interface wiring. Let e be the current epoch, from 0 through 4.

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
| epoch | scalar int64 | Index e in the current sequence |
| load | (2,) | Measured dimensionless load vector at e |
| retention | (22,) | Fixed per-mode decay factors in [0.35,0.76] |
| memory | (22,) | Entering mechanical state from your committed commands |
| past_load | e × 2 | All earlier loads, oldest first |
| past_coeff | e × 22 | All earlier submitted coefficients, broad then local, oldest first |

Each view is partial, with arbitrary roll, possible clipping, tool occlusion and missing samples. Intrinsics, CT geometry, material directions, source descriptors, response fields, gate and retention remain fixed within a sequence. Pose, load, deformation, scale, sensor bias and visibility may change abruptly. The mask marks first hits outside occluders before range dropout. The following acquisition guarantees impose no additional return values.

### Mechanics and visibility

Let B be the concatenation along the last axis of `bulk` and `gate[:,None,None] * local`. The 22 instantaneous coefficients c are ordered with the six broad modes first. With retention a and entering memory h, the effective coefficients and next memory are

    d = c + 0.65 h
    h_next = a * h + (1 − a) * c

Products here are componentwise. Memory starts at zero. The truth and your submission use separate histories. The true camera vertices are

    X* = V + B @ d* + E
    P* = X* @ R*.T + t*

R* is a proper rotation. In each coordinate j the unresolved tissue displacement is Eᵢⱼ = 0.055 sin(6 materialᵢⱼ + φⱼ) mm, with unknown phases shared across vertices within one epoch. E is outside the returned motion basis and does not enter memory.

The first 16 entries of c* lie in [−1.1,1.1]. The last six equal G @ load for one unknown 6 × 2 compliance matrix G fixed within the sequence, with entries in [−1.05,1.05]. The first two loads have unit norm and the absolute determinant of the matrix of their rows is at least 0.94. Subsequent loads have norm at most 1.25. The last six response fields vanish at vertices with material x ≥ −0.42. The first two epochs expose these modes. At epochs 2 through 4 no unoccluded first-hit triangle has a nonzero response in those six fields. The response still affects the whole-mesh evaluation.

### Measurement uncertainty

At pixel (column,row), define u = (column − cx)/90 and v = (row − cy)/66. The four calibrated sensor response functions are

    b = [u + 0.18 sin(12u), v + 0.18 sin(11v),
         uv + 0.12 cos(9(u−v)), u² + v² + 0.16 sin(10(u+v))]

For every positive observed depth D, with first-hit axial depth Z* in mm,

    s* D = Z* + b @ β + ε + spike

The unknown multiplier s* is in [0.7,1.4] mm per unit. Each component of the unknown per-frame β is in [−0.85,0.85] mm. The independent zero-mean Gaussian range perturbations ε have standard deviation at most 0.019 mm. Among non-spikes the realized absolute mean is at most 0.002 mm and maximum magnitude at most 0.15 mm. At most 20% of positive depths receive extra independent spikes of magnitude up to 18 mm. Backprojection in the adapter uses D directly.

Source descriptors are independent normalized isotropic Gaussian vectors. For a reliable sample the clean descriptor is the normalized blend of the three source descriptors with the first hit's 3D barycentric weights. Decoys substitute an unrelated source vector. Both receive independent isotropic Gaussian perturbations with component standard deviation at most 0.025 before renormalization. At least 300 samples per frame are reliable and spike-free together. Membership, clean hits and clean descriptors are latent. Noise is stochastic in the acquisition model and fixed for scoring. It cannot be chosen to compensate for a different pose or deformation.

### Metric reference

For the m jointly reliable samples, evaluate vertex fields at clean first hits by 3D barycentric interpolation. Stack triples in sample order. Let U denote the m clean camera hits in mm.

* D contains the active columns of B (all 22 for e < 2, first 16 otherwise), the six unit-amplitude sine and cosine fields of 6 materialᵢⱼ along the corresponding axis j, three unit translations, and four sensor fields. Sensor field k is bₖ times the row vector (Uᵢ/Uᵢ,z) @ R* at each hit. The Euclidean distance of interpolated V from the column space of D divided by √m is at least 1.5 mm.
* Append to D the nine fields given by each coordinate of (U − mean(U))/50 along each axis. With distances expressed numerically in mm, the resulting matrix divided by √m has smallest singular value at least 0.0005.

These bounds apply before measurement noise. They exclude a free dilation or an unobservable combination of active modes.

## Returned state

`Matching.forward(self, frame)` must return `(s0, index, weight)`. Each of the M samples nominates one source vertex. `index` is an integer vector of length M in [0,N−1]. `weight` has shape (M,), entries in [0,1], sum at least 1, and positive support on at least 12 distinct nominated vertices. Zero weights still require valid indices. The scalar s0 must be in [0.5,2].

The fixed pose operator returns the proper rotation R0 and translation t0 minimizing the weighted sum of squared distances from transformed V[index] to s0 times target. The largest to smallest singular value ratio of the weighted centered cross covariance must be finite and at most 100000. The initial rigid placement is scored directly. Confidence equals the product of row and column softmaxes of (src @ dst.T) / 0.065.

`Deformation.register(self, frame, initial)` receives the tuple `initial = (s0, R0, t0)` with shapes scalar, (3,3), (3,). The instance also has CPU tensors `src_pcd` for the rigidly placed vertices, `tgt_pcd` for s0 times cloud and `assign_mat` for confidence. Return `(s, angles, dt, bulk_coeff, local_coeff)`.

| Output | Shape | Allowed values |
|---|---|---|
| s | scalar | Final absolute depth multiplier in [0.5,2] |
| angles | (3,) | Angular correction in radians, each in [−π,π] |
| dt | (3,) | Camera translation correction in mm, each in [−120,120] |
| bulk_coeff | (6,) | Dimensionless coefficients in [−4,4] |
| local_coeff | (16,) | Dimensionless coefficients in [−4,4] |

All outputs must be real numeric scalars or arrays convertible to NumPy float64. The final rotation R is Rx(angles[0]) Ry(angles[1]) Rz(angles[2]) R0 with standard right-handed active rotations. The output camera vertices are

    c = concatenate([bulk_coeff, local_coeff])
    X = V + B @ (c + 0.65 memory)
    P = X @ R.T + (t0 + dt)

The final depth multiplier calibrates the observation. It does not rescale P. Vertex identity and triangle connectivity are fixed.

## Evaluation

The verifier independently replays the returned values in sequence order using the fixed operators, including every memory update. All comparisons use unrounded float64 values. The complete clean view includes tool-covered and dropped pixels. Rendering clips triangle bounding boxes to the sensor, admits projected barycentric weights down to −1e−10 and takes the closest positive two-sided intersection at each pixel center. For projected weights λᵢ and triangle vertex depths zᵢ, depth is 1 / Σ(λᵢ/zᵢ) and the 3D interpolation weights are (λᵢ/zᵢ) times that depth. The clean reference uses P* and the submitted render uses P.

### Hard barriers at every epoch

Every submitted final mesh must yield at least one rendered hit, have all vertices at Z ≥ 105 mm and have no degenerate faces. Every unique undirected edge must have a length ratio P to V in [0.52,1.64]. For each triangle, use the same order for both cross products. The cosine between its normal in P and its normal in V rotated by R must be at least 0.59.

For a face (i,j,k) and vertex array Y, let T(Y) be the determinant with rows Yᵢ − mean(Y), Yⱼ − mean(Y), Yₖ − mean(Y), using the arithmetic mean over all vertices. Every face must satisfy 0.32 ≤ T(P)/T(V) ≤ 2.1. This is the signed volume ratio for the corresponding centroid-based tetrahedron. Reference meshes satisfy these same geometric barriers. These local tests on synthetic anatomy do not establish clinical safety.

### Accuracy

Use Euclidean norms and RMS(x) = √mean(x²). Compute all six errors separately for each epoch.

1. **Initial placement** is RMS over vertices of ‖R0 Vᵢ + t0 − P*ᵢ‖. This measures rigid placement against the deformed target.
2. **Material** is the 95th percentile of ‖Pᵢ − P*ᵢ‖ over all vertices. Use linear interpolation at zero-based sorted index 0.95(N−1).
3. **Bed** is RMS of ‖Pᵢ − P*ᵢ‖ over all vertices with material x < −0.50, including during occlusion.
4. **Calibrated lift** uses each pixel hit in the full clean reference. At its clean triangle and 3D interpolation weights interpolate P to Q and P* to Q*. The error is RMS over those pixels of ‖Q − (s/s*) Q*‖. This uses matching material locations even when the predicted front triangle differs.
5. **Strain** is 100 times RMS over unique undirected edges of (length in P − length in P*) / length in V, with the division applied per edge.
6. **Increment** uses the centered object-space error A = (X − mean(X)) − (X* − mean(X*)). It is RMS over vertices of ‖Aᵢ − Apreviousᵢ‖. Use zero for Aprevious at epoch zero and the preceding epoch's A thereafter.

The six hidden regimes each contain three distinct patient sequences. For each metric, all three ceilings below must hold. Use unweighted arithmetic means over the 90 epochs, the 15 epochs in each regime and the five epochs in each patient sequence respectively. Thus the worst patient in every regime must meet the last column.

| Error | Pooled maximum | Each regime maximum | Each patient maximum |
|---|---:|---:|---:|
| Initial placement (mm) | 1.970 | 2.090 | 2.335 |
| Material (mm) | 0.115 | 0.119 | 0.127 |
| Bed (mm) | 0.086 | 0.090 | 0.095 |
| Calibrated lift (mm) | 0.082 | 0.084 | 0.086 |
| Strain (%) | 0.398 | 0.410 | 0.425 |
| Increment (mm) | 0.110 | 0.116 | 0.125 |

The reward is 1.0 only if every execution, state, geometry and accuracy requirement passes, otherwise 0.0.
