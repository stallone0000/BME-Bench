# Registration contract

## Execution

Implement the two methods specified below. A single Python worker processes 20 independent synthetic anatomy sequences of six consecutive epochs each. The runner uses a fresh `engine.Sequence()` for each anatomy. At each epoch it calls `engine.estimate(state.frame(raw))`, commits the resulting numeric state and only then receives the next raw acquisition. Past commitments cannot be changed. No future observations, patient IDs, clean geometry or calibration labels are supplied. Only supplied observations from the current sequence may inform the result. In-process state may persist between calls within a sequence. Epoch zero starts a new sequence. Results must be deterministic. Seed any randomness. No training downloads, network, GPU, external services, file-based answers or interaction with the grader are permitted.

The models directory must be a real directory. The runner copies regular `models/*.py` source files to a clean directory. Edit `models/matching.py` and `models/deform.py` and add sibling Python modules as needed. Use package imports. The empty `models/__init__.py`, `models/operators.py` and `engine.py` are fixed and checked byte for byte. Your code runs as an unprivileged user with a read-only source directory, writable temporary storage, two CPU cores and single-threaded numerical libraries by default. Python 3, NumPy, SciPy, PyTorch and Numba are available. Use at most 3 GiB combined working memory including the grader. The memory check sums cgroup anonymous, shared and kernel bytes at roughly 40 ms intervals during worker execution and again after replay. The container allocation is 4096 MiB. The complete batch of 120 frames has a 480 s worker timeout within a 600 s verification timeout. There is no speed score.

A fresh instance of each class is used per frame in a single Python process. Both methods must run for every frame. Treat all inputs as read-only. The runner checks frame keys, array identities, shapes, dtypes and contents across each method call. Only the returned numbers are passed to the independent reconstruction. Invalid outputs, nonfinite values, exceptions, timeouts, missing methods, modifications to fixed components or any missed limit score zero. All limits are inclusive.

## Geometry and observation

The right-handed camera coordinates are x right, y down, z forward. Distances are mm unless indicated. Integer pixel centers start at (0,0) in the upper left. For point (X,Y,Z), the column is fx X/Z + cx and the row is fy Y/Z + cy. There is no lens distortion. A positive entry of the observed depth is axial range in relative units, with a positive multiplier per exposure in mm per unit. A 3D transform uses column convention R x + t. Arrays of row vectors use `x @ R.T + t`.

Both methods receive the same `frame` dictionary. Floating arrays are NumPy float64. Indices are zero-based int64. Let N be the number of vertices, L the number of nonzero depths, M the number of descriptor samples. The graded meshes are closed triangulations with 1,000–1,600 vertices and 2N−4 faces. Images have H = 132 and W = 180. There are 800 samples per acquisition. The tiny smoke fixture only checks interface wiring. Let e be the current epoch, from 0 through 5.

| Key | Shape | Meaning |
|---|---|---|
| V | N × 3 | Preoperative vertex coordinates in the centered CT model frame |
| material | N × 3 | Dimensionless unit directions in the preoperative material coordinate system |
| F | (2N−4) × 3 | Vertex indices per triangle. Faces are two-sided. No consistent winding is promised |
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
| pressure | scalar float64 | Dimensionless signed pressure excursion relative to preload |
| line | H int64 | Exposure time τ of each row, alternating −1 and +1 in either order |
| retention | (22,) | Fixed per-mode decay factors in [0.35,0.76] |
| memory | (22,) | Entering mechanical state from your committed commands |
| past_load | e × 2 | All earlier loads, oldest first |
| past_coeff | e × 22 | All earlier submitted coefficients, broad then local, oldest first |

Each view is partial, with arbitrary roll, possible clipping, tool occlusion and missing samples. Intrinsics, CT geometry, material directions, source descriptors, response fields, gate and retention remain fixed within a sequence. Pose, load, deformation, scale, sensor bias and visibility may change abruptly. Each image interleaves two exposures. At each pixel the mask marks first hits at its row time outside occluders before range dropout. The registration target is the unobserved midpoint τ = 0. The cloud and target retain their measured row times and relative depths. Each exposure contributes at least 1,600 positive depths and exactly 400 descriptor samples. The following acquisition guarantees impose no additional return values.

### Mechanics and visibility

Let B be the concatenation along the last axis of `bulk` and `gate[:,None,None] * local`. The 22 instantaneous coefficients c are ordered with the six broad modes first. With retention a and entering memory h, the effective coefficients and next memory are

    d = c + 0.65 h
    h_next = a * h + (1 − a) * c

Products here are componentwise. Memory starts at zero. The truth and your submission use separate histories. The true camera vertices are

    X* = V + B @ d* + E
    P* = X* @ R*.T + t*

R* is a proper rotation. In each coordinate j the unresolved tissue displacement is Eᵢⱼ = 0.055 sin(6 materialᵢⱼ + φⱼ) mm, with unknown phases shared across vertices within one epoch. The submission has no separate channel for E. It does not enter memory. The same phases apply to both exposures and the midpoint.

The first 16 entries of c* form the vector f with components in [−1.1,1.1]. Write y for the final six entries. A three-component latent rate w describes intra-acquisition changes of the first three broad coefficients, with |wⱼ| ≤ 0.50. A three-component tissue relaxation state z starts at zero. In zero-based, half-open slice notation the dimensionless response law is

    u = concatenate([load, [pressure]]) + 0.56 w + 0.92 z + 0.24 tanh(f[0:3])
    y + 0.24 y³ = G @ u + 0.42 tanh(f[3:9] − h*[16:22])
    z_next = 0.74 z + 0.26 w

Powers and tanh are componentwise. G is an unknown 6 × 3 matrix fixed for the anatomy with absolute entries at most 0.70. The law describes truth only. The submitted commands directly determine the submitted shape and memory. The worker does not receive G, z or w. The rate affects the two exposures and the response law, but the memory update uses only midpoint coefficients. Loads have norm at most 1.25 and pressure has magnitude at most 1. The first two loads have unit norm and the absolute determinant of the matrix of their rows is at least 0.94. The 3 × 3 matrix with rows u at epochs 0, 1 and 2 has smallest singular value at least 0.58.

The last six response fields vanish where material x ≥ −0.42. The first three epochs expose the bed. At epochs 3 through 5 no unoccluded first-hit triangle in either exposure has a nonzero response in any of those fields. The bed remains part of every midpoint evaluation.

A traveling displacement wave is coupled to the mechanical state. The initial phase vector φ has three unknown components in radians. Let Lₑ be the two-component load at epoch e and let L₋₁ be zero. An unknown real 3 × 2 matrix Q is constant within each sequence and has orthonormal columns. It maps changes in the two loading directions to phase shifts. The true phase at the next epoch is

    φ_next = φ + 4.25 Q @ (Lₑ − Lₑ₋₁) + 2.1 + 0.55 concatenate([load, [pressure]]) + 0.60 w + 0.35 tanh(y[0:3])

The scalar 2.1 is added to every component. Apart from the explicitly lagged load all inputs on the right are current. For each of the first two unit loads L, every vector 4.25 Q @ L + 2π k for a nonzero integer triple k has Euclidean norm differing from 4.25 by at least 0.60 radians. Phases differing by integer multiples of 2π are equivalent. The constants are dimensionless except for the resulting angle in radians. The evolution uses the true bed response even after occlusion. There is no phase reset within a sequence.

For material x ≥ −0.42, columns 10+j and 13+j of B equal 0.05 sin(6 materialᵢⱼ) and 0.05 cos(6 materialᵢⱼ) mm respectively along the positive j axis, zero in other components, for j = 0,1,2. At smaller x these modes include additional tissue motion. At epochs 3–5 every unoccluded first-hit triangle has all vertices at material x ≥ −0.42. Thus a single covered view cannot distinguish a change of phase from a change in these six coefficients. The previously exposed geometry and phase dynamics are part of the measurement model.

### Exposure geometry

At row time τ, the visible surface and all associated sample locations are determined by

    Rτ = Exp(τ ω) R*
    Xτ = X* + τ bulk[:,:,:3] @ w
    Pτ = Xτ @ Rτ.T + t* + τ v
    sτ = s* exp(τ γ)

Exp is the right-handed rotation given by a rotation vector in radians. The unknowns obey ‖ω‖ ≤ 0.022, ‖v‖ ≤ 1.75 mm, |γ| ≤ 0.020, and 0.7 ≤ s* ≤ 1.4 mm per unit. These quantities, w and the midpoint transform may change at every epoch. The sensor response, depth and descriptor equations below apply separately in each exposure. First hits are obtained by rendering Pτ with K at integer pixel centers. All scores and returned transforms refer to the midpoint.

### Measurement uncertainty

At pixel (column,row), define u = (column − cx)/90 and v = (row − cy)/66. The four calibrated sensor response functions are

    b = [u + 0.18 sin(12u), v + 0.18 sin(11v),
         uv + 0.12 cos(9(u−v)), u² + v² + 0.16 sin(10(u+v))]

For every positive observed depth D, with first-hit axial depth Zτ in mm,

    sτ D = Zτ + b @ β + ε + spike

Each component of the unknown exposure-specific β is in [−0.85,0.85] mm. The independent zero-mean Gaussian range perturbations ε have standard deviation at most 0.019 mm. Among non-spikes the realized absolute mean is at most 0.002 mm and maximum magnitude at most 0.15 mm. At most 20% of positive depths receive extra independent spikes of magnitude up to 18 mm. Backprojection in the adapter uses D directly.

Source descriptors are independent normalized isotropic Gaussian vectors. For a reliable sample the clean descriptor is the normalized blend of the three source descriptors with the first hit's 3D barycentric weights. Decoys substitute a randomly chosen source vector. Both receive independent isotropic Gaussian perturbations with component standard deviation at most 0.025 before renormalization. At least 150 samples per exposure are reliable and spike-free together. Membership, clean hits and clean descriptors are latent. Noise is stochastic in the acquisition model and fixed for scoring. It cannot be chosen to compensate for a different pose or deformation.

### Metric reference

Separately for each exposure, for the m jointly reliable and spike-free samples, evaluate vertex fields at clean first hits by 3D barycentric interpolation. Stack triples in sample order. Let U denote the m clean camera hits in mm.

* D contains the active columns of B (all 22 for e < 3, first 16 otherwise), three unit translations, and four sensor fields. At epochs 0–2 D also includes the six unit-amplitude sine and cosine fields of 6 materialᵢⱼ along the corresponding axis j. Sensor field k is bₖ times the row vector (Uᵢ/Uᵢ,z) @ Rτ at each hit. The Euclidean distance of interpolated V from the column space of D divided by √m is at least 1.5 mm.
* Append to D the nine fields given by each coordinate of (U − mean(U))/50 along each axis. With distances expressed numerically in mm, the resulting matrix divided by √m has smallest singular value at least 0.0005.

Center U by the arithmetic mean of its m rows. These bounds apply before measurement noise. They exclude a free dilation or a linear dependence among the listed fields at those hits. At epochs 3–5 the phase fields are already in the active span. The bounds do not guarantee uniqueness of nonlinear registration with unknown correspondences.

## Returned state

`Matching.forward(self, frame)` must return `(s0, index, weight)`. Each of the M samples nominates one source vertex. `index` is an integer vector of length M in [0,N−1]. `weight` has shape (M,), entries in [0,1], sum at least 1, and positive support on at least 12 distinct nominated vertices. Zero weights still require valid indices. Nominations are your choice, including in case of tied confidence. The scalar s0 must be in [0.5,2].

The fixed implementation determines the rotation in case of nonunique minimizers. The fixed pose operator returns the proper rotation R0 and translation t0 minimizing the weighted sum of squared distances from transformed V[index] to s0 times target. The largest to smallest singular value ratio of the weighted centered cross covariance must be finite and at most 100000. The initial rigid placement is scored directly. Confidence equals the product of row and column softmaxes of (src @ dst.T) / 0.065.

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

The final depth multiplier calibrates the observation. It does not rescale P. Vertex identity and triangle connectivity are fixed. The adapter concatenates the returned entries in the stated order, flattening in row-major order to 1,630 little-endian float64 numbers. The process must exit normally after the last reply.

## Evaluation

The verifier independently replays the returned values in sequence order using the fixed operators, including every memory update. All comparisons use unrounded float64 values. The complete clean view includes tool-covered and dropped pixels. Rendering clips triangle bounding boxes to the sensor, admits projected barycentric weights down to −1e−10 and takes the closest positive two-sided intersection at each pixel center. For projected weights λᵢ and triangle vertex depths zᵢ, depth is 1 / Σ(λᵢ/zᵢ) and the 3D interpolation weights are (λᵢ/zᵢ) times that depth. The same rasterization conventions apply to both exposures, with no padding or interpolation across rows. The clean reference uses P* and the submitted render uses P. Depth ties select the earliest face in F. Projected bounding boxes are expanded by 1e−7 pixel before integer clipping. Projected faces of zero area contribute no hits.

### Hard barriers at every epoch

All supplied preoperative faces have nonzero T(V). Every submitted final mesh must yield at least one rendered hit, have all vertices at Z ≥ 105 mm and have no degenerate faces. Every unique undirected edge must have a length ratio P to V in [0.52,1.64]. For each triangle, use the same order for both cross products. The cosine between its normal in P and its normal in V rotated by R must be at least 0.59.

For a face (i,j,k) and vertex array Y, let T(Y) be the determinant with rows Yᵢ − mean(Y), Yⱼ − mean(Y), Yₖ − mean(Y), using the arithmetic mean over all vertices. Every face must satisfy 0.32 ≤ T(P)/T(V) ≤ 2.1. This is the signed volume ratio for the corresponding centroid-based tetrahedron. The transition from the preceding committed object-space X to the current X must also preserve signed volumes. Use V as the preceding X at epoch zero. For each face let a,b,c be the preceding centered rows and d,e,f the current centered rows in the same order. Write [a,b,c] for the determinant of the three rows. Divide each of the following four values by T(V) for this face. Every quotient must be in [0.32,2.1].

    [a,b,c]
    ([d,b,c] + [a,e,c] + [a,b,f]) / 3
    ([a,e,f] + [d,b,f] + [d,e,c]) / 3
    [d,e,f]

These are the cubic Bernstein coefficients for linear interpolation in object space. The bounds apply to the coefficients themselves and ensure a positive signed volume throughout the transition. Reference midpoint meshes satisfy all these barriers. Exposure meshes satisfy the single-mesh barriers. These local tests on synthetic anatomy do not establish clinical safety.

### Accuracy

Use Euclidean norms and RMS(x) = √mean(x²). Compute all six errors separately for each epoch.

1. **Initial placement** is RMS over vertices of ‖R0 Vᵢ + t0 − P*ᵢ‖. This measures rigid placement against the deformed target.
2. **Material** is the 95th percentile of ‖Pᵢ − P*ᵢ‖ over all vertices. Use linear interpolation at zero-based sorted index 0.95(N−1).
3. **Bed** is RMS of ‖Pᵢ − P*ᵢ‖ over all vertices with material x < −0.50, including during occlusion.
4. **Calibrated lift** uses each pixel hit in the full clean reference. At its clean triangle and 3D interpolation weights interpolate P to Q and P* to Q*. The error is RMS over those pixels of ‖Q − (s/s*) Q*‖. This uses matching material locations even when the predicted front triangle differs.
5. **Strain** is 100 times RMS over unique undirected edges of (length in P − length in P*) / length in V, with the division applied per edge.
6. **Increment** uses the centered object-space error A = (X − mean(X)) − (X* − mean(X*)). It is RMS over vertices of ‖Aᵢ − Apreviousᵢ‖. Use zero for Aprevious at epoch zero and the preceding epoch's A thereafter.

The synthetic motion range is bounded. For the initial placement error, the minimum over all proper rigid motions at each epoch averages at most 0.52 mm pooled, 0.56 mm in each regime and 0.59 mm in each sequence. This describes the deformation of the reference mesh independently of any submitted estimates.

For the reference commands c* with true history, scale and pose, omitting only E, the strain means are at most 0.265%, 0.272% and 0.278% and the increment means are at most 0.095, 0.102 and 0.111 mm in pooled, regime and patient order. These are acquisition guarantees only.

The ten hidden regimes each contain two distinct patient sequences. For each metric, all three ceilings below must hold. Use unweighted arithmetic means over the 120 epochs, the 12 epochs in each regime and the six epochs in each patient sequence respectively. Thus the worst patient in every regime must meet the last column.

| Error | Pooled maximum | Each regime maximum | Each patient maximum |
|---|---:|---:|---:|
| Initial placement (mm) | 0.63 | 0.68 | 0.71 |
| Material (mm) | 0.11 | 0.112 | 0.114 |
| Bed (mm) | 0.085 | 0.0865 | 0.088 |
| Calibrated lift (mm) | 0.0825 | 0.0835 | 0.085 |
| Strain (%) | 0.325 | 0.333 | 0.34 |
| Increment (mm) | 0.113 | 0.122 | 0.132 |

The reward is 1.0 only if every execution, state, geometry and accuracy requirement passes, otherwise 0.0.
