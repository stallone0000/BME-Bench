# Cine reconstruction contract

Recover a biventricular surface through one systolic interval. The input is a registered end-diastolic (ED) mesh, complex motion measurements summarized at material sites, and partial surface observations from a separate short-axis acquisition. Cases are deterministic digital phantoms. They include smooth bulk motion, shortening, torsion, regional differences in timing, delayed focal loss of shortening and a separate sector of circumferential shear that reverses during systole. The measured signals can disagree. The evaluation target is the underlying motion before acquisition artifacts.

## Submission boundary

Edit both `model/networks.py` and `model/mesh_operations.py`. Put all helper code in these two files. Both files must differ from the starters. The verifier stages just these modules, the original `driver.py`, `heart.obj`, `model/__init__.py` and `model/geometry.py`. The last four files are integrity checked. Keep the public call signatures and zero-argument constructors. Only the two hook returns count. Provide deterministic per-case functions using the arguments to each call. No side channels between calls, persisted case state, monkey-patching, verifier access, file or network I/O, case identification or hardcoded answers. All time frames within a call are available together.

The suite runs in one CPU inference process with the image's Python 3 packages, two CPUs and one thread per numerical library by default. Stay within 3 GiB total memory including the grading process. Inference for the entire suite must finish within 500 seconds. The outer verifier timeout is 600 seconds. Timing does not contribute to numerical scores.

## Coordinates and topology

Positions and displacements are row vectors in mm in a right-handed heart frame. Positive z runs from apex toward base, x and y are in-plane. There are eight equally spaced frames numbered 0 through 7. Frame 0 is ED and has zero displacement. The seven array rows on the time axis are frames 1 through 7, ending at end-systole (ES). Every displacement is relative to ED.

The two meshes are closed oriented triangular meshes. Rows retain material identity through time. The dense ED mesh starts with the entire coarse ED vertex array. All floating inputs are NumPy float64. Index and label arrays are signed integers. At either resolution the common arguments are

* `xyz[N,3]`, ED coordinates for this case. Use the supplied coordinates for distances and displacements. The OBJ is in template units.
* `faces[F,3]`, zero-based oriented vertex triples. The coarse mesh has 1,558 points and 3,120 faces. The dense mesh has 6,238 points and 12,480 faces.
* `labels[N]`, material regions. Values 0 and 1 are left and right ventricular endocardium. Values 2 and 3 are left and right epicardium. Value 7 denotes other basal or excluded tissue. All regions count in geometry and tracking metrics.

## Registration and motion scales

Both resolutions share one physical displacement field in the fixed ED frame. **Common cardiac translation belongs to the target.** Scoring applies no alignment or recentering. In each frame the second acquisition defines the in-plane reference. For S = the distinct values in the full dense `slab` array, the unknown two-component shifts h satisfy

    sum(h[t,k] for k in S) / len(S) = (0, 0) mm.

Each occupied ED slab counts once, including negative IDs and slabs with missing data. Vertex counts, labels, coverage and reliability have no effect on this mean. There is no additional global registration offset. This condition applies to the latent shifts before projection and noise. Neither the observed distances nor the cardiac displacements need have zero mean.

For scale, let q = t/7 and s = (1 − cos(πq))/2. Bulk contraction follows s with a smooth left-to-right timing variation of at most 0.14 sin(πq) per 50 mm along x. At full contraction the nominal axis shortenings are 10–16%, the bulk translation components lie within ±2 mm in-plane and 1–5 mm axially, and the torsional displacement is tangential with magnitude at most 0.15 times the in-plane radius per 53 mm of axial distance from z = 0. Regional perturbations have Gaussian spatial profiles with 13 mm standard deviation, centers over 40 mm apart and peak amplitudes below 4 mm. These scales describe the phantom, with no extra output tests.

## Coarse motion

`CineWarper().forward(xyz, faces, labels, phase, quality, basis, period)` returns an array of shape `(7,1558,3)` giving the coarse displacement in heart coordinates.

* `basis[3,3]` is an orthonormal matrix whose rows are the motion encoding axes in heart coordinates. `period[3]` contains positive displacement periods in mm.
* `phase[7,1558,3]` contains principal phase in cycles in [−0.5, 0.5]. For an ideal point measurement of displacement u, component j is congruent modulo one to `dot(u, basis[j]) / period[j]`. The phase represents total motion since ED. Movement by multiple periods is possible.
* `quality[7,1558,3]` is the magnitude of the corresponding complex signal in [0,1]. Zero indicates missing data with meaningless phase. Larger magnitude indicates stronger signal, with no guarantee of correctness.

Real and imaginary channels are sampled from anisotropic volumes onto ED points. The data include spatially smooth background displacement bias that develops during contraction, slice offsets, noise, sporadic phase corruption, partial volume and contiguous signal loss. Component errors need not agree.

* Before encoding, the smooth additive bias at ED location y is `s * (b + y @ A)` in heart coordinates. The vector b has norm 0.36 mm and isotropic direction. The dimensionless entries of A are independent zero-mean Gaussian draws with standard deviation 0.002. Both are fixed through the sequence. Additional grid-plane translations are independent zero-mean Gaussian draws with standard deviation 0.042 mm per component per frame and z plane. There is no other common phase drift.
* Grid pitch is (3.3, 3.3, 6.5) mm. Unit complex signals undergo trilinear interpolation. Periods span 6–12 mm. Independent Gaussian noise on each real and imaginary channel has standard deviation 0.08–0.20 in unit-signal amplitudes. About 2.4% of samples receive random phase and reduced quality. About 4% drop out independently, in addition to a persistent spherical void of radius 10–25 mm.

## Dense refinement

`MeshOperations().refine(xyz, faces, labels, lifted, normal, distance, weight, slab)` returns a **correction** of shape `(7,6238,3)` in heart coordinates. The final displacement is `lifted + correction`.

* `lifted[7,6238,3]` is the coarse return extended by the fixed driver. Original entries are unchanged. Each additional entry is the average of the endpoint displacements of its parent edge. Extra points follow lexicographically sorted unique undirected coarse edges, smaller index first. Their ED coordinates include surface smoothing and can differ from edge midpoints.
* `normal[6238,3]` gives unit ED vertex normals in the orientation of the supplied triangles. They are normalized sums of incident face area vectors.
* `distance[7,6238]` is a local signed surface constraint in mm. Its ideal value is the dot product of that point's true displacement with its supplied ED normal. Positive values indicate movement along that normal, including on the cavity side. This measures one component only.
* `slab[6238]` gives integer short-axis slice identifiers, possibly negative, increasing with z. In a given frame each slice can have a common unknown in-plane registration shift. Its projection on each normal adds to the measurement. These shifts vary over time and are independent of the first acquisition. Distances also contain noise and outliers.
* `weight[7,6238]` is relative reliability in [0,1]. Zero indicates an absent constraint and its stored distance is a placeholder. Higher positive weights indicate lower nominal noise. Entire surface regions may lack coverage.

Slab IDs are `floor(z / 8 mm)`. Before the per-frame centering above, shifts are independent zero-mean Gaussian draws with a common per-coordinate standard deviation in the range 0.25–0.90 mm for a sequence. The signed shift contribution is `dot(normal[i,:2], h[t,slab[i]])`. For positive weights the nominal noise is independent zero-mean Gaussian with standard deviation `0.047 / sqrt(weight)` mm. Positive weights range from 0.35 to 1. About 2.3% of distances have an additional zero-mean Gaussian error of standard deviation 1.6 mm. About 12% drop out independently, in addition to a persistent spherical gap of radius 10–25 mm. Probabilities and Gaussian scales describe draws before masking, with no exact sample quotas.

Both outputs must be finite real floating NumPy arrays. The driver converts to float64. Connectivity, labels, normals and ED coordinates are fixed by the harness. No reindexing or face output is accepted.

## Physical bounds

For **each** predicted resolution at every returned frame, every point must move at most 23.5 mm from ED. For every oriented face (a,b,c) define its vector A at ED as `(b-a) × (c-a)` and B analogously at the displaced positions. Require both

* `dot(A,B) / dot(A,A) >= 0.30`
* `norm(B) / norm(A) <= 1.35`

These are projected orientation and area bounds relative to the matching ED face. They do not certify global absence of self-intersections.

## Binary grade

The hidden suite has 12 equally weighted regimes, one cine sequence each. For each regime, let X be ED positions, U predicted displacements, V true displacements and E = U − V, with the corresponding resolution understood. Norms are Euclidean. RMS of vectors means the square root of the mean squared norm. Unless specified, means and quantiles jointly cover frames 1–7 and every point or unique undirected edge with equal weight. Only the first metric uses the coarse mesh.

| Error | Unit | Mean ceiling | Each regime ceiling |
|---|---|---:|---:|
| Coarse tracking | mm | 0.342 | 0.380 |
| Normal tracking | mm | 0.043 | 0.076 |
| Position tail | mm | 0.171 | 0.267 |
| Edge strain | dimensionless | 0.00405 | 0.00680 |
| Jerk | mm/frame³ | 0.081 | 0.120 |
| Pumping proxy | percentage points | 0.140 | 0.308 |

1. Coarse tracking is RMS(E).
2. Normal tracking is RMS of `dot(E[t,i], normal[i])` over the entire dense surface, including locations with missing observations.
3. Position tail is the 95th percentile of `norm(E[t,i])` using NumPy's linear quantile convention.
4. Edge strain is RMS of `(L(X+U) - L(X+V)) / L(X)` where L is the length of the same edge in the indicated coordinates.
5. Jerk is RMS of `E[t+3] - 3 E[t+2] + 3 E[t+1] - E[t]` for t = 0 through 4 and all vertices, with E[0] = 0.
6. For label k in {0,1} let Hk(Y) be the 3D convex hull volume of all points with label k at positions Y, as in SciPy ConvexHull.volume. The pumping error is the larger of the two values `100 * abs(Hk(X+U[7]) - Hk(X+V[7])) / Hk(X)`, with 7 denoting ES. This proxy measures change in cavity envelope and is specific to this benchmark.

The pooled value is the arithmetic mean of the twelve per-regime numbers for that metric. Every ceiling is inclusive, using unrounded float64 values. Reward is 1 only if all six means, all individual ceilings, all geometry tests and the submission and execution requirements pass. Otherwise reward is 0.
