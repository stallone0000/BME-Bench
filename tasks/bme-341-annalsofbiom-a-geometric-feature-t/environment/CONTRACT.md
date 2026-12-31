# Two-phase atrial surface reconstruction

## Submission boundary

Work in `/workspace/surface_mesh_analysis/registration.py`. Replace the two hooks, putting all helper code and imports **after** the first literal `def initialize(`. Everything preceding those bytes must remain byte-for-byte intact, including blank lines. Keep the supplied shell module unchanged. The evaluator verifies both, executes the submitted registration source as a Python module, and calls the two hooks in order once per case. It runs the fixed acquisition engine separately between calls and scores from the returned arrays. Other workspace files, programs and precomputed outputs are ignored. The supplied `pipeline.py` illustrates the call interface.

Use installed CPU Python libraries, including NumPy and SciPy. Code must be self-contained, deterministic and independent between cases. Inputs are read-only by contract. No external files, subprocesses, network, test access, introspection of the caller or communication between cases. Use ordinary Python objects for state. There is one persistent isolated Python worker with one BLAS thread, no interactive I/O and no GPU. The whole check has a 570 s execution limit inside a 600 s verifier slot. Keep combined memory below 3 GiB. The smoke check only checks the interface on a tiny surface, outside evaluation sizing.

## Anatomy and acquisition

This is offline inference for a single leaflet over two instants. The reference template has already been fitted to the mid-diastolic (MD) segmentation. The hidden mid-systolic (MS) mesh has identical material indexing. Both are atrial surface graphs in one right-handed, motion-compensated Cartesian frame, in millimetres. The origin is the fixed scanner alignment origin near the center of the MD chart. No recentering is applied to submissions. Positive x runs across the commissures, positive y generally runs from annular margin to free margin, and positive z points atrially. Use absolute coordinates throughout. There is no post-hoc pose, reflection, scale or nearest-point correction. No intervening frames, causal history or time integration are available.

The simulated leaflets span roughly 18–34 mm across. They undergo smooth spatially varying closure, with in-plane contraction or dilation, shear, torsion, broad changes of concavity and local excursions. Typical localized deformation varies over several mesh spacings. A decrease in area is admissible. The projected disk remains unfolded. Matching contour alone cannot resolve tangential material motion.

```python
initial, state = initialize(md, faces, uv, candidates, covariance, ids, anchors)
final = refine(md, faces, uv, candidates, covariance, ids, anchors,
               initial, state, patches, ownership)
```

All arrays are NumPy arrays. Real data are float64, indices int64 and zero-based. Each coordinate triple is ordered x, y, z. Each call concerns the same leaflet and both phases only. There are no missing-value sentinels.

| Input | Shape | Meaning |
|---|---|---|
| md | N × 3 | Reference vertices, treated as exact |
| faces | F × 3 | Ordered vertex triples with positive projected orientation in xy |
| uv | N × 2 | Dimensionless material chart in [0,1]², u across the leaflet, v from annulus (0) to free edge (1) |
| candidates | N × 4 × 3 | Four unordered MS block-match locations for each MD vertex |
| covariance | N × 3 × 3 | Positive definite covariance in mm² of a valid direct match error in the common Cartesian frame |
| ids | L | Distinct reference vertex indices of independently traced landmarks |
| anchors | L × 3 | Noisy absolute MS position of vertex ids[j] in row j |
| patches | N × 48 × 3 | Local segmentation samples acquired around each initial vertex |
| ownership | N × 48 | Dimensionless spatial association of each sample with that vertex, aligned to patches |

Evaluation uses N=273, F=480, L=16. The open disk is a jittered 21 by 13 chart with finite margins. Connectivity in faces is authoritative. No wraparound, reflected boundary, exterior tissue, padding, invisible triangles or automatic boundary constraints. All vertices count, including margins. There is no correspondence implied by ordering within candidates or within a patch.

### What the measurements represent

* At most one candidate per vertex is a direct track. When present, its error is centered Gaussian with the given covariance. Typical standard deviations are 0.1–0.2 mm in resolved directions and 0.3–0.65 mm along the poorly resolved axis. Direct tracks are often absent, especially in spatially correlated dropout regions.
* A secondary correlation peak appears even when the direct track is lost. Its offset from the true MS point is aligned with the local poorly resolved axis, with unknown scan-wide polarity and approximately constant magnitude of order 1 mm. The physical axis direction varies across the sector without abrupt reversals of its xy projection. This peak has roughly 0.15 mm isotropic scatter. Remaining candidates are diffuse mismatches on the millimetre scale. All candidates are absolute measurements. No peak labels or confidences are available.
* Anchor errors have approximately 0.08 mm standard deviation independently per component. These landmarks are observations, not fixed boundary conditions.
* The segmented MS surface is independently resampled across the continuous leaflet with approximately 0.05 mm component noise, localized visibility loss and occasional gross errors. Samples are neither mesh vertices nor material labels. The fixed `Registration.patches` implementation defines acquisition exactly, using a spatial scale equal to the x span of md divided by 21. Samples may occur in multiple patches. Equal coordinates denote the same observation. Each weight is the sample's share assigned to that vertex over all initial vertices before truncation. There is no within-patch renormalization. Patch order is unspecified, including ties. No direct access to the full segmentation or second acquisition.

Both initial and final must be ordinary finite float64 ndarrays of shape (N,3) with each component in [−100,100] mm. Return the estimated absolute MS positions of the corresponding MD vertices. No displacements, new connectivity, confidence masks or strain arrays are accepted. State is passed unchanged from the first call to the second. Only the original initial return is scored for the first stage.

## Physical admissibility

Each case must satisfy all of the following. Write X for md, Y for hidden MS and Z for final.

* The mean vertex Euclidean distance from initial to Y must be at most 0.112 mm.
* For every face (i,j,k), let c(V) = (V[j]−V[i]) × (V[k]−V[i]). Require 0.50 ≤ c(Z)ᶻ / c(X)ᶻ ≤ 1.80. This signed projection condition is separate from actual surface area change.
* Projected boundary segments without a common vertex must not intersect, including touching or collinear overlap. A boundary edge is an unordered pair incident to exactly one face. The test uses inclusive xy bounding-box overlap and opposite-or-zero signed sides of the supporting line in both directions. No tolerance is added.

## Error definitions

Define the following surface quantities for V equal to Y or Z. A face has tangents vertex i minus vertex k and vertex j minus vertex k. Its basis B(V) has those two columns followed by the unit oriented face normal. The element areal strain is ||c(V)|| / ||c(X)|| − 1. The element Green–Lagrange tensor is (DᵀD − I)/2 with D = B(V) B(X)⁻¹. All norms here are Euclidean.

For each vertex, A(V) and E(V) are the unweighted arithmetic means of incident element areal strains and tensors respectively. The reference nodal tangent plane is perpendicular to the dominant eigenvector of the sum of incident reference unit-normal outer products weighted by reference face area. P(V) is the **larger in-plane** eigenvalue of E(V) restricted to that plane, with no clipping at zero. The supplied shell module defines floating point evaluation. These strain values are dimensionless fractions. Define n(Y) at a vertex as the unit vector along the sum of incident c(Y).

Each row below specifies an arithmetic mean over the indicated vertices of a single case. H comprises the first ceil(0.20 N) vertices sorted by decreasing P(Y), ties broken by increasing vertex index. The hot-region score uses this same hidden subset for both surfaces.

| Axis | Case error | Pooled maximum | Maximum in each regime |
|---|---|---:|---:|
| Material motion (mm) | mean norm(Z−Y) | 0.0590 | 0.0640 |
| Surface normal (mm) | mean abs((Z−Y) · n(Y)) | 0.0148 | 0.0166 |
| Areal strain | mean abs(A(Z)−A(Y)) | 0.0195 | 0.02425 |
| First principal strain | mean abs(P(Z)−P(Y)) | 0.0155 | 0.02075 |
| High-tension principal strain | mean over H of abs(P(Z)−P(Y)) | 0.0231 | 0.0330 |

There are 12 hidden regimes with 10 independently generated leaflets each. A regime score is the mean of its ten case scores. The pooled score is the mean of the twelve regime scores. All bounds are inclusive, tested before rounding, with no omitted cases or extra weighting. Reward is 1.0 only for valid execution, every physical check, all five pooled limits and all five limits in every regime. Any failure gives 0.0.
