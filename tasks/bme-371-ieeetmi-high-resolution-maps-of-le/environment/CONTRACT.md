# Material motion and deformation of an atrial surface

The input to this stage is a set of directional registration measurements on the wall, already matched to material vertices at the ECG trigger. The pulmonary veins and appendage are excluded. All coordinates and displacements refer to one right-handed scanner frame. No patient data, external training or image files are required.

## Integration

Edit `/workspace/register_to_atlas.py`. Two functions are required. The grader imports `mechanics.compute_strains(case)` in a persistent Python 3 process in /workspace. It checks that `mechanics.py` and `registration_stats.py` remain byte-identical. They perform physical scaling, deformation, triangle geometry, projection into global axes and scalar atlas comparisons. No separate command or output files are used. Additional local modules are allowed. Treat the input arrays and the fixed pipeline as read-only. Use only the current case, with no intersubject state, external I/O, runtime patching or inspection of the evaluator. Results must be deterministic. All phases of this one subject are available together.

1. `reconstruct(case)` returns a real float64 array of shape (20,N,3) containing **displacements in voxels**. Use vertex order as supplied. Positive displacement moves a point in the corresponding positive coordinate direction. Do not return absolute positions or an inverse warp.
2. `calculate_principal_strains_covariant(Gij, gij, basis)` returns the full symmetric in-plane Green strain matrix in each reference face's local **orthonormal** tangent frame, float64 (20,M,2,2). The legacy routine is incomplete. The fixed pipeline computes the principal values.

The grader checks the resulting physical fields. Arrays are ordinary NumPy arrays. Use finite real values throughout. Verification has two CPUs, a 600 second total timeout including input and scoring and a 3 GiB working memory budget. No GPU. The public smoke mesh only exercises array interfaces.

## Clock and coordinate conventions

There are 20 equally spaced phases per heartbeat, t = 0,...,19. Phase 0 is ventricular end diastole, the R-peak and undeformed atrial reference. The phase after 19 is 0. The predecessor of 0 is 19. There is no duplicated endpoint, padding, temporal crop, assumed heart rate or specified interpolation between samples. A frame increment is in mm per phase. Phases near 8 typically mark the end of reservoir filling. Passive emptying follows, with active emptying around phases 16–19. Timing varies by region and subject.

Coordinates have last axis (x,y,z), with +y anterior, +z superior. Integer voxel indices are voxel centers with (0,0,0) at the physical origin. Multiply componentwise by spacing to obtain mm. The mesh is a closed surface with no exterior vertices, ghost cells or volume sampling. Correspondence, connectivity and face order remain fixed across phases. Do not recenter the reference points. Centroid stabilization means the arithmetic mean displacement over vertices is zero separately at every phase.

## Input dictionary

Floating arrays are float64, indices are zero-based integers. Scored cases have 200–264 vertices and M = 2N−4 nondegenerate triangular faces. The smoke mesh is smaller.

| Key | Shape | Meaning |
|---|---|---|
| points | N,3 | Reference voxel positions |
| spacing | 3 | Positive mm per voxel along each axis |
| faces | M,3 | Outward wound triples of vertex indices |
| atlas | 20,N,3 | Aligned population displacement **in mm** from phase zero |
| mean, std | each 20,M | Population mean and positive standard deviation of largest signed in-plane strain on each face, dimensionless |
| group | N | Acquisition slab index, contiguous from 0, at most 8 slabs |
| direction | 20,N,3,3 | Signed unit direction of each track in physical coordinates, indexed by t, vertex i, channel k, component |
| y, sigma | each 20,N,3 | Measured scalar shift in mm and nominal inlier standard deviation in mm |

### What the tracks measure

Let u[t,i] denote true displacement in mm relative to phase zero. For k = 0,1 the ideal scalar observation is the dot product of direction[t,i,k] with u[t,i], plus an unknown scalar offset b[t,group[i]]. The offset has the **same additive sign** across both channels and all vertices of that slab at that phase, regardless of gradient sign. It can change independently each frame. These tracks are missing at phase 0. Channel 2 measures the dot product of its own direction with u[t,i] − u[(t−1) mod 20,i], without the slab offset. This includes the closing interval. No directions should be renormalized for voxel spacing.

Sigma zero means missing, with y set to zero as a placeholder. A zero y with positive sigma is valid. Measurements have approximately Gaussian inlier error, occasional large false matches of either sign and incomplete coverage. Nominal standard deviations describe neither the offset nor false matches. For scale, useful tracks typically have uncertainty of order 0.1–0.3 mm and offsets can be comparable. The two absolute directions often lie near the signed wall normal. Information about tangential motion can be weak. Contiguous regions can lose several phases.

The phantoms represent smooth but spatially heterogeneous material motion over a chamber roughly 4 cm across. The atlas provides the typical time course and anatomy, with stronger anterior than roof excursion. Subject differences include overall filling strength, spatially correlated vector changes, localized attenuation, regional phase shifts on the order of a frame, variation in pre-contraction volume and a separate late contraction component lasting several phases. The latter may change motion direction. The atlas alone cannot identify these deviations. No hidden clinical labels are used.

## Face mechanics and invariants

For face (i,j,k), the ordered edges run from i to j and from i to k. Gij (M,3,3) and gij (20,M,3,3) are reference and current Gram matrices of those **unnormalized physical edges** followed by their unit cross-product normal. The first reference unit axis follows the first edge. The second is perpendicular to it in the face and points toward k. The third completes the right-handed frame. Each row of basis (M,2,2) gives one reference edge's two coordinates in the first two axes.

For any reference tangent vector v, the required matrix E satisfies 2 vᵀ E v = |Fv|² − |v|² in this orthonormal frame. F is the linear map carrying each reference edge to its corresponding current physical edge. There is no through-thickness strain. The fixed pipeline embeds E into the reference scanner frame as a 3×3 tensor S with zero normal component. The major strain p is the larger algebraic eigenvalue in the tangent plane, even in compression. Equal eigenvalues need no directional tie break. Distance D = |p − mean| / max(std, 1e−9). All strain values are fractions, without percent scaling.

All cases must satisfy these checks at every applicable sample including phase 0.

* Physical positions, global strain and distance must be finite and have the pipeline shapes (20,N,3), (20,M,3,3) and (20,M).
* Maximum absolute component of phase-zero displacement ≤ 1e−7 mm. Maximum absolute component of mean displacement at any phase ≤ 1e−6 mm. Every displacement norm ≤ 9 mm.
* Let c₀ and c be reference and current ordered edge cross products. Every projected area ratio (c·c₀)/(c₀·c₀) must lie in [0.35, 2.3]. This is a local orientation and collapse check.
* Each component of S and each D must agree within absolute 1e−6 with independent recomputation from the returned geometry. Scores use these recomputed fields.

## Binary evaluation

A star denotes phantom truth. For one subject let e = u − u* in mm. RMS below means square root of the weighted average of squared values, dividing by sum of weights over all included samples. Use Euclidean norms for vectors and Frobenius norms for tensors. Vertex samples have unit weight. Each face sample has its undeformed area as weight. Exclude phase 0 except for the increment metric. No spatial interpolation, clipping, phase realignment or composite weighting is applied.

| Error | Subject statistic | Pooled ceiling | Every regime ceiling |
|---|---|---:|---:|
| Motion | RMS of ‖e[t,i]‖ in mm | 0.067 | 0.077 |
| Increment | RMS of ‖e[t,i] − e[(t−1) mod 20,i]‖ over all 20 intervals in mm | 0.0263 | 0.0300 |
| Tensor | RMS of ‖S − S*‖ | 0.00987 | 0.0113 |
| Focal strain | RMS of p − p* restricted to high-deviation samples | 0.0072 | 0.009 |
| Atlas | RMS of D − D* | 0.167 | 0.192 |

High-deviation samples have D* at least the unweighted 90th percentile of all 19M nonreference face samples in that subject. Sort ascending, use zero-based rank 0.9(19M−1) with linear interpolation between adjacent ranks and include all ties. Average the subject statistics arithmetically across 20 subjects per regime. The pool is the arithmetic mean of the 12 regime vectors. Compare unrounded values with inclusive ceilings. Reward is 1 only if all five pooled and all 60 regime comparisons pass and every physical and interface check succeeds. Otherwise reward is 0.
