# Local arterial reconstruction

## Data and geometry

Each case is one static, synthetic three-dimensional arterial tree. There is one proximal seed. The goal is the complete arterial lumen, including the portion proximal to the seed. Background, surrounding tissue and other vessels are negative. Both observations refer to the same geometry and grid. Channel 0 is early arterial phase, channel 1 delayed phase. This order never changes. There is no inter-frame motion, time interpolation or temporal look-ahead constraint.

All arrays have spatial axes **z,y,x**. All points, indices, vectors and spacing triples use **x,y,z**. Integer indices are voxel centres, zero based. Origin is centre (0,0,0), axes orthogonal, direction matrix identity. Physical coordinates are index times spacing, in mm. Out-of-image samples are zero. No wrapping. Metadata supplied to both hooks is a dictionary with the following keys.

| Key | Meaning |
|---|---|
| shape | Global array dimensions in z,y,x, each 64 to 96 |
| spacing | Positive mm per voxel in x,y,z, each 0.7 to 1.2 |
| seed | In-bounds integer index triple, inside the arterial lumen |
| direction | Approximate downstream unit tangent at seed, physical frame |
| radius | Approximate proximal lumen radius in mm, 3 to 6 |
| blur | Nominal Gaussian point spread standard deviations in mm, early then delayed, each 0.5 to 1.3 |
| noise | Nominal dimensionless RMS noise scale relative to unit enhancement before score scaling, 0.07 to 0.15 |
| half | Integer half-width h in voxels, 12 |
| budget | Total crop limit, 30 including seed |

Values above apply to graded cases. The smoke fixture has reduced dimensions and budget. Each acquisition returns float32 scores in [0,1] of shape (2,L,L,L), L = 2h+1. Local spatial index (k,j,i) corresponds to global centre plus (i-h,j-h,k-h). Crops preserve padding, including the original offset. The centre itself must be in bounds.

Both channels estimate contrast-filled lumen with nominal background 0.12 and full enhancement 0.88. Blurring, variable enhancement, correlated noise, streaks, partial volume and crop-dependent edge errors affect these scores. Tissue and noise patterns persist across overlapping views. Local calibration and precision may deteriorate near crop faces. Venous structures can be bright in the delayed phase and faint in the early phase. Narrow arteries may have no fully enhanced voxels. The tree can include narrowing, dilation, curved trunks, oblique branches, close bifurcations and weak distal segments. No reference centreline or branch count is supplied.

## Execution

The installed driver is a fixed copy of `runner.py`. It imports the two modules in /workspace, starts with the seed block and calls your hooks in acquisition order. Implement both hooks in place. Additional helper modules in /workspace are allowed. Preserve the supplied classes, fields, merge and driver interfaces. Run independently for each case, even when the process is reused. Use only the provided observations, deterministic computations and installed packages. Do not inspect verifier data, interact with the driver streams, alter the installed driver, or communicate outside the hooks.

* `tracing_functions.get_next_points(tree, segmentation, patches, meta)` runs after each crop while budget remains. Return None to finish, or (parent, centre, radius). Parent is a zero-based integer index of a previously acquired step. Centre is a new integer xyz triple inside that parent's closed crop and the image. Repeated centres are forbidden. Radius is a positive finite estimate in mm for the new step. Radius does not change the crop dimensions. No accuracy score is applied directly to the estimate. There is no prescribed traversal order or tie resolution among admissible proposals.
* `patches` is the ordered list of (centre, block) pairs. Centres are NumPy index vectors. Treat observations and metadata as read-only. The `VesselTree` instance records one step per acquisition. Each step stores physical 'point', 'old point', 'radius', 'old radius' and unit 'tangent' from parent to child. The seed's old point is one supplied radius upstream along the initial direction. Subsequent steps include 'parent'. The first branch ending at parent is extended, otherwise a new branch begins with parent and child. The potential branch list is available for your state.
* The `Segmentation` object contains `assembly` (running early-channel score), `number_updates` (accumulated weight) and `n_updates` (count), all global arrays. `runner.region` gives global and local spatial slices and xyz low corner. It clips only for assembly. You can add per-case state to the tree or segmentation.
* `assembly.Segmentation.reconstruct(self, tree, patches, meta)` runs once after stopping or exhausting the budget. Return an array convertible to float32, shape (N,L,L,L) for N acquisitions, in acquisition order. Every entry including padding must be finite and in [0,1] after conversion. You may revise all patches using all observations. A standalone file or volume is never read.

## Authoritative merge

The evaluator independently applies the provided `Segmentation.add_segmentation` to corrected blocks in acquisition order. Padded parts are discarded first. The Gaussian grid spans [-1,1] inclusive on each **clipped** axis, equally spaced over the remaining samples. Weight is exp(-2 times the squared grid norm). The running probability is the float32 weighted mean as implemented in assembly.py, initialized to zero and copied directly at first observation. Unseen voxels remain zero. The same convention defines the running early-channel assembly. A probability of exactly 0.5 is foreground. Keep only the face-connected foreground component containing the seed. A missing seed is a hard failure. This component P is the sole model for all measurements.

## Geometric evaluation

The verifier has complete binary arterial truth T. S is the union of side and secondary branch lumens excluding all voxels belonging to the main trunk or its two large continuations. C is a hidden list of in-bounds centreline samples, distributed uniformly in each branch's curve parameter, including the parent vessels. Samples are rounded to the nearest voxel centre (ties to even), retaining multiplicity. Each sample receives equal weight. | | on sets counts voxels. All distances are Euclidean in physical mm between voxel centres.

* **Omission** is |T minus P| / |T|.
* **Spill** is |P minus T| / |T|.
* **Branch omission** is |S minus P| / |S|.
* **Surface error** in mm uses boundary voxel sets B(P) and B(T). A foreground voxel is on the boundary if one or more of its six face neighbours is background, including outside the image. Sum the nearest opposite-boundary distances from each boundary to the other and divide by |B(P)| + |B(T)|. Equal nearest distances give the same contribution.
* **Local volume error** averages abs(nP - nT) / max(nT,1) over C. At each sample nP and nT count foreground voxel centres in the respective masks within a closed ball of radius 2.4 mm centred on the rounded sample. Include distances up to 2.4 + 1e-8 mm for roundoff. No boundary correction or duplicate suppression.

Every case must have at least 95% of C inside P. Every point in B(P) must be within 5.3 mm of B(T). Both include equality. These are hard limits to guard against branch loss and spurious extensions.

There are 12 regimes of eight cases each. First average each error over cases within each regime. The pooled value is the unweighted average of those 12 means. A regime also has its own ceiling adjusted for nominal acquisition quality. Within a regime noise and blur are fixed. For the first four errors only, multiply the last column by D = (noise / 0.105) × (blur[0] / 0.735 mm)^1.5 to get the individual regime ceiling. Equivalently the verifier divides the regime mean by D before comparison. The local volume ceiling is fixed across regimes. All pooled ceilings are also fixed.

| Error | Pooled maximum | Regime maximum before scaling |
|---|---:|---:|
| Omission | 0.034 | 0.0408 |
| Spill | 0.0266 | 0.0294 |
| Branch omission | 0.0498 | 0.0620 |
| Surface error (mm) | 0.0955 | 0.108 |
| Local volume error | 0.049 | 0.0666 |

All limits are inclusive using unrounded scores. Reward is 1 only if the interface, budgets, hard limits and all pooled and regime ceilings hold. Otherwise reward is 0. The complete evaluation runs on two CPU cores with a 600 second timeout. Keep total working memory within 3 GiB. No GPU, network access or external data is required.
