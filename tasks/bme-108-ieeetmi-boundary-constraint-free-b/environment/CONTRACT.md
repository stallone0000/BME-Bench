# Load-dependent volume registration

## Physical setting

Each case represents one prealigned liver phantom. The reference nodes X and all scans use the same right-handed Cartesian frame in mm. There is residual bulk motion. There are no supplied attachments, point identities, internal measurements or prescribed zero displacements. Connectivity remains fixed. All node and frame indices start at zero.

A signed scalar h in [−1,1] records load level. For any node i the predicted location is

    Z_i(h) = X_i + U_i,0 + h U_i,1 .

Column 0 is the central state relative to the reference. Column 1 is half the displacement change between the extremes. The two load fields have the same convention. Each consists of equivalent nodal forces on the capsule, in mN. Their physical values are unobserved. Tissue is linear, isotropic and nearly incompressible. The supplied stiffness includes translational springs of stiffness tau in mN/mm on each Cartesian component of each surface node. There are no interior springs. Each displacement column must be in static equilibrium with its force column under this stiffness.

Phantoms have asymmetric lobes on the order of 20 cm across. In addition to translation and small rotation, the two states have independent patterns of distributed, spatially smooth contact. Loads can have either sign and act on either side. Each pattern has a nominal direction in the reference frame. Contact extends over several centimetres with a weaker transverse component that varies independently between contact sites. Local contact directions can deviate by tens of degrees from the nominal axis. Smoothness refers to nodal forces before global force and moment balance. Local responses can point well away from the nominal directions. The reference geometry and tissue parameters are known. The location, strength and extent of each contact are unknown.

Six unordered, separately cropped acquisitions span both extremes, with complementary but incomplete coverage. Some regions remain hidden at every level. Each acquisition samples a subset of the displaced triangles nonuniformly. Inlier coordinates have independent isotropic Gaussian noise with known per-coordinate standard deviation sigma. A minority of points are spurious, including groups of spatially related returns. No inlier flags or triangle labels are available. The hidden suite varies geometry, bulk alignment, force distributions, sampling, coverage, noise and contamination. The objective covers the full organ, including unsampled tissue.

## C++ interface

Work in `/workspace`. The only submitted files are `src/ForceModel.cpp`, `src/ForceDrivenRegistration.cpp` and `src/Model.h`. Keep the Makefile and all other engine sources unchanged. Use the supplied C++17 build with Eigen and BLAS. The verifier builds cleanly from source. It ignores external entry points, previously built objects and executables.

The two editable methods belong to `ForceDrivenRegistration` in `src/Engine.h`.

* `void initialize()` in `ForceModel.cpp` is called once after assembly and factorization. The two columns of `force` and `U` start at zero. This method owns model initialization. It may set the initial forces.
* `bool update(int iteration)` in `ForceDrivenRegistration.cpp` receives the current equilibrium solution and correspondences. It owns force estimation. Write the next two columns into `force`. Return true to request another update or false to finish. There are at most 28 calls indexed 0 through 27. The final force is used even on a false return or on call 27.
* `state` is a per-case `std::any` for persistent data. Shared definitions can go in `Model.h`. Only `force` and `state` are writable. The engine computes the final volume displacements and writes both fields. Do not replace the driver, intercept its I/O, print on stdout, use external data, access verifier files or use case-specific answers.

The following members are available in both methods.

| Member | Meaning |
|---|---|
| n, ns, frames | Node count, surface node count, acquisition count. Surface indices are [0,ns). |
| X | n by 3 reference positions. Points matrices have rows (x,y,z). |
| faces, tets | Outward triangle triples and positively oriented tetrahedron quadruples indexing X. |
| modulus, poisson, tau | Young modulus in mN/mm², dimensionless Poisson ratio and surface spring stiffness. |
| axis | Two rows of unit vectors giving the nominal contact directions for columns 0 and 1. |
| phase, sigma, clouds | One h, one noise scale in mm and one m by 3 array of measured points per frame. Counts m may differ. |
| m_K, m_solver | Assembled 3n by 3n sparse stiffness including springs, and its factorization. |
| force, U | 3n by 2 matrices. Row 3i+d refers to component d of node i in x,y,z order. |
| hits | One Hit per measured point in frame-major, then point order, refreshed before each update. Empty during initialization. |

For a Hit, `frame` is the acquisition index and `face` is a row of faces on the current displaced surface at that frame's load level. `weights` are the three barycentric coordinates of the nearest surface point, in face order. `residual` is that surface point **minus** the measurement, in mm. `normal` is the current outward unit face normal. At ties a single incident face is used.

Graded inputs have 200–600 nodes including 100–300 boundary nodes, at most 3500 tetrahedra and 600 boundary triangles, 100–800 samples per acquisition, sigma in [0.15,2] mm, modulus 1, poisson in [0.45,0.49] and tau 0.01. Coordinates have magnitude below 300 mm. The smoke case is deliberately smaller.

## Local execution

Run `make -j1` then `./register < case.txt` for local experiments. Input is whitespace-delimited, in this order.

1. n, ns, tetrahedron count, triangle count, frames, modulus, poisson, tau.
2. Two direction triples, n position triples, all tetrahedra, then all triangles.
3. For each frame, h, sigma, m and m measurement triples.

The fixed output is the force matrix followed by the displacement matrix, each in row order with two values per row. The executable runs once per case, isolated without external files or network resources. Use deterministic computation. Each submitted source must be a regular file of at most 1 MiB. The serial static build has 150 seconds. The per-case process has 30 seconds, 2560 MiB address space and 1 MiB output. The overall verifier timeout is 600 seconds. Build errors, process errors, timeouts and invalid output fail. The single smoke fixture checks only compilation and interface.

## Scoring

All five errors are lower-is-better. Let Y be the hidden deformed node positions. Unless stated otherwise use the three levels h = −1, 0, 1 equally. At each level let e = Z − Y. Vector lengths are Euclidean. Use reference volumes and areas for weighting.

* **Target** is the arithmetic mean error in mm over 256 internal fiducials and all three levels. Each fiducial is embedded in a reference tetrahedron, sampled by volume with interior barycentric coordinates. Its error is the length of e interpolated with those same coordinates.
* **Excursion** is the square root of the mean over all nodes of the squared length of e(+1) − e(−1), in mm.
* **Normal** measures capsule offset in mm. For each triangle take the mean of its three e vectors and dot it with the unit normal of the corresponding true triangle at that level. Take the square root of the area-weighted mean of the squared results over all faces and levels.
* **Strain** is dimensionless. On each tetrahedron G is the spatial gradient of the piecewise affine error with respect to reference coordinates. Take the square root of the volume-weighted mean over elements and levels of the squared Frobenius norm of (G + Gᵀ)/2.
* **Tail** is the 95th percentile in mm of the same 768 individual errors used in Target. Interpolate linearly at zero-based rank 0.95 × 767 in ascending order.

The pooled result is the unweighted mean of the 12 case results in each column. Every entry is an inclusive upper limit.

| Scope | Target | Excursion | Normal | Strain | Tail |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.225 | 0.48 | 0.053 | 0.0084 | 0.50 |
| Each case | 0.29 | 0.58 | 0.083 | 0.012 | 0.65 |

## Hard invariants

Both fields must be finite, with every absolute entry at most 10⁶ in its stated unit. In both columns, every interior load component must have magnitude at most 10⁻⁹ mN. Every component of the independently evaluated equilibrium residual `m_K * U - force` must have magnitude at most 10⁻⁵ mN.

At every acquired load level and at h = 0, each tetrahedron's deformation gradient with respect to X must have determinant in [0.64,1.36] and all singular values in [0.58,1.42]. These simulation limits apply to the reported field. A single violation fails the suite. Reward is 1.0 only if all interface, physical, per-case and pooled checks pass, otherwise 0.0.
