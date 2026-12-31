# Peak-systolic carotid reconstruction

Each call describes a different synthetic, single-lumen arterial segment at the instant of peak systole. The two acquisitions, stationary tissue references and geometry share a scanner frame and a clock. There is no time axis, interpolation between frames, or history across calls. Treat each case independently. The target is the clean, instantaneous fluid velocity on the supplied point cloud. These are research phantoms. All limits below are benchmark tolerances.

## Submission

In both `main.py` and `transforms/fem.py`, edit only the region below the line `# --- implementation ---`. The grader verifies the preceding bytes including the marker and its newline. Put any helper functions and imports in those regions. Leave the other files intact. The entry point is the provided `main.estimate(data)`. It calls the following two functions in order.

1. `main.background(data)` returns an (N,3) float64 array of additive scanner offsets at all nodes.
2. `transforms.fem.reconstruct(data, corrected)` returns an (N,3) float64 array of physical velocities in scanner coordinates, m/s, including the wall, in input order. The supplied `corrected` is exactly `data.measure - background(data)[:,None,:]`. NaNs persist and nothing is wrapped again. Both functions see the same unmodified data.

All returned arrays must be finite NumPy arrays. The fixed pipeline appends the three diagnostics below. Their values must agree with independent evaluation on the returned velocity to absolute tolerance 1e-8 plus 1e-9 times the absolute independent value per component. Treat inputs as read-only. Do not patch the pipeline, access tests, use external files or processes, write to stdout, or depend on case order. The runner imports the modules in one fresh, unprivileged Python 3 process with /workspace on the import path, bytecode disabled and one BLAS thread. Use the installed packages offline on CPU. Make results deterministic. Budget for all 384 calls together including scoring is 580 seconds inside a 600 second verifier. Keep total memory under 3 GiB. A crash, timeout or interface failure earns zero. Run `python3 -B smoke.py` from /workspace for a small interface check.

## Coordinates and inputs

`data` is a SimpleNamespace. Arrays are float64 except Boolean masks and zero-based int64 indices. Vectors in arrays are rows. A length is in metres, area in square metres, speed in m/s and volume flux in cubic metres per second. Hidden cases have K = 25 parallel cross sections of 84 points each, N = 2100. The smoke fixture is smaller. Node order has no spatial significance.

| Attribute | Shape | Meaning |
|---|---|---|
| pos | N,3 | Cartesian positions relative to an arbitrary scanner origin |
| axes | 3,3 | Orthogonal, right-handed matrix of local basis **columns** in the scanner frame. A row vector v becomes local by v @ axes |
| z | K | Increasing axial coordinates relative to the central plane, uniformly spaced by 0.001. Positive z runs from inlet to outlet |
| section | N | Index k into z and radius |
| radius | K | Physical disk radius at k |
| uv | N,2 | In-plane coordinates relative to that disk's center divided by radius, along the first two local axes |
| slope | N,2 | Derivative with respect to z of local transverse position at fixed uv, including center displacement and radius change. Dimensionless |
| area | N | Positive interior quadrature weights for the plane, summing to π radius[k]² per section. Wall weights are zero |
| flux | scalar | Known forward through-plane inflow Q, constant throughout this rigid segment |
| wall | N | True on lateral wall including both end rims. These nodes have priority over inlet and outlet membership |
| normal | N,3 | Outward unit scanner normal on the lateral wall, zero elsewhere |
| edge_index | 2,13N | Directed edges (evaluation node, neighbor), grouped by increasing evaluation index. Each node has 13 distinct other nodes as neighbors |
| measure | N,2,3 | Two scanner velocity observations per point. Missing vectors are all NaN. Neither channel measures the wall |
| gain | N | Known positive dimensionless attenuation of the fluid signal in both acquisitions |
| sigma | N | Nominal low-range component noise standard deviation |
| venc | scalar | Positive half-period of low-range velocity encoding |
| static_pos, static | M,3 each | Paired scanner positions and unwrapped apparent velocities in stationary tissue outside the vessel |

A point at fixed local disk coordinate a has local transverse position c(z) + radius(z) a where c is the moving center. Its axial position differs from z only by a common origin shift. The target is smooth, approximately incompressible steady flow with a stationary wall. Profiles can be blunt, asymmetric and vary along the vessel. Secondary motion includes circulation and redistribution. No inlet profile or outlet pressure is prescribed. Beyond the end planes there are no samples, ghost nodes, padding or periodic extension. All boundary nodes participate in the graph. Supplied edges settle all distance ties and are authoritative. No neighborhood rebuilding, symmetrization or edge reversal is applied in scoring.

## Acquisition

For clean velocity u at p, the pre-encoding vector is gain times u plus a shared scanner background at p plus noise. Background is a smooth spatial drift of at most second order in Cartesian position, different for each case and scanner component. The static vectors sample that same background with noise and unit gain. Component noise is centered Gaussian for inliers. Its standard deviation is sigma in channel 0 and 2.1 sigma in channel 1. Static inlier noise is spatially uniform and smaller than typical channel 0 noise. Gross errors can affect entire vectors in any source. Coverage is incomplete, including spatially contiguous gaps. No correspondence exists between static and lumen sample indices.

Channel 0 wraps each component **after** additive errors into [-venc, venc) modulo 2 venc. The positive endpoint maps to the negative endpoint. Channel 1 is sparse and unwrapped. Background and reconstructed velocity outputs are unwrapped. The same direction and sign conventions apply to all scanner vectors. Missing values impose no direct measurement constraint.

## Physical checks and errors

For every individual reconstruction require maximum Euclidean speed ≤ 2.5, maximum wall speed ≤ 1e-9, and for **each** section k including both ends

    abs(sum_i area_i * (u_i @ axes)[2] / Q - 1) <= 1e-5

where the sum covers that section. There is no restriction on the sign of an individual axial component.

Use Euclidean norms for vectors and Frobenius norms for whole arrays. For field f and an edge from i to j, let h = pos[j] − pos[i], l = max(norm(h), 1e-16). Each edge mean below is an unweighted mean over the 13 edges from i. Outer products and matrix-vector products use column notation.

    J_i(f) = mean_j (f_j − f_i) hᵀ / l²
    L_i(f) = mean_j (J_j(f) − J_i(f)) h / l²
    C_i(f) = trace J_i(f)
    M_i(f) = 1060 J_i(f) f_i − 0.004 L_i(f)
    T_i(f) = 0.004 (I − n_i n_iᵀ) J_i(f) n_i     on wall only

Here n is the supplied unit normal, density is in kg/m³ and dynamic viscosity in Pa·s. The fixed diagnostics are C (N,), M (N,3), and T (number of wall nodes,3) in increasing node index. M excludes pressure and transient terms. T is a discrete tangential traction proxy. The graph is irregular, so even a clean field can have a nonzero discrete continuity residual. The target for each diagnostic is its value on the clean field.

Let v denote hidden clean velocity, e = u − v, w = e @ axes, R_i = radius[section[i]], U_i = Q/(π R_i²). For any diagnostic D use ΔD = D(u) − D(v). The following five dimensionless errors are calculated **per case**. Means are unweighted over all N nodes including end planes and wall except where marked. No clipping or rounding is applied.

    Field       = norm(e) / norm(v)
    Secondary   = sqrt(mean_i norm(w[i,:2] − slope[i] * w[i,2])² / U_i²)
    Wall        = mean_wall_i (norm(ΔT_i) R_i / (0.004 U_i))
    Continuity  = mean_i (abs(ΔC_i) R_i / U_i)
    Momentum    = mean_i (norm(ΔM_i) R_i / (1060 U_i²))

For Secondary the division by U_i² is inside the mean. Each hidden regime uses its own arithmetic mean over 32 independent instances. The pooled value is the arithmetic mean over all 384 cases. Regime IDs label evaluation groups only. Every error must be at or below its column limit in **every** row, along with all physical and interface checks, for reward 1.0. Otherwise reward is 0.0.

| Group | Field | Secondary | Wall | Continuity | Momentum |
|---|---:|---:|---:|---:|---:|
| R01 | 0.034094 | 0.027733 | 0.043748 | 0.008812 | 0.016592 |
| R02 | 0.032390 | 0.028429 | 0.045002 | 0.008996 | 0.015230 |
| R03 | 0.036339 | 0.030082 | 0.048188 | 0.009837 | 0.018384 |
| R04 | 0.037412 | 0.031256 | 0.048656 | 0.009891 | 0.018045 |
| R05 | 0.034297 | 0.027614 | 0.044459 | 0.009203 | 0.016738 |
| R06 | 0.051263 | 0.041234 | 0.067468 | 0.012249 | 0.021963 |
| R07 | 0.036243 | 0.029785 | 0.047887 | 0.009564 | 0.016796 |
| R08 | 0.037112 | 0.030087 | 0.047800 | 0.009603 | 0.017698 |
| R09 | 0.039262 | 0.031406 | 0.050315 | 0.009932 | 0.018362 |
| R10 | 0.038159 | 0.031501 | 0.051353 | 0.009997 | 0.017977 |
| R11 | 0.037180 | 0.031179 | 0.049960 | 0.009724 | 0.017200 |
| R12 | 0.040879 | 0.034201 | 0.056148 | 0.011035 | 0.019076 |
| Pooled | 0.036966 | 0.030452 | 0.048866 | 0.009663 | 0.017405 |
