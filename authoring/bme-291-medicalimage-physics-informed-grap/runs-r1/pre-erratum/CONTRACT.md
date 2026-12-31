# Peak-systolic carotid reconstruction

Each call describes a different synthetic, single-lumen arterial segment at the instant of peak systole. The acquisitions, stationary references and geometry are registered to one scanner frame. The target corresponds to a reference heartbeat with known volume flux. The acquisitions combine slabs from different beats. There is no time series or history across calls. Treat each case independently. The target is the clean, instantaneous fluid velocity on the supplied point cloud. These are research phantoms. All limits below are benchmark tolerances.

## Submission

In both `main.py` and `transforms/fem.py`, edit only the region below the line `# --- implementation ---`. The grader verifies the preceding bytes including the marker and its newline. Put any helper functions and imports in those regions. Leave the other files intact. The entry point is the provided `main.estimate(data)`. It calls the following two functions in order.

1. `main.background(data)` returns an (N,3) float64 array of additive scanner offsets at all nodes.
2. `transforms.fem.reconstruct(data, corrected)` returns an (N,3) float64 array of physical velocities in scanner coordinates, m/s, including the wall, in input order. The supplied `corrected` is exactly `data.measure - background(data)[:,None,:]`. NaNs persist and nothing is wrapped again. Both functions see the same unmodified data.

All returned arrays must be finite NumPy arrays. The fixed pipeline returns the tuple (velocity, C, M, T) with the three diagnostics defined below. Their values must agree with independent evaluation on the returned velocity to absolute tolerance 1e-8 plus 1e-9 times the absolute independent value per component. Treat inputs as read-only. Do not patch the pipeline, access tests, use external files or processes, write to stdout, or depend on case order. Return the same velocity from the two stages called directly and from estimate, including on repeated calls in different orders. Maximum absolute component difference must be ≤ 1e-12. The corrected array may be read-only. The runner imports the modules in one fresh, unprivileged Python 3 process with /workspace on the import path, bytecode disabled and one BLAS thread. Use the installed packages offline on CPU. Make results deterministic. Budget for 864 scored cases, three additional direct stage checks, four repeat calls and scoring together is 580 seconds inside a 600 second verifier. Peak process RSS must be ≤ 3 GiB. A crash, timeout or interface failure earns zero. Run `python3 -B smoke.py` from /workspace for a small interface check.

## Coordinates and inputs

`data` is a SimpleNamespace. Arrays are float64 except Boolean masks and zero-based int64 indices. Vectors in arrays are rows. A length is in metres, area in square metres, speed in m/s and volume flux in cubic metres per second. Hidden cases have K = 25 parallel cross sections of 60 interior and 24 wall points each, N = 2100. The smoke fixture is smaller. Node order has no spatial significance.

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
| measure | N,2,3 | Principal phase expressed in velocity units per encoding and scanner component |
| magnitude | N,2,3 | Dimensionless modulus of the same complex sample |
| gain | N | Nominal moving signal fraction, dimensionless, before slab bias |
| sigma | N | Dimensionless noise standard deviation per real or imaginary part |
| venc, high | scalars | Positive velocity half-periods V₀, V₁ in m/s for channels 0 and 1 respectively |
| slab | N | Zero-based acquisition slab index, section // 5 |
| static_pos, static | M,3 each | Paired scanner positions and unwrapped apparent velocities in stationary tissue outside the vessel |

A point at fixed local disk coordinate a has local transverse position c(z) + radius(z) a where c is the moving center. Its axial position differs from z only by a common origin shift. The reference is modeled as smooth, approximately incompressible steady flow with a stationary wall. Profiles can be blunt, asymmetric and vary along the vessel. Secondary motion includes circulation and redistribution. No inlet profile or outlet pressure is prescribed. Beyond the end planes there are no samples, ghost nodes, padding or periodic extension. All boundary nodes participate in the graph. Supplied edges settle all distance ties and are authoritative. No neighborhood rebuilding, symmetrization or edge reversal is applied in scoring.

## Acquisition

The background B(p) is an unwrapped additive scanner velocity offset shared by both channels. Each component is an unknown polynomial of degree at most two in Cartesian position. Stationary tissue measures B directly, with independent centered Gaussian component noise of uniform standard deviation 0.004 to 0.014 m/s within a case. Up to 21% of static vectors may have gross additive errors. Static points have no index correspondence with lumen points.

Both acquisitions are phase encoded. For node i, channel a and scanner component c let V = (venc, high)[a], h = slab[i], v = clean reference velocity. A dimensionless unknown beat factor t[h,a] in [0.75,1.25] scales fluid velocity. Each slab and channel also has an unknown additive bias b[h,a] in [−0.18,0.18] in the moving signal fraction. Both are constant across a slab and all three components. They may jump independently between slabs and between channels. Neither affects the static observations or the reference flux. No calibration labels are supplied.

The normalized voxel signal is a coherent sum of stationary and moving contributions. With imaginary unit j, the observation model is

    f = clip(gain[i] + b[h,a], 0.18, 0.98)
    S = exp(j π B_c(pos[i])/V) * (1 − f + f exp(j π t[h,a] v[i,c]/V))
    Z = S exp(j φ[i,a,c]) + ε_real + j ε_imag
    measure[i,a,c]   = V Arg(Z)/π
    magnitude[i,a,c] = |Z|

Arg uses the principal branch [−π,π). Component noises ε_real and ε_imag are independent centered Gaussians with standard deviation sigma[i]. Inliers have φ = 0. Up to 15% of interior vectors per channel before masking can have arbitrary component phase errors. A corrupted vector can retain plausible magnitude. Each observed vector has all three components in both arrays. A missing vector has all three entries NaN in both arrays. Neither channel observes wall nodes. There are random missing vectors and contiguous gaps, including points with neither observation. Each scored case has at least one such interior point.

For scored cases venc lies in [0.30,0.46], high in [0.85,1.10], gain in [0.30,0.95] and sigma in [0.10,0.21]. The higher-range channel is sparser on average. Measurements wrap in scanner axes. The provided corrected array subtracts your estimate of B in velocity units without changing the stored magnitudes. It need not lie in the principal interval. The target and background are unwrapped. The smoke fixture exercises only shapes and finite outputs and need not follow the scored ranges.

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

Let v denote hidden clean velocity, e = u − v, w = e @ axes, R_i = radius[section[i]], U_i = Q/(π R_i²). For any diagnostic D use ΔD = D(u) − D(v). The following six dimensionless errors are calculated **per case**. Means are unweighted over all N nodes including end planes and wall except where marked. No clipping or rounding is applied.

    Field       = norm(e) / norm(v)
    Secondary   = sqrt(mean_i norm(w[i,:2] − slope[i] * w[i,2])² / U_i²)
    Wall        = mean_wall_i (norm(ΔT_i) R_i / (0.004 U_i))
    Continuity  = mean_i (abs(ΔC_i) R_i / U_i)
    Momentum    = mean_i (norm(ΔM_i) R_i / (1060 U_i²))
    Blind       = sqrt(mean_{i in G} norm(e_i)² / U_i²)

G contains exactly the non-wall nodes missing both channels. For Secondary and Blind the division by U_i² is inside the mean. Each hidden regime uses its own arithmetic mean over 144 independent instances. The pooled value is the arithmetic mean over all 864 cases. Regime IDs label evaluation groups only. Every error must be at or below its column limit in **every** row, along with all physical and interface checks, for reward 1.0. Otherwise reward is 0.0.

| Group | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.015926 | 0.011133 | 0.017691 | 0.004366 | 0.005856 | 0.021794 |
| R02 | 0.017340 | 0.011840 | 0.020200 | 0.004583 | 0.006116 | 0.022964 |
| R03 | 0.013998 | 0.010245 | 0.015242 | 0.004789 | 0.005888 | 0.020093 |
| R04 | 0.017764 | 0.012814 | 0.019829 | 0.004716 | 0.006971 | 0.024572 |
| R05 | 0.017298 | 0.011784 | 0.019744 | 0.004566 | 0.006145 | 0.023162 |
| R06 | 0.019589 | 0.013759 | 0.022858 | 0.005117 | 0.007331 | 0.026280 |
| Pooled | 0.016986 | 0.011929 | 0.019261 | 0.004701 | 0.006385 | 0.023144 |
