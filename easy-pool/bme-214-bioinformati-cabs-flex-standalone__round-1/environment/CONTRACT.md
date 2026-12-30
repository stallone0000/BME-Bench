# Shared conformer archive for serial fractionation

Keep one fixed, population-weighted panel of observed conformations. A downstream separation uses the two-pass protocol below. The conformations are frozen throughout, with no interconversion. All stages are known when the archive is created. Their order is independent of the frame indices.

## Submission boundary

The entry point is the supplied `pipeline.analyze(reference, confidence, coordinates, cutoff, base, bias, k)`. The verifier runs the existing pipeline on a sequence of independent cases in one Python 3 process. Only the five modules `pipeline.py`, `utils.py`, `cmap.py`, `cluster.py` and `trajectory.py` are staged. Their bytes are checked. The only editable regions are everything **after** the line ending of `    # EDIT BELOW` in the last two files. Keep the prefixes, marker lines and filenames unchanged. Additional imports, functions and classes may go in either editable region. Keep the two required methods on their original classes. The rest of the pipeline must retain its behavior.

Use deterministic, offline CPU computation with the installed Python libraries. NumPy and SciPy are available. The verifier sets one OpenBLAS thread per process. Treat arguments and existing objects as read-only. Do not replace the driver, patch other methods, depend on other cases or read external data. Leave stdout to the driver. Repeated calls, including after unrelated inputs, must reproduce the entire flat output within 1e−12 maximum absolute difference. There are two CPU cores, a 3 GiB peak verifier process RSS limit and a 600 s verifier timeout for the suite including scoring. No speed score. The supplied smoke case exercises the interface only.

## Geometry and indices

All coordinates are float64 Cartesian row vectors in ångströms. Each frame contains the same ordered single chain of N alpha carbons, one per residue, without missing sites. All indexing starts at zero. Coordinates have shape (R,T,N,3) with R replicas of T frames. F = R T. Flatten in C order, giving index r T + t. Frames are conformational samples with no physical clock. There is no cropping, padding, interpolation, replica exchange, wraparound, temporal correspondence or special treatment of first and last frames.

The pipeline supplies aligned coordinates X. Each input frame has its own rigid fit to the (N,3) reference. The fit minimizes the sum of squared corresponding-site distances weighted by the positive length-N confidence vector over all translations and proper rotations. All sites participate. The reference fixes the origin and axes. Fits are unique, with no scaling, reflections, periodic images, residue permutations or further pairwise alignment.

Each column of the contact array C corresponds to one pair (i,j) with j − i ≥ 4, in increasing i then increasing j. Its value for a frame is 1.0 if the Euclidean distance is strictly less than the scalar cutoff in ångströms and 0.0 otherwise. Equality gives zero. The two ends do not connect. There are P = (N−4)(N−3)/2 columns.

## Archive interface

`Clustering.reduce(self, k, base, bias)` receives the following data.

* `self.trajectory.coordinates` has shape (R,T,N,3) after fitting. The template's `to_numpy()` returns the reference. `self.trajectory.weights` holds the fitting confidence, not frame probabilities.
* `self.selection` is C of shape (F,P), already in flat frame order.
* `base` is a normalized length-F array of strictly positive initial populations. Row s of `bias` gives the dimensionless affinity of every frame at step s. The (S,F) matrix includes an all-ones row, which is a real collection in each pass. Affinities are in [1e−6, 1e6].
* `k` is the required number of representatives. The valid interface covers 8 ≤ N ≤ 80, 1 ≤ R ≤ 4, 1 ≤ T ≤ 100, 6 ≤ F ≤ 300, 2 ≤ S ≤ 6 and max(3,R) ≤ k ≤ min(40,F−1). Array inputs are finite float64 and the scalar cutoff is positive. All scored full ensembles have positive positional variance and at least one varying contact.

Return `(ids, weights)`. The first is a length-k integer vector of distinct flat frame indices in [0,F). The second is a length-k float vector u of strictly positive populations in corresponding order, with |sum(u)−1| ≤ 1e−9. No synthetic coordinates or extra population vectors are stored. Every retained frame must be the fitted input frame at its index. Any order and deterministic tie choice are allowed.

Every replica is an independently metered source. Preserve its initial mass to absolute tolerance 1e−9 for each r.

    sum_{h with floor(ids[h]/T)=r} u[h] = sum_{t=0}^{T−1} base[r T+t]

## Serial equilibrium collections

Evaluate the protocol independently on the full ensemble and the archive. Start with m equal to base or u divided by its own sum, respectively. Use all affinity columns on the full ensemble and only columns ids in archive order on the panel. All replicas mix in a common pool before the first collection.

Run rows 0 through S−1 in order twice, without resetting m. The recovery α is 0.35 throughout the first pass and 0.48 throughout the second. At stage l (0 through 2S−1), b is row l mod S. For incoming normalized m and log activity L[l], the bound fraction of frame f is

    h[f] = exp(L[l]) b[f] / (1 + exp(L[l]) b[f])
    sum_f m[f] h[f] = α

The second equation fixes one unique finite natural log activity for this mixture. The collected material leaves irreversibly. The normalized distributions of the collection and the next feed are

    W[l,f] = m[f] h[f] / α
    m_next[f] = m[f] (1−h[f]) / (1−α)

At each stage α of the incoming absolute mass is collected and 1−α continues. After both passes append the final normalized feed as W[2S]. This gives B = 2S+1 structural distributions and 2S log activities. The supplied driver computes the archive protocol from the returned populations.

## Structural profiles

The pipeline builds a trajectory of shape (1,k,N,3) and calls `Trajectory.profiles(self, probabilities)` with the archive W. Return three float arrays (M,A,D). This method must also work independently on (R,T,N,3) coordinates already in a common frame, with one or more probability rows over the R T flattened frames. Direct checks include 4–10 frames, nonnegative normalized rows, stationary residues and rigid translations. Keep coordinates and probabilities unchanged. For the following shapes B is the number of probability rows in the call.

For either ensemble write w for a row of W, Y for the corresponding coordinates and C for the matching contact rows. With the row index implicit,

    M[i]   = sum_f w[f] Y[f,i]
    A[i]   = sum_f w[f] ||Y[f,i] − M[i]||₂
    D[i,j] = sum_f w[f] (Y[f,i] − M[i]) · (Y[f,j] − M[j])
    H[b]   = sum_f w[f] C[f,b]

M has shape (B,N,3) in ångströms. A has shape (B,N) in ångströms and is the mean Euclidean excursion. D has shape (B,N,N) in squared ångströms. Use both triangles and the diagonal, population normalization and no division by spatial dimension. Every distribution uses its own center. The driver supplies H of shape (B,P).

The driver returns ids, u, M, A, D, H and L concatenated in that order, each flattened in C order as float64. All results must be real and finite. The verifier reconstructs the archive from raw inputs, indices and weights. Each returned summary, including L, must agree within 1e−7 maximum absolute entrywise error. The same tolerance applies to direct profile checks.

## Quantitative acceptance

Use unmarked M,A,D,H,L for full results and Δ for archive minus full in the same collection or final residue. For each structural distribution put V = trace(D) and J = sum_b H[b](1−H[b]). The five dimensionless squared errors are

    position       sum_i ||ΔM[i]||₂² / V
    excursion      sum_i ΔA[i]² / V
    covariance     sum_ij ΔD[i,j]² / V²
    contact        sum_b ΔH[b]² / J
    activity       ΔL[l]²

For each trajectory average the first four errors separately over all B distributions with equal weight. Average activity error over all 2S collection stages with equal weight. Each of eight hidden regimes contains 64 trajectories. They vary in backbone geometry, collective motion, confidence, population skew, affinity selectivity, contact cutoff and compression budget. For each axis the regime score is the square root of the arithmetic mean of the trajectory errors. The pooled score is the square root of the mean of the eight squared regime scores. Each regime must also satisfy its own ceiling in the last column. Interface and direct profile checks do not contribute to these averages.

| Error | Pooled maximum | Maximum for every regime |
| --- | ---: | ---: |
| Position | 0.0715 | 0.0754 |
| Excursion | 0.0537 | 0.0554 |
| Covariance | 0.0871 | 0.0902 |
| Contact | 0.1684 | 0.1714 |
| Activity | 0.0134 | 0.0141 |

All numerical limits are inclusive on unrounded float64 values. Reward is 1.0 if every interface, integrity, resource, consistency, inventory, determinism and quantitative check passes, and 0.0 otherwise.
