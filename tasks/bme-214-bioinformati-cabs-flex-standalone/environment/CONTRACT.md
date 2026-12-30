# Shared conformer archive for pulse labeling and fractionation

Store a single population-weighted panel of observed conformations for two passes of a downstream separation. Frames index possible structures. A molecule can change conformation between collections while retaining its label. All steps are known when the panel is made. The separation order is independent of the frame indices.

## Submission boundary

The entry point is the supplied `pipeline.analyze(reference, confidence, coordinates, cutoff, base, bias, k)`. The verifier runs the existing pipeline on a sequence of independent cases in one Python 3 process. Only the five modules `pipeline.py`, `utils.py`, `cmap.py`, `cluster.py` and `trajectory.py` are staged. Their bytes are checked. The only editable regions are everything **after** the line ending of `    # EDIT BELOW` in the last two files. Keep the prefixes, marker lines and filenames unchanged. Additional imports, functions and classes may go in either editable region. Keep the two required methods on their original classes. The rest of the pipeline must retain its behavior.

Use deterministic, offline CPU computation with the installed Python libraries. NumPy and SciPy are available. The verifier sets one OpenBLAS thread per process. Treat arguments and existing objects as read-only. Do not replace the driver, patch other methods, depend on other cases or read external data. Leave stdout to the driver. Repeated calls, including after unrelated inputs, must reproduce the entire flat output within 1e−12 maximum absolute difference. The live execution check requires weighted fitting through superimpose_to and kabsch on every frame, distance and contact construction through mk_dmtx and mk_cmtx on every frame, then representatives, reduce, fractions and profiles. Imports and these calls must be silent on stdout. Container memory is 4096 MiB, storage is 8192 MiB and the agent timeout is 3600 s. There are two CPU cores, a 3 GiB peak verifier process RSS limit and a 600 s verifier timeout for the suite including scoring. No speed score. The supplied smoke case exercises the interface only.

## Geometry and indices

All coordinates are float64 Cartesian row vectors in ångströms. Each frame contains the same ordered single chain of N alpha carbons, one per residue, without missing sites. All indexing starts at zero. Coordinates have shape (R,T,N,3) with R replicas of T frames. F = R T. Flatten in C order, giving index r T + t. Frames are conformational samples with no physical clock. There is no cropping, padding, interpolation, replica exchange, wraparound, temporal correspondence or special treatment of first and last frames.

The pipeline supplies aligned coordinates X. Each input frame has its own rigid fit to the (N,3) reference. The fit minimizes the sum of squared corresponding-site distances weighted by the positive length-N confidence vector over all translations and proper rotations. All sites participate. The reference fixes the origin and axes. Fits are unique, with no scaling, reflections, periodic images, residue permutations or further pairwise alignment.

Each column of the contact array C corresponds to one pair (i,j) with j − i ≥ 4, in increasing i then increasing j. Its value for a frame is 1.0 if the Euclidean distance is strictly less than the scalar cutoff in ångströms and 0.0 otherwise. Equality gives zero. The two ends do not connect. There are P = (N−4)(N−3)/2 columns.

## Archive interface

`Clustering.reduce(self, k, base, bias)` receives the following data.

* `self.trajectory.coordinates` has shape (R,T,N,3) after fitting. The template's `to_numpy()` returns the reference. `self.trajectory.weights` holds the fitting confidence, not frame probabilities.
* `self.selection` is C of shape (F,P), already in flat frame order.
* `base` is a normalized length-F array of strictly positive initial populations. Row s of `bias` gives the dimensionless affinity of every frame for untagged capture at step s. The (S,F) matrix includes an all-ones row, which is a real collection in each pass. Affinities are in [1e−6, 1e6].
* `k` is the required number of representatives. The valid interface covers 8 ≤ N ≤ 80, 1 ≤ R ≤ 4, 1 ≤ T ≤ 100, 6 ≤ F ≤ 300, 2 ≤ S ≤ 6 and max(3,R) ≤ k ≤ min(40,F−1). Array inputs are finite float64 and the scalar cutoff is positive. All scored full ensembles have positive positional variance and at least one varying contact.

Return `(ids, weights)`. The first is a length-k integer vector of distinct flat frame indices in [0,F). The second is a length-k float vector u of strictly positive populations in corresponding order, with |sum(u)−1| ≤ 1e−9. No synthetic coordinates or extra population vectors are stored. Every retained frame must be the fitted input frame at its index. Any order and deterministic tie choice are allowed.

Every replica is an independently metered source. Preserve its initial mass to absolute tolerance 1e−9 for each r.

    sum_{h with floor(ids[h]/T)=r} u[h] = sum_{t=0}^{T−1} base[r T+t]

## Pulse, capture and relaxation

The assay is a specified coarse-grained model. Its steps are separate from the sampling process. Evaluate it independently on the full input and the archive. Use all columns of bias and rows of C for the full input. For the archive use the corresponding columns and rows at ids, in returned order. No state outside the current ensemble is available for relaxation.

Let p be base or u divided by its own sum. All replicas mix. The normalized feed has two rows m[0]=p and m[1]=0 initially. Row 0 denotes untagged material and row 1 tagged material. Define

    c[f] = sum_b C[f,b]
    K[f,g] = exp(−sum_b |C[f,b]−C[g,b]| / (0.65 N))

Use every contact column including constant ones. Run rows s=0,...,S−1 in order twice, carrying both channels across the pass boundary. Pass one has recovery α=0.35 and dwell factor τ=0.45. Pass two has α=0.48 and τ=0.90. At stage l=0,...,2S−1 let s=l mod S. Perform all three steps in order, including at the last stage.

**Pulse.** The probe has the selectivity of the next row, wrapping within the pass. Label transfer is irreversible.

    b = bias[s]
    v = bias[(s+1) mod S]
    rate[f] = 0.8 exp(−c[f]/N) v[f]/(1+v[f])
    t[f] = m[0,f] (1−exp(−rate[f]))
    a[0,f] = m[0,f]−t[f]
    a[1,f] = m[1,f]+t[f]

**Capture.** Both channels compete at a common activity. The natural log activity L[l] is the unique finite solution of the balance below. Index q ranges over 0 and 1.

    E[0,f] = b[f]
    E[1,f] = 3 sqrt(b[f])
    h[q,f] = exp(L[l]) E[q,f] / (1 + exp(L[l]) E[q,f])
    sum_{q,f} a[q,f] h[q,f] = α
    U[l,q,f] = a[q,f] h[q,f] / α
    d[q,f] = a[q,f] (1−h[q,f]) / (1−α)

U[l] is the normalized collection. Its absolute mass is α times the incoming mass and it leaves permanently. The remaining fraction 1−α continues with normalized distribution d.

**Relaxation.** Use the initial p throughout. Apply the following transition to each free channel without mixing the two tags.

    Q[f,g] = τ K[f,g] p[g]                         for g ≠ f
    Q[f,f] = 1−sum_{g ≠ f} Q[f,g]
    m_next[q,g] = sum_f d[q,f] Q[f,g]

This preserves each free channel's mass and satisfies p[f] Q[f,g] = p[g] Q[g,f]. Replace m with m_next. After the final relaxation set U[2S]=m.

For each collection and the final residue, l=0,...,2S, the tagged fraction Y and conditional structural rows W are

    Y[l] = sum_f U[l,1,f]
    W[2l+q,f] = U[l,q,f] / sum_g U[l,q,g]

The driver calls `fractions(weights, bias, contacts)` with the archive arrays to obtain W, L and Y. It uses 4S+2 structural rows, alternating untagged then tagged. The optional contact-free call is an untreated reference only. It uses the same recoveries and untagged capture law without pulses or relaxation, returning one normalized row per collection and residue and the log activities. It is unscored.

## Structural profiles

The pipeline builds a trajectory of shape (1,k,N,3) and calls `Trajectory.profiles(self, probabilities)` with the archive W. Return three float arrays (M,A,D). This method must also work independently on (R,T,N,3) coordinates already in a common frame, with one or more probability rows over the R T flattened frames. Direct checks include 4–10 frames, nonnegative normalized rows, stationary residues and rigid translations. Keep coordinates and probabilities unchanged. For the following shapes B is the number of probability rows in the call.

For either ensemble write w for a row of W, X for the corresponding coordinates and C for the matching contact rows. With the row index implicit,

    M[i]   = sum_f w[f] X[f,i]
    A[i]   = sum_f w[f] ||X[f,i] − M[i]||₂
    D[i,j] = sum_f w[f] (X[f,i] − M[i]) · (X[f,j] − M[j])
    H[b]   = sum_f w[f] C[f,b]

M has shape (B,N,3) in ångströms. A has shape (B,N) in ångströms and is the mean Euclidean excursion. D has shape (B,N,N) in squared ångströms. Use both triangles and the diagonal, population normalization and no division by spatial dimension. Every distribution uses its own center. The driver supplies H of shape (B,P).

The driver returns ids, u, M, A, D, H, L and Y concatenated in that order, each flattened in C order as float64. All results must be real and finite. The verifier reconstructs the archive from raw inputs, indices and weights. Each returned summary, including L of length 2S and Y of length 2S+1, must agree within 1e−7 maximum absolute entrywise error. The same tolerance applies to direct profile checks.

In direct calls each A entry must be at least −1e−12. For each row the maximum absolute entry of D−Dᵀ must be at most 1e−9 and the smallest eigenvalue of (D+Dᵀ)/2 at least −1e−8. Require A[i]²−D[i,i] ≤ 1e−9. For any site identical across frames require |A[i]| and all |D[i,j]| ≤ 1e−10. For a common proper rigid motion of all frames, M follows that motion and A and D are invariant, to maximum absolute error 1e−7. Inputs and outputs are real. The driver and verifier use float64 arithmetic.

## Quantitative acceptance

Use unmarked M,A,D,H,L,Y for full results and Δ for archive minus full in the same collection or final residue. For each structural distribution put V = trace(D) and J = sum_b H[b](1−H[b]). The five dimensionless squared errors are

    position       sum_i ||ΔM[i]||₂² / V
    excursion      sum_i ΔA[i]² / V
    covariance     sum_ij ΔD[i,j]² / V²
    contact        sum_b ΔH[b]² / J
    process        mean_{l=0,...,2S−1} ΔL[l]² + 16 mean_{l=0,...,2S} ΔY[l]²

Average the first four squared errors separately over all 4S+2 conditional rows with equal weight, regardless of yield. The process error above already covers one trajectory. Each of four hidden regimes contains 128 trajectories. They vary in backbone geometry, collective motion, confidence, population skew, affinity selectivity, contact cutoff and compression budget. For each axis the regime score is the square root of the arithmetic mean of trajectory errors. The pooled score is the square root of the mean of the four squared regime scores. Both the pooled limit and the per-regime limit for every regime apply independently. Interface and direct profile checks do not contribute to these scores.

| Error | Pooled maximum | Maximum for every regime |
| --- | ---: | ---: |
| Position | 0.0533 | 0.05385 |
| Excursion | 0.0400 | 0.0408 |
| Covariance | 0.0666 | 0.0679 |
| Contact | 0.1339 | 0.1369 |
| Process | 0.001112 | 0.001130 |

All numerical limits are inclusive on unrounded float64 values. Reward is 1.0 if every interface, integrity, resource, consistency, inventory, determinism and quantitative check passes, and 0.0 otherwise.
