# Population-preserving trajectory reduction

The archive represents a distribution over observed coarse-grained structures. Each row of the bias matrix describes a different restraint condition on that same distribution. A valid archive must remain useful across all rows with its one fixed set of representatives and populations. No extrapolation to unseen coordinates or physical time is requested.

## Submission boundary

The entry point is the supplied `pipeline.analyze(reference, confidence, coordinates, cutoff, base, bias, k)`. The verifier runs the existing pipeline on a sequence of independent cases in one Python 3 process. Only the five modules `pipeline.py`, `utils.py`, `cmap.py`, `cluster.py` and `trajectory.py` are staged. Their bytes are checked. The only editable regions are everything **after** the line ending of `    # EDIT BELOW` in the last two files. Keep the prefixes, marker lines and filenames unchanged. Additional imports, functions and classes may go in either editable region. Keep the two required methods on their original classes. The rest of the pipeline must retain its behavior.

Use deterministic, offline CPU computation with the installed Python libraries. NumPy and SciPy are available. The verifier sets one OpenBLAS thread per process. Treat arguments and existing objects as read-only. Do not replace the driver, patch other methods, depend on other cases or read external data. Leave stdout to the driver. There are two CPU cores, a 3 GiB working memory budget and a 600 s verifier timeout for the suite including scoring. No speed score. The supplied smoke case exercises the interface only.

## Geometry and indices

All coordinates are float64 Cartesian row vectors in ångströms. Each frame contains the same ordered single chain of N alpha carbons, one per residue, without missing sites. All indexing starts at zero. Coordinates have shape (R,T,N,3) with R replicas of T frames. F = R T. Flatten in C order, giving index r T + t. Frames are conformational samples with no physical clock. There is no cropping, padding, interpolation, replica exchange, wraparound, temporal correspondence or special treatment of first and last frames.

The pipeline supplies aligned coordinates X. Each input frame has its own rigid fit to the (N,3) reference. The fit minimizes the sum of squared corresponding-site distances weighted by the positive length-N confidence vector over all translations and proper rotations. All sites participate. The reference fixes the origin and axes. Fits are unique, with no scaling, reflections, periodic images, residue permutations or further pairwise alignment.

Each column of the contact array C corresponds to one pair (i,j) with j − i ≥ 4, in increasing i then increasing j. Its value for a frame is 1.0 if the Euclidean distance is strictly less than the scalar cutoff in ångströms and 0.0 otherwise. Equality gives zero. The two ends do not connect. There are P = (N−4)(N−3)/2 columns.

## Archive interface

`Clustering.reduce(self, k, base, bias)` receives the following data.

* `self.trajectory.coordinates` has shape (R,T,N,3) after fitting. The template's `to_numpy()` returns the reference. `self.trajectory.weights` holds the fitting confidence, not frame probabilities.
* `self.selection` is C of shape (F,P), already in flat frame order.
* `base` is a positive normalized length-F array of frame populations. `bias` is an (S,F) array of positive, dimensionless multiplicative factors, including an all-ones row. All factors are supplied. Each state has equal importance in scoring regardless of its total unnormalized mass.
* `k` is the exact number of distinct representatives. The interface accommodates 8 ≤ N ≤ 80, 1 ≤ R ≤ 4, 1 ≤ T ≤ 100, 6 ≤ F ≤ 300, 2 ≤ S ≤ 6 and 3 ≤ k ≤ min(40,F−1). Inputs are finite float64 arrays with a positive cutoff. Every state has positive total positional variance and at least one nonconstant contact. These bounds include the smoke fixture.

Return a pair `(ids, weights)`. The first is an integer vector of length k selecting distinct original flat frame indices in [0,F). The second is a float vector u of length k, strictly positive with |sum(u)−1| ≤ 1e−9. Entries correspond in order. The archive stores neither synthetic coordinates nor per-state populations. Any order and any deterministic tie choice are accepted. Each returned frame must be exactly the fitted input frame at its index.

For state s, the full probabilities p and archive probabilities q are

    p[s,f] = base[f] bias[s,f] / sum_g base[g] bias[s,g]
    q[s,h] = u[h] bias[s,ids[h]] / sum_l u[l] bias[s,ids[l]]

All sums span the entire relevant frame set. The pipeline builds a trajectory of shape (1,k,N,3) from the selected rows and supplies q to `Trajectory.profiles(self, probabilities)`. This method returns three float arrays in the order (M, A, D) defined below, using that trajectory and its (S,k) probabilities. The pipeline itself supplies the contact summary H.

## Required observables

For either distribution, write w for the corresponding state probabilities, Y for its aligned frames and B for their corresponding contact rows. With s implicit, the outputs are

    M[i]   = sum_f w[f] Y[f,i]
    A[i]   = sum_f w[f] ||Y[f,i] − M[i]||₂
    D[i,j] = sum_f w[f] (Y[f,i] − M[i]) · (Y[f,j] − M[j])
    H[b]   = sum_f w[f] B[f,b]

M has shape (S,N,3) in ångströms. A has shape (S,N) in ångströms and is the mean Euclidean excursion. There is no squaring before averaging A. D has shape (S,N,N) in squared ångströms. Use the full matrix including the diagonal and both triangles, with population normalization and no division by the number of spatial components. H has shape (S,P). Each distribution uses its own center in every state.

All outputs must be real and finite. The verifier reconstructs the archive from the original frames, ids and populations. The maximum absolute entrywise discrepancy in each returned summary must be ≤ 1e−7 in the stated units. A malformed archive, inconsistent summary or missing result fails the task.

## Quantitative acceptance

Use unmarked M,A,D,H for the full distribution. Let Δ denote archive minus full in the same state. Put V = trace(D) and J = sum_b H[b](1−H[b]). The four dimensionless **squared** errors are

    position       sum_i ||ΔM[i]||₂² / V
    excursion      sum_i ΔA[i]² / V
    covariance     sum_ij ΔD[i,j]² / V²
    contact        sum_b ΔH[b]² / J

Each of 12 hidden regimes contains 24 independent trajectories. The regimes vary in backbone geometry, localization and amplitude of collective motion, occupancy shifts, contact cutoffs, restraint selectivity and compression budget. For each axis, a regime score is the square root of the arithmetic mean of squared errors, averaged equally over states within each trajectory and then equally over trajectories. The pooled score is the square root of the mean of the 12 squared regime scores. The worst score is the largest of the 12 regime scores for that axis.

| Error | Pooled maximum | Maximum for every regime |
| --- | ---: | ---: |
| Position | 0.0216 | 0.0340 |
| Excursion | 0.0219 | 0.0368 |
| Covariance | 0.0364 | 0.0644 |
| Contact | 0.0908 | 0.1500 |

All eight comparisons are inclusive on unrounded float64 results. The reward is 1.0 only if every validity check and all eight limits pass, otherwise 0.0.
