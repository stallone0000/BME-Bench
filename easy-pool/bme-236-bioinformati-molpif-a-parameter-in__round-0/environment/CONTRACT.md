# Conditional molecular ensemble contract

## Runtime and integration

Work in `/workspace` with Python 3 on two CPU cores, offline. A single fresh process imports `ScoreModel` from `core.models.model`, constructs it without arguments and calls `reconstruct(case)` once per independent case. Python runs in isolated mode with `/workspace` on the import path. Complete both methods in that class. Keep the existing bytes before `    def interdependency_modeling(` unchanged, including indentation and blank lines. Keep that declaration prefix and the existing method signatures. Keep `bridge.py` and `common.py` unchanged. These protected sources are checked by digest. Put new imports inside methods or after the class. Additional helper files under the workspace are allowed. Leave compiled dependencies ready for use.

Only the return values from this call path are accepted. Use only the case and local implementation resources. No external data, verifier access, test discovery, cross-case inference or changes to the driver. Results must be deterministic. The worker has 500 seconds for import, all calls and array I/O within the 600-second verification limit. Target at most 3 GiB aggregate memory including verification. The smoke example checks shapes only.

## Input

The dictionary contains NumPy arrays. Values are float64 except integer arrays noted below. Shapes have no batch or padding axes. Indices start at zero. There are L ligand atoms, N free atoms, H candidate poses and P pocket atoms. Support 2 ≤ N ≤ 14, N < L ≤ 80, 1 ≤ H ≤ 5 and 1 ≤ P ≤ 24. The test population consists of 12 groups of 168 cases. Inputs may vary in atom order, rigid frame, spatial scale, mask topology, conformer variation, prior and noise. No group identifier or order carries evidence.

| Key | Shape | Meaning |
|---|---|---|
| xyz | H,L,3 | Ligand coordinates for each pose in Å |
| kinds | L | Integer element/aromaticity indices from `typeset.py`, common to all poses |
| graph | L,L | Symmetric integer binary covalent adjacency, zero diagonal, any bond order counts once |
| pocket | P,3 | Rigid receptor heavy atom centers in Å |
| prior | H | Strictly positive pose probabilities summing to one |
| time | () | Continuous observation time t in [0.04,0.32] |
| scale | () | Positive number of Å per normalized length unit, in [1.5,4] |
| obs | N,3 | Noisy free positions in normalized units |
| simplex | N,13 | Positive noisy type fractions, each row sums to one |

All xyz and pocket coordinates use the same right-handed Cartesian frame and supplied origin. There is no unknown rigid transform, periodicity, clipping region or further centering. Coordinates in Å have absolute components below 100. Free atom indices are 0 through N−1. The remaining atoms are clamped at identical positions and types in every pose. The free set may be disconnected. Noisy row i refers to the same unknown atom in both observations. There are no missing or extra rows.

## Probability model

Condition on all supplied structural data and prior. The hidden pose h has distribution prior. Independently, the row-to-free-atom map A is a uniformly random bijection. Conditional on h and A, observations are independent across rows and modalities. With v = 0.009 raised to t, row i has

* isotropic normal position with mean (1−v) times xyz[h,A[i]] divided by scale, and **variance** v per component in normalized units,
* a Dirichlet type vector with concentration v/13 in every channel plus 1−v in channel kinds[A[i]].

Time is evaluated as supplied, without quantization or an extra step. Use the continuous densities at the supplied values, including very small positive type fractions. All probabilities and expectations below are conditional on both observations. Equal likelihoods retain their probability mass. Each listed pose is a distinct indexed outcome even when some atoms coincide between poses. The prior already conditions on the rigid pocket and anchors. There is no additional energy or geometry factor.

## Outputs and hard constraints

1. `interdependency_modeling(case)` returns `(mass, bonds)`. Both arrays must be finite float64 with values in [−1e−9, 1+1e−9]. Every entry must be within 2e−6 absolute error of its conditional probability.
   * mass[h,i,a] of shape (H,N,N) is the **joint** probability of pose h and A[i]=a. Each row i sums to one across h,a.
   * bonds[i,j] of shape (N,N) is the probability of a covalent bond between A[i] and A[j]. It includes both orders, with zero diagonal.
2. `sample(case, contacts, mass, bonds)` receives the first method's results and the supplied contact tensor. Return integer NumPy arrays `(poses, labels)` of shapes (8,) and (8,N). Each poses[s] must be in [0,H). Each labels[s] must be a permutation of 0 through N−1 mapping observed rows to atoms. Each particle represents a whole allowed pose, including every fixed atom and the original graph. This enforces scaffold, stereochemistry, connectivity and atom inventory by construction. No mixed-pose coordinates, type changes, reflections, edits to bonds or independent atom displacements are allowed. Particle order is immaterial, duplicates count with multiplicity and each particle weighs 1/8. Any choice meeting the limits is accepted, with no tie preference.

The driver converts these four results with `np.asarray` and serializes them as plain uncompressed NumPy arrays (1 MiB limit per case). No other return data are needed.

## Quantitative grading

For one conditional draw, define the following arrays over observed rows using all listed components, channels and pocket centers.

* X[i] = xyz[h,A[i]] in Å.
* Y[i] is the 13-component one-hot vector for kinds[A[i]].
* B[i,j] = graph[A[i],A[j]], including all ordered free pairs.
* R[i,p] = contacts[h,A[i],p]. The supplied (H,L,P) contact tensor is exp(−0.5 (d−3.5)²) with d the Euclidean distance in Å from the posed atom to pocket center p. There is no cutoff.

For any array Z, let μZ be its exact conditional mean. Let avgZ be the arithmetic mean of that array over the eight returned particles. Each quantity is evaluated on a complete draw before averaging. All squared norms sum over every entry without centering, alignment or additional normalization.

For Z equal to X, B or R the case error is

    ||avgZ − μZ||² / max(1e−8, E[||Z − μZ||²]).

For a type fraction vector q let D(q) denote the Dirichlet distribution with concentration vector 0.64 q + 0.36/13 (scalar broadcast). Write K(q,r) for KL(D(q) || D(r)) in natural logarithms. The type case error is

    sum_i K(avgY[i], μY[i]) / max(1e−8, sum_i E[K(Y[i], μY[i])]).

All four errors use the **true** conditional means in grading. Within each group average each case error with equal weight. The pooled result is the arithmetic mean of the 12 group means. Each limit is inclusive, with no rounding or extra tolerance.

| Error | Pooled maximum | Maximum for every group |
|---|---:|---:|
| Coordinate X | 0.00621 | 0.00875 |
| Type Y | 0.0485 | 0.0625 |
| Bond B | 0.0382 | 0.0458 |
| Contact R | 0.01515 | 0.01875 |

Reward is 1 only when every case passes the hard checks, the worker finishes successfully and all pooled and group limits hold. Otherwise reward is 0.
