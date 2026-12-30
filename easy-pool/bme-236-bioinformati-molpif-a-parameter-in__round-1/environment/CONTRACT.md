# Restrained trajectory ensemble contract

## Integration and resources

Work in `/workspace`, offline, on two CPU cores in a 4096 MiB container. Python 3 runs in isolated mode with `/workspace` first on the import path. A fresh process imports `ScoreModel` from `core.models.model`, constructs it without arguments and calls `reconstruct(case)` once per case. Complete `interdependency_modeling(self, case)` and `sample(self, case, contacts, mass, bonds)`. Keep the entire original byte prefix of model.py through and including the opening parenthesis of `    def interdependency_modeling(`, both signatures, bridge.py and common.py unchanged. These sources are digest checked. Additional local helpers and compiled code are allowed. Leave dependencies ready to use.

Keep ScoreModel a BFNBase subclass and retain the original reconstruction path, including GaussianSmearing and dispatch to both methods in order. The verifier also calls reconstruct on a subclass overriding both methods to check dispatch and contact propagation (maximum absolute discrepancy strictly below 1e−11). Only results returned via the supplied interface count. Use only the current case and local implementation resources. No external data, test discovery, verifier access, driver changes or cross-case inference.

The main worker has 500 seconds including startup, imports, all calls and array I/O, with peak RSS at most 3072 MiB. A second fresh worker has 60 seconds for 24 cases replayed in reverse relative order. Both must finish successfully within the overall 600-second verification limit. Results must be deterministic and independent of case order. Replay requires the same integer particle multiset and float64 probability arrays agreeing to 1e−12 maximum absolute difference. Per case the four arrays together must serialize into at most 1,048,576 bytes as separate uncompressed .npy files with pickle disabled. The provided smoke check only tests shapes.

## Inputs

All dictionary values are NumPy arrays, float64 except the integer arrays indicated. Indices start at zero. There are L ligand atoms, N free atoms, H indexed trajectories, four ordered epochs and P rigid pocket centers. Support 2 ≤ N ≤ 14, N < L ≤ 80, 1 ≤ H ≤ 5, 1 ≤ P ≤ 24. The evaluation has four timing regimes of 768 independent cases each, shuffled together. Neither order nor group supplies additional evidence. Mask topology, geometry, timing, priors, noise, atom ordering, and rigid frames may vary.

| Key | Shape | Meaning |
|---|---|---|
| xyz | H,L,3 | Ligand coordinates at epoch 3 in Å |
| history | H,3,L,3 | Ligand coordinates at epochs 0, 1, 2 in Å |
| kinds | L | Integer element/aromaticity indices from typeset.py |
| graph | L,L | Symmetric integer binary covalent adjacency, zero diagonal, any bond order counts once |
| pocket | P,3 | Receptor heavy atom centers in Å |
| prior | H | Strictly positive trajectory probabilities summing to one |
| dwell | 4 | Strictly positive exposure durations in dimensionless units summing to one |
| time | () | Endpoint interpolation time t in [0.04,0.32], independent of the epoch numbering |
| scale | () | Å per normalized length unit in [1.5,4] |
| obs | N,3 | Noisy endpoint positions in normalized units |
| simplex | N,13 | Positive noisy type fractions, each row sums to one |
| restraint | N−1 | Signed noisy effective distances in Å between rows i and i+1 |
| sd | N−1 | Positive pre-truncation Gaussian scales in Å |
| readout | N | Integer noisy first-contact epoch codes 0 to 4 |

Write x[h,e,a] for atom a in epoch e of trajectory h, with xyz supplying the final epoch. Coordinates use a shared right-handed frame and supplied origin, absolute components below 100 Å, no alignment, recentering, clipping or periodicity. Distinct atoms within a frame have positive separation. Free atoms occupy indices 0 through N−1. All other atoms are clamped at identical positions across epochs and trajectories. The graph and kinds are common to every frame. Free atoms may form disconnected sites, including sites without free-free bonds.

## Conditional law

Condition on the supplied structural data, durations, prior, scales and time. Draw h from prior and independently draw a uniform bijection A from observed rows to free atoms. One h and one A apply to all epochs and modalities. There are no missing rows. Given h,A, all reported measurements are independent across rows, links and modalities. There is no extra energy factor. Every trajectory index counts separately even for identical coordinates.

Let v = 0.009 raised to t. Use the supplied time and continuous densities, including very small positive fractions.

* obs[i] is isotropic Gaussian with mean (1−v) x[h,3,A[i]] / scale and variance v per component.
* simplex[i] is Dirichlet with concentration v/13 in every channel plus 1−v in channel kinds[A[i]].
* For link i let d[e] be the Euclidean separation of A[i] and A[i+1] in epoch e. Its effective distance is (sum over e of dwell[e] d[e]^(−6))^(−1/6). restraint[i] is this distance plus sd[i] times a standard normal conditioned on the inclusive interval [−2.5,2.5]. Values outside that standardized residual interval have zero likelihood. There is at least one supported joint outcome.
* For each atom a and center p, the dimensionless contact rate C[h,e,a,p] is exp(−0.5 (||x[h,e,a]−pocket[p]||−3.5)²), using Å and no cutoff. For a fixed h,a write λ[e] = sum over p of C[h,e,a,p]. The atom is initially uncontacted with S[0]=1. First contact is absorbing. Its uncontacted fraction evolves as S[e+1] = S[e] exp(−dwell[e] λ[e]). The probability J[h,e,a,p] of first contact at epoch e with center p is (S[e]−S[e+1]) C[h,e,a,p] / λ[e], zero if λ[e]=0. The remaining probability S[4] denotes no contact. Centers compete for each atom separately.
* For a=A[i], the latent code has probabilities sum over p of J[h,e,a,p] for codes e=0,1,2,3 and S[4] for code 4. With probability 0.70 readout[i] reports the latent code and with probability 0.30 it reports a uniform code among all five, including the true code. The latent contact event is integrated out in the observation law.

## Outputs and invariants

All posterior quantities condition on obs, simplex, restraint and readout together.

1. `interdependency_modeling(case)` returns `(mass, bonds)`. Each entry must be finite float64 in [−1e−9,1+1e−9] and within 2e−6 absolute error of its posterior probability. mass[h,i,a] of shape (H,N,N) is the joint probability of trajectory h and A[i]=a. bonds[i,j] of shape (N,N) is the probability of graph[A[i],A[j]]=1, including both orders and a zero diagonal.
2. `sample(case, contacts, mass, bonds)` receives those arrays and contacts of shape (H,L,P) equal to C at epoch 3. Return integer arrays `(poses, labels)` of shapes (8,) and (8,N). Particle s selects h=poses[s] in [0,H) and A=labels[s], a permutation of 0 through N−1. **Every link of every particle must satisfy the distance support bound above.** Each particle represents the entire indexed history, preserving all atoms, types, covalent edges, anchored geometry and stereochemistry. No time splicing, relabeling between epochs, reflections or coordinate edits are allowed. Particle order is immaterial, duplicates count with multiplicity and all eight weights are 1/8. There is no tie preference.

The driver applies np.asarray to the four results.

## Quantitative grading

For a draw (h,A) use all entries of the following arrays.

* X[i] = x[h,3,A[i]] in Å.
* Y[i] is the 13-component one-hot vector for kinds[A[i]].
* B[i,j] = graph[A[i],A[j]] over all ordered free pairs.
* R[i,p] = C[h,3,A[i],p].
* F[i,k,e,p] = Y[i,k] J[h,e,A[i],p] for all 13 channels k and epochs 0 through 3. J here describes a new independent exposure of the same trajectory. The no-contact code contributes no separate component.

For each Z let μZ be its true posterior mean and avgZ the arithmetic mean of its eight particle values. Evaluate complete draws before averaging. Norms sum over all components with no alignment or centering. The X, B, R and F case errors are each

    ||avgZ − μZ||² / max(1e−8, E[||Z − μZ||²]).

For a fraction vector q let D(q) be Dirichlet with concentration vector 0.64 q + 0.36/13 (scalar broadcast). Let K(q,r) be KL(D(q) || D(r)) in natural logarithms. The Y case error is

    sum_i K(avgY[i], μY[i]) / max(1e−8, sum_i E[K(Y[i], μY[i])]).

Within each regime average case errors with equal weights. The pooled score is the arithmetic mean of the four regime means. Each ceiling is inclusive with no rounding or extra tolerance.

| Error | Pooled maximum | Maximum for every regime |
|---|---:|---:|
| Coordinate X | 0.01005 | 0.01024 |
| Type Y | 0.05380 | 0.05550 |
| Bond B | 0.03435 | 0.03495 |
| Contact R | 0.01432 | 0.01458 |
| First contact F | 0.01940 | 0.01977 |

Reward is 1 only if every hard check and all five pooled and twenty regime limits pass. Otherwise reward is 0.
