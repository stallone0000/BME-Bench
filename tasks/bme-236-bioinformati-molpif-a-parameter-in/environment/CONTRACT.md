# Calibrated trajectory ensemble contract

## Integration and resources

Work in `/workspace`, offline, on two CPU cores in a 4096 MiB container. Python 3 runs in isolated mode with `/workspace` first on the import path. A fresh process imports `ScoreModel` from `core.models.model`, constructs it without arguments and calls `reconstruct(case)` once per case. Complete `interdependency_modeling(self, case)` and `sample(self, case, contacts, mass, bonds)`. Keep the entire original byte prefix of model.py through and including the opening parenthesis of `    def interdependency_modeling(`, both signatures, bridge.py and common.py unchanged. The prefix, bridge.py and common.py are digest checked. The verifier checks argument names and order. Additional local helpers and compiled code are allowed. Leave dependencies ready to use.

Keep ScoreModel a BFNBase subclass and retain the original reconstruction path, including GaussianSmearing and dispatch to both methods in order. The verifier also calls reconstruct on a subclass overriding both methods to check dispatch and contact propagation (maximum absolute discrepancy strictly below 1e−11). Only results returned via the supplied interface count. Use only the current case and local implementation resources. No external data, test discovery, verifier access, driver changes or cross-case inference.

The main worker has 500 seconds including startup, imports, all calls and array I/O, with peak RSS at most 3072 MiB. A second fresh worker has 60 seconds for 24 scored cases replayed in reverse relative order, with the same RSS and output bounds. Both times include process startup through exit. A separate dispatch probe has 45 seconds including imports and must pass through mass, bonds and the returned arrays unchanged. All work must finish successfully within the overall 600-second verification limit. Results must be deterministic and independent of case order. Replay requires the same integer particle multiset and float64 probability arrays agreeing to 1e−12 maximum absolute difference. Per case the four arrays together must serialize into at most 1,048,576 bytes as separate uncompressed .npy files with pickle disabled. The provided smoke check only tests shapes.

## Inputs

All dictionary values are NumPy arrays, float64 except the integer arrays indicated. Indices start at zero. There are L ligand atoms, N free atoms, H indexed trajectories, four ordered epochs and P rigid pocket centers. Support 2 ≤ N ≤ 14, N < L ≤ 80, 1 ≤ H ≤ 5, 1 ≤ P ≤ 24. The main worker receives 20 reference checks with calibrated measurements and four unlabelled acquisition regimes of 1,280 drifted scans each. The drifted scans are shuffled together. All evidence for one scan is contained in its case. Mask topology, geometry, timing, priors, noise, atom ordering, and rigid frames may vary.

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
| obs | N,3 | Recorded endpoint positions in normalized units |
| simplex | N,13 | Positive recorded type fractions, each row sums to one |
| restraint | N−1 | Signed noisy effective distances in Å between rows i and i+1 |
| sd | N−1 | Positive pre-truncation Gaussian scales in Å |
| readout | N | Integer noisy first-contact epoch codes 0 to 4 |
| load | N,9 or N,0 | Dimensionless detector loads in [−1,1], eight standards then the specimen |
| standard | N,8,16 or N,0,16 | Reference readings after subtraction of known standard values |
| noise | same as standard | Nominal standard deviations, zero for missing readings |

Write x[h,e,a] for atom a in epoch e of trajectory h, with xyz supplying the final epoch. Coordinates use a shared right-handed frame and supplied origin, absolute components below 100 Å, no alignment, recentering, clipping or periodicity. Distinct atoms within a frame have positive separation. Free atoms occupy indices 0 through N−1. All other atoms are clamped at identical positions across epochs and trajectories. The graph and kinds are common to every frame. Free atoms may form disconnected sites, including sites without free-free bonds.

## Instrument and estimation target

There are two time axes. Row i is the acquisition order of the endpoint scan. Epoch e describes the molecule's prior history. The detector response changes with i. It does not change the molecular trajectory.

Let O and Q be the unrecorded calibrated position and type measurements defined below. On the 20 reference checks all three standard-related arrays have an empty second dimension and obs = O, simplex = Q. On drifted scans N ≥ 7 and the instrument has a hidden 16-vector response D(i,z) at load z. Within each contiguous operating interval [a,b) the response is

    D(i,z) = level + (i − (a+b−1)/2) trend + z sensitivity.

One to three intervals of at least three rows cover the scan without gaps. The interval boundaries are common to all 16 channels. All coefficients can change abruptly at a boundary. The first three components are offsets in normalized position units. The remaining 13 are natural-log gains in type index order. For z = load[i,8] and d = D(i,z),

    obs[i] = O[i] + d[:3]
    simplex[i,k] = Q[i,k] exp(d[3+k]) / sum_j Q[i,j] exp(d[3+j]).

Each standard j in 0 through 7 measures D(i,load[i,j]) plus centered noise. Where noise[i,j,k] is positive, the nominal error is Gaussian with that standard deviation. Intermittent contamination inflates the standard deviation twelvefold, either for individual entries or for an entire standard. The two events do not compound. Missing entries have both noise and standard set to zero. Errors are independent conditional on the states and contamination flags. Standards and instrument changes carry no direct molecular information. Restraints, readout, times, geometry and pocket data are unaffected.

For scale, across regimes the zero-centered Gaussian coefficient standard deviations for level, trend and sensitivity are respectively 0.78, 0.06–0.14 and 0.48–0.65 in position channels and 3.5 times these in log gains. Missingness rates are 8–18%, individual contamination rates 3–7% and whole-standard contamination rates 2.5–5%. Realized counts fluctuate from scan to scan. The four scored populations pair early dwell with gradual drift, balanced dwell with a reset, late dwell with strong thermal drift, and split dwell with more dropout. Their exact mixtures, breakpoints, flags, coefficients and calibrated readings are withheld. No distribution over operating intervals is required to define the score.

The target is the posterior **given the calibrated measurements O and Q**, the measured restraints and the readout. The hidden reference uses the actual pre-drift readings of that scan. It does not use the sampled true assignment as a target. Drifted scans are evaluated statistically, without a per-entry accuracy cutoff against unavailable measurements.

## Calibrated observation law

Condition on the supplied structural data, durations, prior, scales and time. Draw h from prior and independently draw a uniform bijection A from observed rows to free atoms. One h and one A apply to all epochs and modalities. There are no missing rows. Given h,A, the calibrated measurements are independent across rows, links and modalities. There is no extra energy factor. Every trajectory index counts separately even for identical coordinates.

Let v = 0.009 raised to t. Use the supplied time and continuous densities, including very small positive fractions.

* O[i] is isotropic Gaussian with mean (1−v) x[h,3,A[i]] / scale and variance v per component.
* Q[i] is Dirichlet with concentration v/13 in every channel plus 1−v in channel kinds[A[i]].
* For link i let d[e] be the Euclidean separation of A[i] and A[i+1] in epoch e. Its effective distance is (sum over e of dwell[e] d[e]^(−6))^(−1/6). restraint[i] is this distance plus sd[i] times a standard normal conditioned on the inclusive interval [−2.5,2.5]. Values outside that standardized residual interval have zero likelihood. There is at least one supported joint outcome.
* For each atom a and center p, the dimensionless contact rate C[h,e,a,p] is exp(−0.5 (||x[h,e,a]−pocket[p]||−3.5)²), using Å and no cutoff. For a fixed h,a write λ[e] = sum over p of C[h,e,a,p]. The atom is initially uncontacted with S[0]=1. First contact is absorbing. Its uncontacted fraction evolves as S[e+1] = S[e] exp(−dwell[e] λ[e]). The probability J[h,e,a,p] of first contact at epoch e with center p is (S[e]−S[e+1]) C[h,e,a,p] / λ[e], zero if λ[e]=0. The remaining probability S[4] denotes no contact. Centers compete for each atom separately.
* For a=A[i], the latent code has probabilities sum over p of J[h,e,a,p] for codes e=0,1,2,3 and S[4] for code 4. With probability 0.70 readout[i] reports the latent code and with probability 0.30 it reports a uniform code among all five, including the true code. The latent contact event is integrated out in the observation law.

## Outputs and invariants

All cases require the following conservation checks with absolute tolerance 2e−6 per scalar. Write w[h] = sum_a mass[h,0,a]. The sum of w is one. Each row sum and each column sum of mass[h] equals w[h]. The bond matrix is symmetric with zero diagonal. Its total equals the sum of the free-free adjacency G = graph[:N,:N]. Its row sums equal mass.sum(axis=0) @ G.sum(axis=1).

1. `interdependency_modeling(case)` returns `(mass, bonds)`. Each entry must be finite float64 in [−1e−9,1+1e−9] on all cases. On calibrated reference checks only, each entry must also agree with its posterior probability to absolute error at most 2e−6. mass[h,i,a] of shape (H,N,N) estimates the joint probability of trajectory h and A[i]=a. bonds[i,j] of shape (N,N) estimates the probability of graph[A[i],A[j]]=1, including both orders and a zero diagonal.
2. `sample(case, contacts, mass, bonds)` receives those arrays and contacts of shape (H,L,P) equal to C at epoch 3. Return integer arrays `(poses, labels)` of shapes (8,) and (8,N). Particle s selects h=poses[s] in [0,H) and A=labels[s], a permutation of 0 through N−1. **Every link of every particle must satisfy the distance support bound above.** Each particle represents the entire indexed history, preserving all atoms, types, covalent edges, anchored geometry and stereochemistry. No time splicing, relabeling between epochs, reflections or coordinate edits are allowed. Particle order is immaterial, duplicates count with multiplicity and all eight weights are 1/8. There is no tie preference.

The driver applies np.asarray to the four results.

## Quantitative grading

For a draw (h,A) use all entries of the following arrays.

* X[i] = x[h,3,A[i]] in Å.
* Y[i] is the 13-component one-hot vector for kinds[A[i]].
* B[i,j] = graph[A[i],A[j]] over all ordered free pairs.
* R[i,p] = C[h,3,A[i],p].
* F[i,k,e,p] = Y[i,k] J[h,e,A[i],p] for all 13 channels k and epochs 0 through 3. J here describes a new independent exposure of the same trajectory. The no-contact code contributes no separate component.

For each observable Z let μZ be its calibrated posterior mean, pZ its arithmetic mean over the eight returned histories, and dZ its dense estimate. For B use dB = bonds. For X, Y, R and F, dZ at row i is the sum of its row values for (h,a) weighted by mass[h,i,a] over h and a. Evaluate products on whole histories before averaging. All norms sum over every component with no alignment or centering.

For X, B, R and F use LZ(u) = ||u − μZ||². For Y define Dq as the Dirichlet law with concentrations 0.64 q + 0.36/13 (scalar broadcast) and use LY(u) = sum_i KL(Du[i] || DμY[i]) in natural logarithms. Evaluate the Dirichlet laws from the supplied rows without renormalization. For every axis let VZ = max(1e−8, E[LZ(Z)]) under the calibrated posterior.

The first-contact audit also measures uncertainty over trajectory and atom identity. Write M for the calibrated target mass. For F set U = 0.15 ||mass − M||² and W = 0.05 sum over h,i,a of M[h,i,a](1−M[h,i,a]). For every other axis U = W = 0. Each drifted case contributes the following root error per axis, with floor coefficient f from the table.

    sqrt( max(0, LZ(pZ) + 3 LZ(dZ) + U) / max(N f, VZ + W) )

Average these case errors equally within each population. The pooled score is the arithmetic mean of its four population means. The 20 reference checks contribute only hard checks. Each ceiling is inclusive with no rounding or extra tolerance.

| Error | f | Pooled | Early | Balanced | Late | Split |
|---|---:|---:|---:|---:|---:|---:|
| Coordinate X | 0.04 | 0.1415 | 0.1285 | 0.1450 | 0.1455 | 0.1530 |
| Type Y | 0.1 | 0.1630 | 0.1560 | 0.1660 | 0.1660 | 0.1710 |
| Bond B | 0.025 | 0.1710 | 0.1660 | 0.1730 | 0.1730 | 0.1790 |
| Contact R | 0.015 | 0.1545 | 0.1450 | 0.1580 | 0.1570 | 0.1650 |
| First contact F | 0.003 | 0.0845 | 0.0855 | 0.0850 | 0.0725 | 0.0975 |

Reward is 1 only if every hard check, all five pooled ceilings and all twenty population ceilings pass. Otherwise reward is 0.
