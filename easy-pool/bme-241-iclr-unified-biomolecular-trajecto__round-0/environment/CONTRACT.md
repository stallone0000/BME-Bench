# Conditional trajectory decoder

## Deliverable and execution

Implement the existing method `INTERP_MATCHER.recover(ref, bank, y0, yt, t, sigma, mask)` in `interpolant_matcher.py`. Keep every byte before the indented `def recover` line unchanged. Keep the singleton as an instance of the provided class. You can add functions below the method or import your own Python modules from /workspace. Keep decoder.py and geometry.py byte-for-byte unchanged. The verifier imports the method in a persistent Python 3 process with /workspace on the import path. There is no command-line entry point for submissions.

Each call is independent. Work only with its arguments, the provided operators and installed libraries. No cross-call learning, network, verifier access, seed reconstruction or changes to the runtime or harness. Treat inputs as read-only. Reserve standard input and standard output for the harness. Any diagnostics must go to standard error. Return deterministic results. The entire verification including startup and scoring has 600 seconds on two CPU cores. Keep total memory within 3 GiB. The image includes NumPy, SciPy and PyTorch. No GPU or external data is needed.

## Physical system

Each case represents a new four-chain assembly of rigid alpha helices with 13 Cα positions per chain. All arrays use zero-based indexing. Site 13c+j is residue j of chain c in fixed sequence order. No matching, chain swaps or residue permutations are allowed. All positions are row vectors (x,y,z) in right-handed Cartesian coordinates in Å, with ordinary Euclidean distances, no periodic box and no implicit rescaling. Proper rotations and translations act as xR+b. Coordinates in a given frame share a common origin.

The assembly has three dominant collective degrees of freedom. Their effects on the different helices include correlated translations, tilts and axial rotations. Small independent thermal motions are superposed. The underlying motion has inertia and damping, with changing stiffness and occasional shifts of equilibrium. The collective motions, kinetics and corruption patterns are unknown. Each case supplies independent static conformations covering the same modes. Their order and density do not describe the time series. The reference sets a coordinate convention and geometry. It need not be visited during the trajectory.

## Arguments

All numerical arrays are float64. The scored cases have F=144 transitions, N=52 sites and B=256 static samples. The interface smoke uses F=B=4 with a degenerate ensemble. It checks only that decoding runs and produces finite coordinates.

| Argument | Shape or type | Meaning |
|---|---|---|
| ref | (N,3) | Reference assembly in the canonical frame |
| bank | (B,N,3) | Static samples superimposed on ref over all sites |
| y0 | (F,N,3) | Recorded encoder coordinates |
| yt | (F,N,3) | Recorded intermediate coordinates |
| t | (F,1,1) | Dimensionless interpolation times, strictly between 0.09 and 0.91 |
| sigma | Python float | Positive diffusion amplitude in Å, at most 1 |
| mask | (F,N) bool | True where both recorded vectors are present |

Record k spans physical times 100k ps to 100(k+1) ps. Its target G[k] is the clean endpoint **in record k's own frame**. The start of k+1 is the same physical conformation as the end of k, expressed under a new unknown proper rigid transform. Within a record the same transform applies to the start and endpoint. The encoder and bridge noises are fresh for every record. Interpolation time t[k] is local to that transition and is unrelated to the physical step interval. The whole sequence may be used offline. No record precedes 0 or follows F−1. There are no cyclic boundaries or padding.

For intact entries the encoder adds isotropic Gaussian noise with variance 0.5 Å² per component to the start. The intermediate sample has mean (1−t)y0+tG conditional on the encoder draw and endpoint, with independent Gaussian noise of standard deviation sigma times sqrt(t(1−t)) per component. A sparse subset of encoder coordinates can be disturbed before that sample is drawn. Additional outliers may affect the intermediate readout alone. A transient registration error can also displace one entire helix by a shared translation in both readouts. No error labels are supplied. Missing sites have both readouts set to the zero vector after all other operations. Only mask indicates absence. A full chain can be missing for consecutive records. Every scored case contains such gaps.

## Result and final update

Return a Python tuple (v, den) of two finite float64 NumPy arrays with shape (F,N,3). The velocity v is the displacement in Å from the recorded y0 to the estimated endpoint over one unit of interpolation time. The dimensionless den represents the corresponding standardized residual. All sites require both fields. Use the supplied zero vectors as origins in this output convention even for missing sites.

Field consistency requires each component of den to agree with `expectation_on_den(yt, y0, y0+v, t, sigma)` on the provided matcher to absolute tolerance 1e-7, zero relative tolerance. Scoring uses the fixed update

    P = yt + (1-t) * INTERP_MATCHER.drift(v, den, t, sigma)

There is no additional randomness, diffusion step, alignment or relaxation before the physical checks. P must be finite with all component magnitudes at most 10000 Å. Every distinct pair of sites in every frame must be at least 3.0 Å apart. Consecutive residues within each chain must also be at most 4.19 Å apart. No bond joins two chains.

## Scores

Compute the following five errors separately for each case. RMS of an array of 3-vectors is the square root of the arithmetic mean of their squared Euclidean norms. All sites and frames in a specified set have equal weight. For each k separately let E[k] be the difference between the aligned P[k] and aligned G[k]. Each alignment is to ref on all 52 sites with equal weights, proper rotation only and free translation. The first return value of `geometry.kabsch_numpy(frame, ref)` defines the result including SVD conventions and float32 rounding. Promote both aligned arrays back to float64 before subtracting. Use unrounded float64 coordinates for all unaligned calculations.

| Error | Definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Observation frame (Å) | RMS of P−G | 0.413 | 0.459 |
| Internal structure (Å) | RMS of E | 0.156 | 0.165 |
| Motion (Å) | RMS of E[k+3]−E[k] for k from 0 through F−4 inclusive, all sites | 0.201 | 0.216 |
| Contact disagreement | Fraction of (k,i,j) with i<j from different chains where strict distance <10 Å differs between P and G | 0.00429 | 0.00473 |
| Chain gaps (Å) | RMS of E over all sites of all (k,c) with all 13 mask entries false for that chain in that frame | 0.180 | 0.195 |

Contact distances use the original unaligned frames. Equality at 10 Å is a noncontact. Count each unordered pair once, including pairs with missing readouts. There is no threshold rounding, tie band, time interpolation or optimization of the frame lag.

There are 12 regimes of 10 cases each. For each error, the regime value is the arithmetic mean of the ten case errors and the pooled value is the arithmetic mean of the twelve regime values. Compute RMS before these averages. A score of 1 requires valid outputs and geometry throughout, every pooled value at or below its ceiling, and every regime value at or below its regime ceiling. All other submissions score 0.
