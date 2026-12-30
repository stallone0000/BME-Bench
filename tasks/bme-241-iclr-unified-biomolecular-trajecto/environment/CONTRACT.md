# Conditional trajectory decoder

## Deliverable and execution

Implement the existing method `INTERP_MATCHER.recover(ref, bank, y0, yt, t, sigma, mask)` in `interpolant_matcher.py`. Keep every byte before the indented `def recover` line unchanged. Keep the singleton as an instance of the provided class. Do not replace, patch or shadow any supplied operator. Only recover is editable within the class. You can add functions below the method or import your own Python modules from /workspace. Keep decoder.py and geometry.py byte-for-byte unchanged. The verifier imports the method in a persistent Python 3 process with /workspace on the import path. There is no command-line entry point for submissions.

Each call is independent. Work only with its arguments, the provided operators and installed libraries. No cross-call learning, network, verifier access, seed reconstruction or changes to the runtime or harness. Treat inputs as read-only. Reserve standard input and standard output for the harness. Any diagnostics must go to standard error. Return deterministic results. A repeated case after intervening calls must reproduce both fields with maximum absolute component differences at most 1e-9 each. The entire verification including startup and scoring has 600 seconds on two CPU cores. Peak resident memory of the verifier process including your code must stay at or below 3072 MiB. Do all computation in this process. The verifier evaluates all cases and repeats one for determinism. The image includes NumPy, SciPy and PyTorch. No GPU or external data is needed.

## Physical system

Each case represents a new four-chain assembly of rigid alpha helices with 13 Cα positions per chain. All arrays use zero-based indexing. Site 13c+j is residue j of chain c in fixed sequence order. No matching, chain swaps or residue permutations are allowed. All positions are row vectors (x,y,z) in right-handed Cartesian coordinates in Å, with ordinary Euclidean distances, no periodic box and no implicit rescaling. Proper rotations and translations act as xR+b. Coordinates in a given frame share a common origin.

The assembly has three dominant collective degrees of freedom. Their effects on the different helices include correlated translations, tilts and axial rotations. Small independent thermal motions are superposed. The underlying motion has inertia and damping, with changing stiffness and occasional shifts of equilibrium. The collective motions, kinetics and corruption patterns are unknown. Each case supplies static conformations covering these collective modes in the resting state. Their order and density do not describe the time series. The reference sets a coordinate convention and geometry. It need not be visited during the trajectory.

In the moving assembly, a single helix at a time can undergo a reversible screw displacement on top of its collective and thermal motion. Neither ref nor bank includes this excited state. Episodes last several records. The active chain, sign, amplitude and dwell times are unknown. The displacement is a signed translation of roughly 2–3.5 Å along the current helix axis together with a right-handed rotation of roughly 0.1–0.18 radians per signed Å about that axis through the helix centroid. The axis follows increasing residue index and is proportional to the sum of (j−6) times position j over the 13 residues. Motion is measured relative to the evolving resting conformation. The excursion does not accumulate each step. These are sampled conformations with no requirement on the path between samples.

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

Record k spans physical times 100k ps to 100(k+1) ps. Its target G[k] is the clean endpoint **in record k's own frame**. The start of k+1 is the same physical conformation as the end of k, expressed under a new unknown proper rigid transform. Within a record the same transform applies to the start and endpoint. The clean start and endpoint each have the same all-site centroid b[k] within a record. The encoder and bridge noises are fresh for every record. Interpolation time t[k] is local to that transition and is unrelated to the physical step interval. The whole sequence may be used offline. No record precedes 0 or follows F−1. There are no cyclic boundaries or padding.

## Acquisition

The following operations are in order. They describe the measurement model. Only the arrays above are available.

1. Before detector distortion the encoder adds independent isotropic Gaussian noise with variance 0.5 Å² per component to the clean start. Sparse site outliers can disturb this encoder draw A.
2. Conditional on A and G the intermediate draw is (1−t)A + tG plus independent Gaussian noise with standard deviation sigma times sqrt(t(1−t)) per component. Additional sparse outliers can affect this intermediate alone. Point disturbances can be several Å and reach 13 Å.
3. A registration fault can translate one entire chain in both draws by the same vector for a record. A second fault can persist for several records, displacing a chain along its axis by about 2–3.5 Å in both draws without the accompanying spin. These faults can overlap each other and real excursions.
4. An unknown positive three-component gain g[k] in detector axes acts on **both** draws. Each vector x becomes b[k] + g[k] ⊙ (x−b[k]), with componentwise multiplication. Gains are between 0.82 and 1.18. They persist across blocks of records despite changing poses and can jump independently of the molecular dynamics. G is always the physical endpoint before any acquisition errors or gain.
5. Missing entries in both resulting arrays y0 and yt are set to the zero vector. Only mask indicates absence. Every scored case contains gaps of consecutive records with a whole chain missing. At least three chains retain observations in each record. No error or state labels are supplied.

## Result and final update

Return a Python tuple (v, den) of two finite float64 NumPy arrays with shape (F,N,3). The velocity v is the displacement in Å from the recorded y0 to the estimated endpoint over one unit of interpolation time. The dimensionless den represents the corresponding standardized residual. All sites require both fields. Use the supplied zero vectors as origins in this output convention even for missing sites.

Field consistency requires each component of den to agree with `expectation_on_den(yt, y0, y0+v, t, sigma)` on the provided matcher to absolute tolerance 1e-7, zero relative tolerance. Scoring uses the fixed update

    P = yt + (1-t) * INTERP_MATCHER.drift(v, den, t, sigma)

Both the field check and the updated P must also agree with independent evaluations of the unchanged operators at absolute tolerance 1e-7, zero relative tolerance. There is no additional randomness, diffusion step, alignment or relaxation before the physical checks. P must be finite with all component magnitudes at most 10000 Å. Every distinct pair of sites in every frame must be at least 3.0 Å apart. Consecutive residues within each chain must also be at most 4.19 Å apart. No bond joins two chains.

Each chain must remain a proper rigid copy of its own reference, including handedness. For each predicted chain independently, center it and its reference at their respective 13-site means. In float64 let U, s, Vt = svd(reference_centered.T @ predicted_centered). Set R = U diag(1,1,sign(det(U @ Vt))) Vt. The maximum, over every site, chain and frame, of the Euclidean norm of reference_centered @ R minus predicted_centered must be at most 1e-5 Å.

## Scores

Compute five errors for each case. A mean distance is the arithmetic mean of Euclidean lengths of individual 3-vectors. All sites in the specified set have equal weight. For each record k, align P[k] and G[k] separately to ref over all 52 sites, with equal weights, a proper rotation and free translation. Use the first return value of `geometry.kabsch_numpy(frame, ref)` including its float32 rounding. Promote the results to float64 before any further operations. Call the aligned truth T and the aligned prediction minus T the error E. Use the original unrounded float64 coordinates for unaligned calculations.

For any aligned array X define L(X,k,c) as the arithmetic mean over sites i in chain c of the Euclidean length of X[k+2,i] − X[k,i]. Form the 568 pairs (k,c) for k=0 through 141 and c=0 through 3. Sort by increasing L(T,k,c), breaking ties by increasing k then increasing c. The last 114 pairs are fast, the first 284 are quiet. Use the same sets for the predicted motion error. The middle pairs contribute to the other scores as usual.

For each (k,c) where all 13 mask entries for c are false at k, define the unit vector u as the normalized sum over j=0 through 12 of (j−6) T[k,13c+j]. The transverse error of a site in that chain and frame is E[k,i] − (E[k,i] · u)u.

| Error | Case definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Observation frame (Å) | Mean distance of P−G over all records and sites | 0.446 | 0.470 |
| Fast motion (Å) | Mean L(E,k,c) over fast pairs | 0.355 | 0.369 |
| Quiet motion (Å) | Mean L(E,k,c) over quiet pairs | 0.190 | 0.195 |
| Contact disagreement | Fraction of (k,i,j) with i<j from different chains where strict distance <10 Å differs between P and G | 0.00591 | 0.00613 |
| Chain gaps (Å) | Mean length of the transverse errors over all sites of all fully missing chains and records | 0.324 | 0.329 |

Contact distances use the original unaligned frames. Equality at 10 Å is a noncontact. Count each unordered pair once per record, including pairs with missing readouts. There is no threshold rounding, tie band, time interpolation or optimization of the frame lag.

There are six hidden regimes of 64 independent cases each. For each error the regime value is the arithmetic mean of its 64 case values. The pooled value is the arithmetic mean of the six regime values. The determinism repeat does not enter these means. A score of 1 requires all interface, execution and geometry checks to pass, every pooled value at or below its pooled ceiling and every regime value at or below its regime ceiling. All other submissions score 0.
