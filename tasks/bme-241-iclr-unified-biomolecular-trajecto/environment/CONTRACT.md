# Conditional trajectory decoder

## Deliverable and execution

Implement the existing method `INTERP_MATCHER.recover(ref, bank, y0, yt, t, sigma, mask)` in `interpolant_matcher.py`. Keep every byte before the indented `def recover` line unchanged. Keep the singleton as an instance of the provided class. Do not replace, patch or shadow any supplied operator. Only recover is editable within the class. Keep exactly the supplied methods, in order, with no other statements in the class except docstrings. Use the provided singleton declaration unchanged. You can add functions below the method or import your own Python modules from /workspace. Keep decoder.py and geometry.py byte-for-byte unchanged. The verifier imports the method in a persistent Python 3 process with /workspace on the import path. There is no command-line entry point for submissions.

Each call is independent. Work only with its arguments, the provided operators and installed libraries. No cross-call learning, network, verifier access, seed reconstruction or changes to the runtime or harness. Treat inputs as read-only. Reserve standard input and standard output for the harness. Any diagnostics must go to standard error. Return deterministic results. A repeated case after intervening calls must reproduce both fields with maximum absolute component differences at most 1e-9 each. The entire verification including startup and scoring has 600 seconds on two CPU cores. Peak resident memory of the verifier process including your code must stay at or below 3072 MiB. Do all computation in this process. The verifier evaluates all cases and repeats one for determinism. The image includes NumPy, SciPy and PyTorch. No GPU or external data is needed.

## Physical system

Each case represents a new four-chain assembly of rigid alpha helices with 13 Cα positions per chain. All arrays use zero-based indexing. Site 13c+j is residue j of chain c in fixed sequence order. No matching, chain swaps or residue permutations are allowed. All positions are row vectors (x,y,z) in right-handed Cartesian coordinates in Å, with ordinary Euclidean distances, no periodic box and no implicit rescaling. Proper rotations and translations act as xR+b. Coordinates in a given frame share a common origin.

The assembly has three dominant collective degrees of freedom. Their effects on the different helices include correlated translations, tilts and axial rotations. Small independent thermal motions are superposed. The underlying motion has inertia and damping, with changing stiffness and occasional shifts of equilibrium. The collective motions, kinetics and corruption patterns are unknown. Each case supplies static conformations covering these collective modes in the resting state. Their order and density do not describe the time series. The reference sets a coordinate convention and geometry. It need not be visited during the trajectory.

On top of collective and thermal motion the assembly undergoes reversible switches. Each case contains two single-helix excursions and two concerted excursions of two distinct helices. A concerted pair enters and exits together, with opposite signs and potentially different amplitudes and pitches. Episodes do not overlap. Neither ref nor bank includes these excited states. A case contains four episodes, each spanning 6–13 consecutive sampled conformations, with at least five resting samples between episodes. The initial and final conformations are resting. The active chains, signs, amplitudes and dwell times are unknown. The displacement is a signed translation of magnitude 2.15–3.40 Å along the current helix axis together with a right-handed rotation of 0.11–0.175 radians per signed Å about that axis through the helix centroid. The axis follows increasing residue index and is proportional to the sum of (j−6) times position j over the 13 residues. Motion is measured relative to the evolving resting conformation. Each helix’s signed displacement and pitch stay constant within its episode. The excursion does not accumulate each step. The clean assembly is recentered as a whole after these motions. These are sampled conformations with no requirement on the path between samples.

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
3. Both draws can share registration errors. An isolated fault shifts one chain by a common vector of length 2.5–6.2 Å for one record. Persistent faults last 6–13 records on one chain and can include a spin. Each applies the same rigid transformation to both draws in each affected record. Let u be the increasing-index axis of the **clean endpoint** chain and m its clean endpoint centroid in that record. Rotate about the line through m parallel to u by p·s radians (right-handed), then translate by s·u. Signed s has magnitude 2.15–3.40 Å. Pitch p is zero or 0.105–0.18 rad/Å. The parameters s and p persist across the fault. Apply isolated faults first, then persistent faults in generation order if they overlap. A fault may coincide with genuine motion. The assembly is not recentered after faults.
4. Let A′ and C′ be the registered encoder and intermediate draws from steps 1–3. Before masking, the recorded row vectors are

       y0 = b + (A′ − b) H
       yt = b + (C′ − b) H D + h

   Here b is the record's common clean centroid. H is symmetric positive definite with eigenvalues in [0.82,1.18] and arbitrary principal axes. D is the product of a symmetric positive definite stretch (eigenvalues in [0.89,1.11], arbitrary axes) followed by a proper rotation of 0.07–0.23 radians about an unknown axis. The translation h has length 0.6–2.6 Å. H and the pair (D,h) are constant in detector coordinates over separate, independently partitioned blocks. Each partition has 3–5 blocks of at least 18 records. The clean physical endpoint G precedes both calibrations and all errors.
5. Missing sites are set to zero in both resulting arrays. Only mask indicates absence. Each case has consecutive whole-chain gaps lasting 6–16 records, with at most one fully missing chain per record. Other chains retain at least nine sites each. Participating helices retain observations on entry, during the excursion and on exit. Sparse outliers occur on either draw with site probabilities up to 0.04 per draw. The distributions of interpolation time, noise, calibration changes, registration errors, gaps, bank density and kinetics can differ between regimes. No state, error or regime labels are supplied.

## Result and final update

Return a Python tuple (v, den) of two finite float64 NumPy arrays with shape (F,N,3). The velocity v is the displacement in Å from the recorded y0 to the estimated endpoint over one unit of interpolation time. The dimensionless den represents the corresponding standardized residual. All sites require both fields. Use the supplied zero vectors as origins in this output convention even for missing sites.

With g = sigma·max(0.1, sqrt(t(1−t))), the required den is (yt − t·(y0+v) − (1−t)·y0)/g and the drift is v + (0.5·sigma²·(1−2t)/g)·den − (0.5·sigma²/g)·den. All operations broadcast by record. Field consistency requires each component of den to agree with `expectation_on_den(yt, y0, y0+v, t, sigma)` on the provided matcher to absolute tolerance 1e-7, zero relative tolerance. Scoring uses the fixed update

    P = yt + (1-t) * INTERP_MATCHER.drift(v, den, t, sigma)

Both the field check and the updated P must also agree with independent evaluations of the unchanged operators at absolute tolerance 1e-7, zero relative tolerance. There is no additional randomness, diffusion step, alignment or relaxation before the physical checks. P must be finite with all component magnitudes at most 10000 Å. Every distinct pair of sites in every frame must be at least 3.0 Å apart. Consecutive residues within each chain must also be at most 4.19 Å apart. No bond joins two chains.

Each chain must remain a proper rigid copy of its own reference, including handedness. For each predicted chain independently, center it and its reference at their respective 13-site means. In float64 let U, s, Vt = svd(reference_centered.T @ predicted_centered). Set R = U diag(1,1,sign(det(U @ Vt))) Vt. The maximum, over every site, chain and frame, of the Euclidean norm of reference_centered @ R minus predicted_centered must be at most 1e-5 Å.

## Scores

Compute five errors for each case. A mean distance is the arithmetic mean of Euclidean lengths of individual 3-vectors. All sites in the specified set have equal weight. For each record k, align P[k] and G[k] separately to ref over all 52 sites, with equal weights, a proper rotation and free translation. Use the first return value of `geometry.kabsch_numpy(frame, ref)` including its float32 rounding. Promote the results to float64 before any further operations. Call the aligned truth T and the aligned prediction minus T the error E. Use the original unrounded float64 coordinates for unaligned calculations.

For any aligned array X define L(X,k,c) as the arithmetic mean over sites i in chain c of the Euclidean length of X[k+2,i] − X[k,i]. Form the 568 pairs (k,c) for k=0 through 141 and c=0 through 3. Sort by increasing L(T,k,c), breaking ties by increasing k then increasing c. The last 64 pairs are fast, the first 284 are quiet. Use the same sets for the predicted motion error. The middle pairs contribute to the other scores as usual.

For each (k,c) where all 13 mask entries for c are false at k, define the unit vector u as the normalized sum over j=0 through 12 of (j−6) T[k,13c+j]. The transverse error of a site in that chain and frame is E[k,i] − (E[k,i] · u)u.

| Error | Case definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Observation frame (Å) | Mean distance of P−G over all records and sites | 0.405 | 0.422 |
| Fast motion (Å) | Mean L(E,k,c) over fast pairs | 0.323 | 0.322, 0.326, 0.333, 0.350, 0.318, 0.369 |
| Quiet motion (Å) | Mean L(E,k,c) over quiet pairs | 0.185 | 0.191 |
| Contact distance (Å) | Mean absolute difference of the P and G site distances over all (k,i,j) with i<j from distinct chains where at least one distance is strictly below 10 Å | 0.244 | 0.253 |
| Chain gaps (Å) | Mean length of the transverse errors over all sites of all fully missing chains and records | 0.298 | 0.310 |

Contact distances use the original unaligned frames. Equality at 10 Å is a noncontact. If the union of contacts for the entire case is empty its error is zero. Count each unordered pair once per record, including pairs with missing readouts. There is no threshold rounding, tie band, time interpolation or optimization of the frame lag.

The six fast-motion limits are in regime order R0 through R5. Each applies only to its own regime. Other regime limits apply uniformly. Regime membership is hidden and is never an input. There are six hidden regimes of 32 independent cases each. For each error the regime value is the arithmetic mean of its 32 case values. The pooled value is the arithmetic mean of the six regime values. The determinism repeat does not enter these means. A score of 1 requires all interface, execution and geometry checks to pass, every pooled value at or below its pooled ceiling and every regime value at or below its regime ceiling. All other submissions score 0.
