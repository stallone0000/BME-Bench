# Recording and scoring contract

## Execution

Use Python 3 on CPU with two cores and at most 3 GiB total memory including the harness. The full verifier has 900 seconds. Memory is the sum of peak resident sizes of the two workers and verifier, capped at 3072 MiB. The verifier sets OpenBLAS, MKL, Torch and OpenMP to one thread each. A worker response must arrive within 45 seconds after the request is written. Do not launch other processes. Work offline. Keep the workspace and worker temporary directories unchanged during verification. Importing installed packages and local Python modules is allowed. Implement these instance methods in the existing classes after their respective `# BEGIN SUBMISSION` markers. Keep the marker lines, preceding bytes, `engine.py` and `worker.py` unchanged. You may add helpers there or in new local Python modules. Keep imports needed by your extensions below the markers or inside methods.

* `model.PCAEmbedder.encode_views(self, spec, views)` returns `code` of shape (P,512).
* `gaussian_diffusion.GaussianDiffusion.condition(self, spec, code, x, t)` returns `eps, (S, L, H)` of shapes (P,C,K), (P,D,D), (P-1,D,D), (P,5,5), respectively.

All returned arrays must be finite NumPy float64. Inputs are read-only by contract. Real inputs are NumPy float64, index arrays are signed integers, masks are boolean and t is a Python integer. The two methods run in separate persistent Python processes. Both receive the same calibration dictionary by value. Only code is transmitted from the first method to the second. Use it as a numeric representation, without bit packing or hidden channels. Calls must be deterministic functions of their arguments. Repeated outputs must match within 1e-12 maximum absolute difference, even after unrelated calls. A code may be reused with different target inputs. No cross-record adaptation, worker communication, file I/O for data, stdout writes, inspection of tests, random stream reconstruction or harness changes. The verifier supplies all arrays. There is no file submission protocol.

## Coordinates

A scored record comprises P=30 consecutive patches of 200 samples each at 200 Hz, C=8 electrodes in supplied order, V=3 simultaneous views, K=20 temporal coordinates, D=12 source coordinates and R=4 nuisance coordinates. Interface and calibration records may have any 2 ≤ P ≤ 30. Indices start at zero. Patch p, sample i is at p+i/200 seconds. Patch endpoints are exclusive on the right, with no overlap. Use the full recording including future patches. No data crosses recording boundaries. All random draws below are independent unless conditioned or shared as stated. Normal distributions use variance or covariance as second parameter.

The following arrays are entries of `spec`. All matrices act on column vectors unless indices explicitly specify otherwise. A flattening uses C order, last index fastest.

## Neural activity and contact states

The recording has two clocks. Label a is the neural regime and b is the acquisition configuration. Each ranges from 0 to 3. Each clock has an integer remaining length including the current patch. All probability tables are supplied, with no unknown parameters.

* `start[4,4]` is a joint probability table for the initial (a,b).
* `duration[2,4,4,5]` gives probabilities of lengths 1 through 5 along its final axis. The initial lengths are independently drawn from rows [0,a,b] and [1,b,a].
* `jump[2,4,4,4]` gives next-label probabilities. At a patch boundary, a length above one decreases by one and its label stays fixed. If the neural length was one, draw a new label A from [0,a,b] of jump and its full length from [0,A,b] of duration. If the contact length was one, draw B' from [1,b,a] of jump and its length from [1,B',a] of duration. Both renewals use the **old** opposite label, including on simultaneous expiry. The draws of the two clocks are conditionally independent. The final patch has no expiry requirement or terminal weight.
* Renewal means expiry and reinitialization, even if the new label equals the old one. Probability tables may have zeros. No paths, labels, or remaining lengths are observed.

## Activity episodes and motion

An activity episode starts at patch zero and at every patch immediately after either or both clocks expire. Age is zero at its start and increases by one per uninterrupted boundary. The age cannot exceed four. Before each reset the outgoing episode can change the front end as specified below. The reset discards the previous continuous state even when a label repeats.

The standardized joint state h[p] has 16 components. At an episode start draw a fresh N(0,I₁₆). If neither clock expires after p, let k be the age at p and A = `drift[a,b,k]` from `drift[4,4,4,16,16]`. Then

    h[p+1] = A h[p] + ξ[p],     ξ[p] ~ N(0, I₁₆ − A Aᵀ).

All singular values of A are below one. Innovation draws are conditionally independent given the clocks, independent of reset draws, comparator jitter, digital errors, independent contact flip draws and measurement noises. A can mix neural and artifact components in both directions. Nothing resets at a missing sample or patch. No observation of h is supplied.

`prior[4,D,D]` contains positive definite neural covariances. Let Cₐ be the lower triangular Cholesky factor with positive diagonal satisfying Cₐ Cₐᵀ = prior[a]. The source s[p] is Cₐ times the first D components of h[p]. The artifact vector u[p] consists of the last R components of h[p].

## Front-end memory and recovery

Two hidden binary variables are fixed throughout an episode. Polarity e initially has distribution `relay[4,4,2]` at [a,b,:], independent of initial lengths given labels. Bank d initially equals zero. One denotes transfer to the backup lead bank. This transfer is irreversible for the rest of the recording. Neither variable is observed.

At **every** boundary that starts a new episode, perform the following once, including on simultaneous expiry, repeated labels and neural-only expiry. Let a,b be the outgoing labels, r the outgoing episode's first patch and n its full length. The differential and overload monitors read the standardized state upstream of both lead banks. Their joint reading is

    U = (sum over k = 0,...,n−1 of monitor[a,b,k] @ h[r+k]) / sqrt(n) + η
    η ~ N(0, jitter[a,b]).

Here `monitor[4,4,5,2,16]` contains age-specific sensitivities and `jitter[4,4,2,2]` contains positive definite covariances. Jitter is drawn independently at each such boundary. Both monitors integrate through receiver outages. They share the same realized states as the measurements.

For l=0,1, bit w[l] is one if U[l] > threshold[a,b,l] and zero otherwise, with `threshold[4,4,2]`. With probability 0.02 replace **both bits together** by a pair of independent fair bits. Otherwise retain both. This digital error event and replacement draws are independent of everything else. If the contact clock expired, let f be an independent Bernoulli draw with probability `flip[4,4,4]` at [a,b,B'] where B' is the newly drawn contact label. Otherwise f=0. The new state is

    e_new = (e + w[0] + f) mod 2
    d_new = max(d, w[1]).

These updates affect only the next and subsequent episodes. The monitor readings, bits and contact flip are hidden. The labels and lengths follow the original clock rules regardless of the readings. Without a renewal, both front-end variables persist. There is no observation or additional conditioning event after patch P−1.

## Target branch

`basis[K,200]` is the orthonormal temporal basis from an independent calibration recording. `B[C,K,D]` has orthonormal columns when flattened to (C K,D). Each column has zero electrode sum at every temporal coordinate. In normalized units the clean target is z[p,c,k] = sum over d of B[c,k,d] s[p,d]. The normalized waveform is Y[p] = z[p] @ basis. The physical scalp voltage is 10 Y in microvolts with zero intercept. No per-target standardization, sign adjustment, or channel reordering is applied. All masks and interference are confined to the other branch.

The target input x has shape (P,C,K). Every entry is Gaussian with mean sqrt(q) times the corresponding clean z and variance 1-q. Conditional on z these perturbations are independent across all coordinates and independent of the source branch. The entire record shares one index 0 <= t < 1000. q is `self.alphas_cumprod[t]` for the supplied schedule (linear beta from 0.0001 to 0.02 inclusive over 1000 entries, cumulative product of one minus beta through t inclusive). Index 0 includes the first perturbation. There are no other observations of this target.

## Source branch

`views[P,V,C,200]` has normalized voltage units. Each view is a separate degraded measurement. At patch p with contact b the observed sample (v,c,i) is the sum of the following terms on valid samples.

1. At episode age k the neural signal is `(-1)**e * gain[v] * settle[d,b,k,v]` times row c of the active matrix applied to Y[p,:,i-delay[b,v]]. Outside the current patch the neural signal is zero, without wrap, carry, or reflection. Positive delay moves activity later. The active matrix is mix[b,v] for d=0 and backup[b,v] for d=1. Shapes are gain[V], settle[2,4,5,V], mix[4,V,C,C], backup[4,V,C,C] and delay[4,V]. The settling profile starts at age zero after every renewal, even if e, d and both labels stay unchanged. The three source views have nominal, time-masked and amplitude-scaled acquisition respectively. Gain tables and all erasures are supplied.
2. The additive artifact is `artifact[v,c,i,:] @ color[b] @ u[p]`, with artifact[V,C,200,R], color[4,R,R] and u[p] from the continuous state **shared** across all views, electrodes and samples in this patch. The artifact bypasses both banks, polarity, gain, settling and delay.
3. The remaining noise is zero-mean Gaussian. Within each patch and (v,c), its covariance at indices i,j is sigma[v,c]² times rho[v,c] raised to |i-j|, including unit correlation at lag zero. `sigma[V,C]` is positive, `rho[V,C]` has magnitude below one. Noise streams for distinct patches or distinct (v,c) are independent. Noise exists before erasure. A gap does not reset its clock. The noise is independent of all hidden states.

`masks[4,V,C,200]` and `pattern[P]` specify validity. Entry (p,v,c,i) exists exactly when masks[pattern[p],v,c,i] is true. Missing entries are filled with zero and have no measurement likelihood. Patterns are exogenous. Entire electrodes and all views of a patch may be missing. Pattern 3 always has an all-false mask. Each scored record contains at least one such patch. For scored records, masks 0 through 2 each retain at least one observation. Treat all supplied calibration arrays as fixed, without inferring hidden states from their generation order.

## Estimates and hard checks

Predict the standardized target perturbation eps. The grader runs the supplied reverse operator without clipping. Its clean prediction is Z = (x - sqrt(1-q) eps)/sqrt(q). Let F denote B flattened to (C K,D) and m[p] = Fᵀ vec(Z[p]). The predicted physical waveform W is 10 Z @ basis in microvolts.

S[p] estimates the conditional covariance of s[p]. L[p] estimates Cov(s[p],s[p+1]) with earlier components along rows. Include uncertainty about all hidden variables, including threshold events and switch history. H[p,i,j] estimates the joint conditional probability that the neural and contact lengths remaining at patch p are i+1 and j+1 respectively, including the current patch. This includes any remaining time beyond the observation horizon. The conditioning observations for all outputs are the same record's source views and noisy target given spec and t. The desired m is the conditional expectation of s. S and L are central moments about these conditional expectations.

* Every reconstructed Z must agree with F m per patch within 1e-7 maximum absolute coordinate error. The sum over electrodes of W must be within 1e-5 microvolts of zero at every sample.
* H entries must be at least -1e-10 with each patch sum within 1e-8 of one. Joint countdown mass cannot disappear. For i,j both positive, H[p,i,j] <= H[p+1,i-1,j-1]+1e-8 whenever the next patch exists.
* S must agree with its transpose to 1e-7 entrywise. For each p from 0 through P-2 the block matrix G[p] with top row (S[p], L[p]) and bottom row (L[p]ᵀ, S[p+1]) must have minimum eigenvalue at least -1e-7. The lower triangle defines the symmetric matrix for eigenvalue computations.
* The covariance must be consistent with the response to target perturbations. On two records per regime, for an interior patch i and a unit vector v in source coordinates, define x± by adding ±0.0001 F v to the flattened patch i alone. With the same t and code, let r[j] = (1-q)/sqrt(q) times (m⁺[j]-m⁻[j])/0.0002. At j=i-1,i,i+1 these vectors must agree with L[i-1] v, S[i] v, L[i]ᵀ v, respectively, to 0.0002 maximum absolute component error. Shape, finiteness, span and H checks also apply to the two extra predictions. Only the original record contributes to quantitative scores.
* Separate calibration records test the absolute accuracy of m, S, L and H. Each must agree with the corresponding true conditional moment or probability under the stated model within 0.00002 maximum absolute entrywise error. There are four such tests with P = 4, 6, 7 and 30. These records can include sparse probability tables, repeated labels and sparse observations. They do not contribute to the five losses. The same absolute accuracy for all four outputs is required on one ordinary scored recording in each regime and one unscored code reuse with changed x and t. In the reuse test the new target may be unrelated to the views. Condition on its supplied values with the original source observations under the stated likelihood. Other unscored interface checks include interleaved calls, dropped electrodes and different noise levels. Interface records require the same structural checks as scored records. Perturbation checks use scored records only.

## Acceptance

Each of four hidden front-end regimes has 48 independent 30-second records. The suite varies monitor thresholds and dependence, temporal structure, spectral content, scalp projection, contact dynamics, interference, delay, missingness and noise. The following are per-record quantities. For each regime average the 48 values for each quantity. Take the square root of each such average except Uncertainty, which stays on its original scale. These are the five regime scores. The pooled score for each metric is the arithmetic mean of its four regime scores. Every pooled score and every individual regime score must meet its respective inclusive ceiling. No rounding before comparison. Any failed check yields zero, otherwise reward is one.

1. **Voltage** is mean squared error of W against 10 Y, over patches, electrodes and samples in microvolts squared.
2. **Detail** is mean squared error of first differences in microvolts squared. Use successive samples i+1 minus i for i=0 through 198 in each patch, no boundary differences or time scaling.
3. **Gap** is the Voltage quantity restricted to patches with pattern 3, averaging all their electrodes and samples within the record.
4. **Spectrum** compares W with 10 Y. In each patch and electrode take the unnormalized 200-point DFT, rectangular window, no detrending or padding. For each half-open band [1,4), [4,8), [8,13), [13,31) Hz, sum squared complex magnitudes of positive integer bins in the band and divide by 20000. Compare natural logs of one plus that power (in microvolts squared). Average squared log differences equally over patches, electrodes and bands.
5. **Uncertainty** uses all adjacent patch pairs. In an orthonormal eigenbasis of G[p] express the stacked error (m[p]-s[p], m[p+1]-s[p+1]). For each coordinate e with eigenvalue λ let w = sqrt(λ+0.01). Average w + (e²+0.01)/w over all pairs and all 2D coordinates. Tied eigenspaces are invariant under orthogonal basis changes.

| Score | Pooled ceiling | Ceiling in each regime |
| --- | ---: | ---: |
| Voltage | 2.22 | 2.27 |
| Detail | 0.816 | 0.837 |
| Gap | 2.38 | 2.44 |
| Spectrum | 0.462 | 0.478 |
| Uncertainty | 3.50 | 3.59 |
