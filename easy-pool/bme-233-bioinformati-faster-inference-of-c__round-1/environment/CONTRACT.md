# Continuous exchange event contract

One call covers a finite interval of a neutral, two-population demographic history. The older boundary receives an arbitrary segregating spectrum. The younger boundary is the sampling time. The reusable cache represents transmission of existing variation. New mutations in the interval are accounted for separately and exactly. Signed entries can arise from the finite sample approximation.

## Integration

Implement these two functions in the existing package. Positional arguments are passed by the fixed `sfs.evaluate(ns, epochs, rank, probes)` wrapper.

* `sfs/migration.py` provides `lift_cm(aux, epochs)` returning `(T, F)`.
* `sfs/lift.py` provides `pack(T, F, ns, rank)` returning `(U, V, C, L, R)`.

Both files must be regular files changed from their starter versions. Leave the wrapper and operator files byte-identical. Only these files and the unchanged `sfs/__init__.py` and `sfs/operators.py` are loaded from your workspace in a fresh directory. Use the actual supplied operators. No external executables, data, network, GPU, test access, process modification, or replacement of the package entry points. Use deterministic functions, without mutating inputs or relying on call order. The service uses Python 3 with NumPy, SciPy and threadpoolctl. Use at most two CPU threads and use at most 3 GiB peak RSS. The verifier has 600 s overall, with a 580 s computation limit. Time does not enter any metric.

The verifier calls both modules directly and through the wrapper. Repeating a wrapper call after intervening calls must reproduce every returned array within 1e−12 absolute per entry. The verifier may also call lift_cm with scaled factors on (4,4) and (4,5) grids. It can multiply both mutation matrices by 2.3 or multiply the A drift by 1.37 and both A→B migration terms by 0.63. Such calls have the same T,F accuracy test and no cache score. All other checks use the ordinary supplied factors. Keep inputs including sparse factors unchanged.

## Coordinates and clocks

* `ns=(a,b)` gives the integer numbers of sampled haploid copies from A and B, each from 4 through 10. State (i,j) counts derived copies, with 0 ≤ i ≤ a and 0 ≤ j ≤ b. Full order is C order, A outermost. Only (0,0) and (a,b) are global monomorphic states. All public spectrum axes omit precisely these two, preserving order. Thus d = (a+1)(b+1) − 2. There is no folding, wraparound, padding or clipping. The two populations are labeled.
* `epochs` is a float64 array of 1–5 rows ordered youngest first. Its columns in order are duration, A size young, A size old, B size young, B size old, A→B rate young, A→B rate old, B→A rate young, B→A rate old. Durations are positive real generations (50–1100 each, total at most 3000). Sizes are effective diploid individuals (800–20000), rates are per generation (1e−6 to 6e−4), directed donor to recipient in forward time.
* Age starts at zero at sampling and increases into the past. Each row spans its cumulative age interval, including its younger endpoint and excluding its older endpoint except at the oldest boundary. Each of the four quantities has natural log linear in age between its own two values within a row. Values can jump between rows. The state is continuous there with no instantaneous exchange, resampling or impulses. This is an offline calculation over the complete supplied history.
* `rank` is an integer r from 8 through min(18, floor(0.36 d)). `probes` is a float64 (d,k) array of 1–12 partial likelihood columns with entries in [0,1]. Inputs are finite. No invalid-input handling is scored.

## Scientific target

The output channels in order are the value, then derivatives with respect to log A size, log B size, log A→B rate and log B→A rate. A log derivative varies **all** endpoints of that single quantity by the same multiplicative factor exp(h) and differentiates at h=0. Durations, other quantities, input spectra, mutation units and probes are fixed.

The full count dynamics are linear in a column spectrum. A matrix entry is indexed by output row, input column. The following specifies the instantaneous forward change per generation, from older towards younger, in terms of the given sparse factors in `aux`.

* A local matrix acts on the indicated count coordinate, leaving the other unchanged. A product acting on both coordinates has entry equal to the product of the corresponding local entries. A missing factor is the identity.
* Each `aux["drift"][pop]` contributes with coefficient 1/(4 times that population's current size).
* Each `aux["mig"][(donor,recipient)]` contains two additive terms, each scaled by the directed rate. Within a term, key 0 denotes the donor and key 1 the recipient. This convention applies in both directions. The provided finite-sample closure, including its rounding, defines the target.
* For symmetric mutation intensity θ per copy per generation each `aux["mut"][pop]` contributes with coefficient θ. These are the only contributions. No renormalization or removal of mass is applied within the full model.

`T` has shape (5,d,d). Its value is the zero-mutation boundary response to each unit segregating input at the oldest boundary, with full monomorphic input zero. Rows refer to young states, columns to old states. `F` has shape (5,d). Its value is the derivative with respect to θ at zero of the young spectrum with unit mass initially at full state (0,0) only. This is the truncated branch length in generations per young count cell. The other channels of F are therefore mixed derivatives. Both quantities report only segregating cells. All-ancestral and all-derived are absorbing at zero mutation.

The wrapper returns `(U,V,C,L,R,F,P,Q)`. The last two outputs are the exact uncompressed responses, P[c] = T[c]ᵀ probes and Q[c] = F[c] probes with shapes (5,d,k) and (5,k). Every returned array, including internal T, must be finite real NumPy float64 of the specified shape. Every scalar of T, F, P and Q must differ from the continuous target by at most 2e−8 times (1 + absolute target value).

## Cache and consistency

Store two Euclidean orthonormal frames U and V of shape (d,r), five coefficient blocks C of shape (5,r,r), and L and R each of shape (4,d,r). Orthonormality tolerance is 1e−8 per entry of each Gram matrix against identity. The smallest singular value of C[0] must be at least 1e−8. The decoded matrices H have the following meaning.

* H[0] = U C[0] Vᵀ.
* H[c] = U C[c] Vᵀ + L[c−1] Vᵀ + U R[c−1]ᵀ for c=1,…,4.

These represent one rank-r operator and its first-order changes, including movement of both frames. L and R already include the action of the central coefficient block. They are not derivatives of a particular frame selection algorithm.

Five ascertainment panels emphasize low counts, variation within each population, and directional exchange. For a cell with fractions (x,y) = (i/a,j/b), the weight for center (s,t) is sqrt(0.01 + exp(−24 ((x−s)²+(y−t)²))). Let D[c] and E[c] be diagonal matrices of these weights for the young and old centers respectively.

| Channel | Young center | Old center |
|---|---|---|
| Value | (0,0) | (0,0) |
| A size | (0.5,0) | (0.5,0) |
| B size | (0,0.5) | (0,0.5) |
| A→B | (0.9,0.25) | (1,0) |
| B→A | (0.25,0.9) | (0,1) |

For c > 0 both Uᵀ D[c]² L[c−1] and Vᵀ E[c]² R[c−1] must be zero within 1e−8 per entry. The service requires calibration for **your** frames. For each c, let Z be the unique matrix in the indicated linear space minimizing the Frobenius norm of D[c] (T[c] − Z) E[c].

* For c=0 the space contains all U A Vᵀ with A arbitrary r by r.
* For c>0 the space contains all U Bᵀ + G Vᵀ with B and G arbitrary d by r.

Every entry of D[c] (H[c] − Z) E[c] must have magnitude at most 2e−8. Frames themselves are free. All signs, rotations and ties satisfying the conditions are accepted.

## Conservation at the event boundary

For every old cell j and each c from 0 through 4 require

    |sum_i H[c,i,j] − sum_i T_ref[c,i,j]| ≤ 2e−8.

This protects total surviving segregating mass and its derivatives at one use for arbitrary input. T_ref denotes the continuous target. Fixation and loss can take mass out of the segregating grid. A column need not sum to one. The calibration and gauge rules above still apply, with calibration measured against your uncompressed T.

## Repeated events and accumulated mutation

The service reuses **the same** cache at six successive occurrences of this interval, from the most ancient occurrence to the most recent. Each occurrence has the same internally youngest-first epoch table. The four log shifts apply jointly across occurrences. There is one instantaneous pulse between consecutive occurrences. The following table is in forward order.

| After occurrence | Donor | Replacement probability p |
|---|---|---|
| 1 | A | 0.18 |
| 2 | B | 0.32 |
| 3 | A | 0.08 |
| 4 | B | 0.24 |
| 5 | A | 0.40 |

A pulse maps a count column to probabilities over new counts. The donor count is unchanged. Each recipient copy independently stays with probability 1−p or is replaced by a uniform draw with replacement from donor copies. Thus if the donor derived fraction is x and the recipient has k derived copies among m, the new derived count is the sum of independent Binomial(k, 1−p+p x) and Binomial(m−k, p x) variables. The pulse matrix S has new states on rows and old states on columns. Discard both global monomorphic states without redistribution. Pulses add no branch length and their probabilities do not vary under any log shift.

For any five-channel one-interval map X, let A_n be cumulative transmission and B_n the cumulative mutation column at horizon n, immediately after the nth interval and before any next pulse. A_1 = X and B_1 = F_ref. For n = 1,…,5, with S the pulse after occurrence n, the following holds for each Y in {A,B}. The offset J is zero for A and F_ref for B.

    Y_(n+1)[0] = X[0] S Y_n[0] + J[0]
    Y_(n+1)[c] = X[c] S Y_n[0] + X[0] S Y_n[c] + J[c]    (c = 1,…,4)

These are grading quantities only. Return the one-interval outputs specified above. For scoring, (A,B) uses T_ref as X and (Â,B̂) uses H as X. Both use the same exact one-interval F_ref. Never reset the earlier mutation column.

## Quantitative locks

At each horizon n use the same D and E as for calibration. For matrices X,Y define

    peak(c,X,Y) = d max_ij |[D[c] (X−Y) E[c]]_ij| / ||D[c] X E[c]||_F

where the Frobenius norm includes every segregating row and column. For c>0 let M_n[c] be diagonal with entry at young cell i

    B_n[0,i] B_n[c,i] / (B_n[0,i]^2 + (0.1 mean_i B_n[0,i])^2).

This measures the log response of a smoothed background amplitude with the floor held fixed. The mean uses all d signed entries. The reference background defines the contrast for both trajectories. All scored denominators are nonzero.

For each history the score for channel c is the maximum over n = 1,…,6 and all applicable terms below.

* Inherited variation uses √n peak(c, A_n[c], Â_n[c]).
* Background contrast for c>0 uses √n peak(c, A_n[c] − M_n[c] A_n[0], Â_n[c] − M_n[c] Â_n[0]).
* Accumulated mutation uses 2√d max_i |[D[c] (B_n[c] − B̂_n[c])]_i| / ||D[c] B_n[c]||₂.

The service requires increasing relative precision on inherited variation for longer replays. Mutation errors are measured against half the weighted per-cell RMS amplitude. Each of the four sampling panels below contributes three histories and defines a separate regime. Each of the five channel scores must meet the ceiling in **every** history of the corresponding regime.

| Sample counts (a,b) | Cache rank | Ceiling |
|---|---|---|
| (6,6) | 16 | 0.445 |
| (7,5) | 15 | 0.485 |
| (4,8) | 15 | 0.780 |
| (6,7) | 18 | 0.625 |

Additionally the **unweighted arithmetic mean over all 12 histories** must be ≤ 0.480 separately for each channel. Use unrounded values. Equality at numerical limits is accepted. Reward is 1.0 only when all hard checks and quantitative limits pass, otherwise 0.0.
