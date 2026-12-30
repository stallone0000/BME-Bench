# Continuous exchange event contract

One call covers a finite interval of a neutral, two-population demographic history. The older boundary receives an arbitrary segregating spectrum. The younger boundary is the sampling time. The reusable cache represents transmission of existing variation. New mutations in the interval are accounted for separately and exactly. Signed entries can arise from the finite sample approximation.

## Integration

Implement these two functions in the existing package. Positional arguments are passed by the fixed `sfs.evaluate(ns, epochs, rank, probes)` wrapper.

* `sfs/migration.py` provides `lift_cm(aux, epochs)` returning `(T, F)`.
* `sfs/lift.py` provides `pack(T, F, ns, rank)` returning `(U, V, C, L, R)`.

Both files must change. Only these files and the unchanged `sfs/__init__.py` and `sfs/operators.py` are loaded from your workspace in a fresh directory. Use the actual supplied operators. No external executables, data, network, GPU, test access, process modification, or replacement of the package entry points. Use deterministic functions, without mutating inputs or relying on call order. The service uses Python 3 with NumPy and SciPy. Use at most two CPU threads and stay below 3 GiB. The verifier has 600 s overall, with a 580 s computation limit. Time does not enter any metric.

## Coordinates and clocks

* `ns=(a,b)` gives the integer numbers of sampled haploid copies from A and B, each from 4 through 10. State (i,j) counts derived copies, with 0 ≤ i ≤ a and 0 ≤ j ≤ b. Full order is C order, A outermost. Only (0,0) and (a,b) are global monomorphic states. All public spectrum axes omit precisely these two, preserving order. Thus d = (a+1)(b+1) − 2. There is no folding, wraparound, padding or clipping. The two populations are labeled.
* `epochs` is a float64 array of 1–5 rows ordered youngest first. Its columns in order are duration, A size young, A size old, B size young, B size old, A→B rate young, A→B rate old, B→A rate young, B→A rate old. Durations are positive real generations (50–1100 each, total at most 3000). Sizes are effective diploid individuals (800–20000), rates are per generation (1e−6 to 6e−4), directed donor to recipient in forward time.
* Age starts at zero at sampling and increases into the past. Each row spans its cumulative age interval, including its younger endpoint and excluding its older endpoint except at the oldest boundary. Each of the four quantities has natural log linear in age between its own two values within a row. Values can jump between rows. The state is continuous there with no instantaneous exchange, resampling or impulses. This is an offline calculation over the complete supplied history.
* `rank` is an integer r between 4 and min(16, floor(d/4)). `probes` is a float64 (d,k) array of 1–12 partial likelihood columns with entries in [0,1]. Inputs are finite. No invalid-input handling is scored.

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

## Quantitative locks

The normalized peak error for channel c and target/estimate pair X,Y is

    peak(c,X,Y) = d max_ij |[D[c] (X−Y) E[c]]_ij| / ||D[c] X E[c]||_F

where the Frobenius norm includes every segregating row and column. Thus a single lookup is compared to the weighted root mean square target. The five scores also protect changes relative to the local new-mutation background. For c>0 let M[c] be diagonal with entry at young cell i given by

    F[0,i] F[c,i] / ( F[0,i]^2 + (0.1 mean_i F[0,i])^2 ).

This measures the log response of a smoothed background amplitude with the floor held fixed. The mean uses all d signed entries. Only exact reference values define M. The denominators in scored histories are nonzero.

* Score 0 is peak(0,T[0],H[0]).
* Score c>0 is the larger of peak(c,T[c],H[c]) and peak(c,T[c] − M[c] T[0],H[c] − M[c] H[0]).

All 12 histories must satisfy every hard check. Each of the five scores must be **≤ 0.720 in every history**, and its unweighted arithmetic mean across the histories must be **≤ 0.560**. Comparisons use unrounded values, with equality accepted. Reward is 1.0 only if all requirements hold, otherwise 0.0.
