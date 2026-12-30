# Paired molecular panels

## Observations and targets

Each call describes an independent simulated biological system. A panel is a cohort in one condition. A row pairs an earlier transcript state H with current upstream assays Z and current transcript abundances X from the same sample unit, one interval apart. No sample unit occurs in another row or panel. The assays use the same units per column throughout a call. Each cohort, variable and time point has its own unknown additive offset. The following equations describe the signals before these offsets are added.

* H has independent Gaussian rows with correlated columns. Z is an independent Gaussian linear acyclic upstream layer whose columns are standardized to zero sample mean and unit sample variance within the panel (divisor n−1). Upstream variables can share causes.
* Condition g has a known diagonal matrix D_g of positive, dimensionless **target** gains. For row vectors the structural equation is

      X = (Z A + X B + H L) D_g + E.

  E has independent zero-mean Gaussian entries, independent of H and Z. Its unknown positive variance depends on condition and target. Gains act on all incoming regulatory terms. E is in current assay units.
* A, B and L are shared across conditions within a call. Rows index sources and columns index targets. A has at most two nonzeros per column. B is an instantaneous directed acyclic network with at most three inputs per target. L has a positive persistence term on the diagonal and at most one off-diagonal input per target. Delayed feedback can oppose, duplicate or reverse instantaneous connections. Delayed cycles are possible. Off-diagonal effects can have either sign. There are no additional hidden drivers of X.
* Estimate B and L in original units before application of the gains. A is unscored. Column indices carry no ordering information. No unique recovery from individual finite samples is assumed. The multi-interval response below is a simulation target, with no requirement of infinite-horizon stability.

## R interfaces

Work in `/workspace`. One fresh `Rscript --vanilla` worker sources `order.R` then `effects.R` once in the global environment. The fixed `engine.R` runs in a separate locked environment with the stats namespace as parent. Leave its bytes unchanged. Supply both functions in the stage files. Local helpers, compiled extensions and installed packages are allowed. Dependencies must be ready when sourced. Only `infer(panels, arrange, estimate)` is evaluated. No standalone entry point or prediction file is read.

* `panels` is an unnamed list of K = 3–5 finite double matrices. Each has 24–96 rows and p + d columns named `z1` through `zp`, then `x1` through `xd` in numeric suffix order, with p = 6–48 and d = 4–14. Indices are one-based. All panels share column identities. Each matrix y carries `attr(y,"prior")`, a finite double matrix with the same rows in the same order and the d X names as columns, and `attr(y,"gain")`, a named double vector giving the diagonal of D_g in X column order, each entry in [0.2,1.5]. Panel position g determines the response schedule below.
* `arrange(panels, seed)` must return a character vector containing every X name once in proposed earlier-to-later order. Vector names are ignored. `seed` is a named list in X column order of character vectors of provisional Z candidates. It carries no random seed. Any permutation is valid. There is no hidden permutation score.
* `estimate(panels, seed, ord, pa, allowed)` receives the same inputs, your unnamed permutation, refreshed candidate lists `pa` (same format, now possibly including earlier X) and an authoritative logical d by d mask `allowed`. Candidate lists can be empty, incomplete or spurious. The fixed engine defines both screens and all ties. It conditions each cohort on its earlier state and an intercept for screening, using effective sample size Σ n_g − K(d+1) + 1. The first screen uses level 0.025 and cap 6. Given your order, the refreshed screen at level 0.12 and cap 10 admits earlier X and Z. An instantaneous edge requires membership in the target's refreshed candidates and a guarded pair p-value at most 0.25 as defined in `infer`. The grader independently recomputes eligibility from your returned order.
* Return P estimating B, with `attr(P,"lag")` equal to Q estimating L. An absent or NULL lag attribute denotes a zero Q. Both estimates must be finite real numeric matrices with exactly the dimnames of `allowed` (both axes in original X order), each entry in [−3,3]. P must be acyclic with at most three nonzeros per column. Every entry outside `allowed`, including the diagonal and all backwards edges, must be exactly zero. Q may have any diagonal and at most one nonzero off the diagonal per column, independent of the mask and order. Any nonzero counts, with no tolerance.

Use only the current system and supplied interfaces. Resolve ties deterministically. Do not depend on call order, inspect verifier files or process state, access data outside the interfaces or change the driver. Execution is offline with two CPUs and no GPU. Worker wall time including sourcing must fit 480 seconds. Worker peak RSS measured by the launcher must be at most 3072 MiB. The container has 4096 MiB and the 600 second verifier budget includes generation, execution, replay and grading. The single public smoke fixture checks interface validity only.

## Acceptance

There are 12 interface-only boundary systems and four hidden regimes R1–R4 of 1,000 independent scored systems each. Every call must complete and meet all interface and graph invariants. Compute all five losses on the entire scored pool and separately within each regime. Every limit is inclusive, evaluated without rounding. Reward is one only if every check passes, zero otherwise.

For each system let A(W) be the ordered pairs of distinct nodes joined by a positive-length directed path of nonzero entries of W. Paths count even when their signed effects cancel. I(W) consists of pairs in A(W) with W[i,j] exactly zero. A shortcut excludes its pair from I even if a longer path exists. Both sets concern instantaneous edges alone. A reversal counts as a missing pair and a false pair when the reversed direction is claimed.

* For S = A (ancestry) and S = I (indirect ancestry), the respective F1 loss is Σ |S(P) △ S(B)| / Σ (|S(P)| + |S(B)|), with △ denoting symmetric difference. Sums are over systems in the group.
* Direct error is sqrt(Σ ‖P − B‖² / Σ ‖B‖²). Cross-lag error is sqrt(Σ ‖off(Q − L)‖² / Σ ‖off(L)‖²). Norms are Frobenius and off replaces the diagonal by zeros. The graph and coefficient denominators are positive in each scored group.
* Propagation error measures the fate of an initial state deviation with no further input differences. For instantaneous W and delayed V define F_g = V D_g (I_d − W D_g)⁻¹, where I_d is the identity. Starting at each panel s = 1,…,K, let R(s,0) = I_d and R(s,h) = R(s,h−1) F_g with g = 1 + ((s+h−2) mod K). The schedule repeats in supplied panel order. The same state continues through every switch, including unscored intermediate steps. Self-responses are included. For each system and each h in {1,3,5} compute

      sqrt( Σ_s ‖R_P,Q(s,h) − R_B,L(s,h)‖² / Σ_s ‖R_B,L(s,h)‖² ).

  Each denominator is positive. Average these values equally across the three horizons and all systems in the group. The full Q, including its diagonal, enters this calculation.

| Group | Ancestry F1 loss | Indirect F1 loss | Direct error | Cross-lag error | Propagation error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 0.1135 | 0.177 | 0.376 | 0.285 | 0.364 |
| R1 | 0.114 | 0.188 | 0.387 | 0.257 | 0.338 |
| R2 | 0.124 | 0.189 | 0.380 | 0.250 | 0.334 |
| R3 | 0.140 | 0.179 | 0.367 | 0.369 | 0.461 |
| R4 | 0.082 | 0.166 | 0.404 | 0.275 | 0.358 |

Regime labels are scoring groups only. They are unavailable to either stage.
