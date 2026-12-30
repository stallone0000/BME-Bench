# Matched molecular panels

## What is measured

Each call describes a new biological system. A panel is a cohort, an independent sample of that system in one condition. Each row pairs upstream molecular measurements Z and transcript abundances X from one specimen. Cohorts share column identities within a call. They have no subjects in common. Rows, panels and column indices carry no chronology or regulatory ranking. There is no time window, padding, interpolation, missingness, train/test alignment or matching across calls.

Measurements are continuous, in fixed assay units per column across cohorts. An unknown additive offset for each cohort and variable is arbitrary. After removal of the underlying offsets the data model is as follows.

* The upstream layer is a correlated Gaussian linear acyclic system, with columns standardized within each panel to zero sample mean and unit sample variance (divisor n−1). This layer precedes transcription. Variation in Z can drive multiple transcripts.
* Each transcript is a signed linear combination of its direct upstream and transcript parents plus an innovation. The transcript graph is acyclic. Each transcript has at most two direct Z inputs and at most three direct X inputs. An input of either type can be absent. There are no omitted common causes. Innovation draws are independent Gaussian across specimens and transcripts, independent of Z, with unknown positive variances specific to transcript and cohort.
* The two sets of direct coefficients are shared across cohorts within a call. Individual systems can have different sparsity, shared ancestry, input strength, upstream correlation, noise profiles and sample sizes. Neither a unique identifiable order nor exact recovery on each individual system is assumed.

The target B is the shared direct X coefficient matrix in the original assay units. B[i,j] gives the change in xj per unit increase in xi with the other inputs to xj fixed. A directed path of positive length defines ancestry, including when different paths have cancelling effects. The total response is the change transmitted over all such paths with no self-response included. These are simulation targets.

## Integration

Work in `/workspace`. The verifier runs one fresh `Rscript --vanilla` worker, sources `order.R` then `effects.R` once in the global environment and uses both functions in `engine.R`'s `infer` pipeline for each system. The engine itself runs in a separate locked environment. Leave `engine.R` byte-identical. Supply your implementations in the two stage files. Local helper files, compiled extensions and installed packages are allowed. Make sure dependencies are ready when sourcing. No separate entry point, submitted predictions or interactive input is read.

* `panels` is an unnamed R list of 3–5 finite double matrices. Each has 24–96 rows and the same columns in order, named `z1` through `zp`, then `x1` through `xd`, in numeric suffix order. Here p is 6–48 and d is 4–14, inclusive. R indexing is one-based. Column labels are local to this system.
* `arrange(panels, seed)` returns a character vector containing every X name exactly once, earlier to later. Vector names are ignored. `seed` is a named list in X column order. Its entries are character vectors of provisional upstream candidates from the first screen. Empty sets are possible. Candidates can be spurious or incomplete. This argument carries no random seed.
* `estimate(panels, seed, ord, pa, allowed)` receives the same data and seed, the unnamed order you returned, refreshed candidate sets `pa` in the same list format (now possibly including earlier X variables), and a logical d by d mask `allowed`. The fixed engine defines eligibility given your order, including any screening ties. The supplied mask is authoritative. Changing the order can change the mask. No true or estimated Z coefficients are requested.
* Return one finite real numeric d by d matrix with exactly the same dimnames as `allowed`, both axes in original X column order. Rows are sources and columns are targets. A nonzero entry is an edge, with no magnitude tolerance. All ineligible entries, including the diagonal and all backwards directions, must be exactly zero. At most three entries per column can be nonzero. Every absolute coefficient must be at most 3. The graph must be acyclic. No symmetry or transitive completion of the direct coefficients is required.

Any valid order is acceptable. No comparison to a hidden permutation, tie-dependent rank score or credit for an undirected claim is used. Resolve internal ties deterministically. Use only the current system and supplied interfaces. Do not inspect verifier files, process state or test data outside those interfaces, alter the driver or depend on call order. Execution is offline, CPU only, with two CPUs. Keep total working memory below 3 GiB. The 600 second verifier timeout covers the whole suite including generation, worker startup, replay and grading.

## Acceptance

There are 12 hidden regimes with 144 independent systems each. Every system must satisfy the interface and graph invariants. Grading independently checks eligibility from the returned order. Compute each loss once on all systems together and again on each regime separately. Sum counts or squared norms across systems before dividing. Every limit is inclusive and applied without rounding. A failed check or any exceeded limit gives zero reward. Otherwise reward is one.

Write B for truth and P for the returned coefficients. For a matrix W let A(W) contain each ordered pair of distinct transcripts connected by a directed path of nonzero entries, regardless of sign. TP, FP and FN are the cardinalities of the intersection, predicted-only and truth-only parts of A(P) and A(B), summed over the group. A reversal incurs both a miss and a false claim. Let H(W) be the subset of A(W) with W[i,j] exactly zero, defined separately for each system. Let T(W) be the matrix of sums of products of coefficients along all positive-length directed paths from row to column. Empty sums are zero. Squared norms below sum squares over every matrix entry.

| Loss | Definition | Pooled ceiling | Each regime |
| --- | --- | ---: | ---: |
| Missed ancestry | FN / (TP + FN) | 0.172 | 0.256 |
| False ancestry among claims | FP / max(1, TP + FP) | 0.231 | 0.291 |
| Direct coefficient error | sqrt(Σ ‖P − B‖² / Σ ‖B‖²) | 0.518 | 0.640 |
| Total response error | sqrt(Σ ‖T(P) − T(B)‖² / Σ ‖T(B)‖²) | 0.512 | 0.628 |
| Indirect F1 loss | Σ size(H(B) △ H(P)) / Σ (size(H(B)) + size(H(P))) | 0.343 | 0.439 |

All truth denominators are positive in each graded group. The triangle denotes symmetric difference. A direct link counts for reachability but excludes that ordered pair from the indirect-only set, even when another path exists. An empty prediction has zero false fraction and misses every true relation.

The single public `smoke.R` fixture checks loading and output validity only.
