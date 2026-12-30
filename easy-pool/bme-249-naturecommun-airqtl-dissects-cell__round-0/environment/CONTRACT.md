# Paired-state cis panel

## Scientific target

Each independent synthetic cohort contains normalized single-cell expression in two states measured on the same donors. Each gene has a local panel of six biallelic variants. Estimate the signed **joint additive effect** of one extra copy of the coded allele on expected normalized natural-log expression, separately by state. Hold the other local dosages and nuisance variables fixed. Keep the input allele orientation even for a common coded allele. The effect unit is log expression per copy. These are simulation parameters for association research.

The observations have already undergone read normalization. No raw library counts, physical positions, external reference genotypes or labeled calibration data are available. A gene can have zero, one or two active variants. Each active variant is either shared with equal signed effects, restricted to one state with the other effect exactly zero, or reversed with equal magnitude and opposite signs. Nonzero magnitudes span roughly 0.2 to 0.65. Both signs occur. Most variant-gene pairs are null. Among active pairs, shared and restricted effects are both common and reversals are a minority. Multiple effects add on the supplied scale.

Expect linkage within a gene's panel and population structure across panels. Repeated cells share donor variation. State-specific donor variation, low-dimensional expression programs spanning many genes, imbalanced cell recovery, nonlinear effects of cell quality, gene-dependent noise and occasional extreme cells all contribute. Programs can track ancestry and sampling depth. State baselines can differ by gene. None of the nuisance contributions count towards the target. Covariate loadings, genetic architecture and noise realizations are hidden. No candidate ordering conveys causal priority. The truth remains attached to the original indices even if two observed dosage vectors coincide. There is no selection or ranking tie rule.

## Interface and order

Work below the exact line `# --- extension ---` in each module. Preserve the bytes through that line and leave `bridge.py` unchanged. Only these three regular files are staged for evaluation. Put all implementation and helper code in the two extension regions. Use installed CPU libraries. Workers start separately in isolated Python 3 processes with a read-only working directory and no privileged access. Only arguments and return values carry data. Do not use external files, network, other processes, cross-call state, side channels or test inspection. Reserve stdout for the bridge. Use deterministic computations, seed any randomness and keep to two CPU threads. Stay within 3 GiB total memory and 600 seconds for all 12 cohorts together.

Indices start at zero. Each invocation processes an entire cohort. There is no temporal order, streaming, padding, windowing or extrapolation. Each cell belongs to exactly one donor-state group. Gene and variant indices are local to this cohort. Preserve all axes including tied, collinear or low-variance columns. All inputs are finite NumPy arrays without missing values. Return ordinary finite float64 NumPy arrays of exactly the stated shapes. Endpoints of all numerical bounds are inclusive.

### Cell summaries in kinship.py

Implement `prepare(y, dosage, counts, quality)`. Let M be the gene count, P = 6, D the donor count, H = 2D and N the sum of counts. Allow 32–128 donors, 36–4096 genes and 2–32 cells per group. The public smoke case only checks the interface.

|Argument|Shape and dtype|Meaning|
|---|---|---|
|y|(M,N) float32|Normalized log expression, gene by cell, possibly negative|
|dosage|(M,P,D) int8|Coded allele count in {0,1,2}, gene by local variant by donor, shared by both states|
|counts|(H,) int64|Number of consecutive cells per group|
|quality|(N,) float64|Dimensionless continuous technical score in the same order as y columns|

Group h = sD + d refers to donor d in state s. All groups of state 0 precede all groups of state 1. Group h occupies the half-open interval from the sum of counts before h to that sum plus counts[h]. Within-group order carries no meaning.

Return `(z, c, k)` in this order.

* z has shape (M,H) and contains adjusted group expression locations on the original log scale. Absolute entries must be at most 100.
* c has shape (H,20) and gives group nuisance covariates shared across genes. Use zero columns for unused slots. Absolute entries must be at most 100. The engine adds both state intercepts.
* k has shape (H,H) and gives the covariance of group random effects relative to unit independent cell variance, before averaging cells. Maximum absolute entrywise asymmetry is 1e-9. All eigenvalues as measured by NumPy eigvalsh with the lower triangle must lie in [1e-5,50].

### Association statistics in heritability.py

Implement `infer(gram, cross, energy, df)`. This stage sees only the fixed engine's outputs. The following definitions specify their units and ordering. The engine already computes them.

The working group covariance is k plus diagonal independent noise with entries 1/counts[h]. W denotes the precision after removing both state intercepts and the columns of c in this covariance metric. Equivalently, if A is the inverse working covariance and B is an orthonormal basis for these nuisance columns including intercepts, W = A − A B (Bᵀ A B)⁻¹ Bᵀ A. The engine retains left singular vectors with singular values strictly above 1e-9 times the largest singular value of the combined design. The implementation in bridge.py defines floating-point operation order.

For each gene i, X has shape (2P,H). Row sP+j holds the dosage of variant j in groups of state s and zero elsewhere. Let v be row i of z expressed as a column.

|Argument|Shape and dtype|Per-gene content|
|---|---|---|
|gram|(M,2P,2P) float64|X W Xᵀ|
|cross|(M,2P) float64|X W v|
|energy|(M,) float64|vᵀ W v|
|df|scalar int64 array|H minus the retained nuisance rank, before accounting for variants|

Return an array of shape (M,2,P). Entry [i,s,j] estimates the effect for gene i, state s, variant j. Every estimate must be in [−1.5,1.5]. There is no abstention value.

## Binary evaluation

Each cohort contains all four truth classes. Let e₀ and e₁ be estimated minus true effects for each gene-variant pair in the indicated state. For each of the first four rows below take the square root of the arithmetic mean of (e₀² + e₁²)/2 over all pairs in that class. For the final row take the square root of the arithmetic mean of (e₁ − e₀)² over the union of shared and null pairs, weighting each pair equally. Membership uses exact simulated truth, independent of the submission. These errors are in log expression per copy.

For each row the pool is the arithmetic mean of the 12 cohort errors after taking square roots. The worst is the maximum of the 12. Compare in float64 without rounding. Reward is 1.0 only when all interfaces and bounds hold and all ten values are at or below the corresponding limits. Any failure yields 0.0.

|Truth class or contrast|Pool limit|Worst limit|
|---|---:|---:|
|Shared nonzero|0.136|0.155|
|Restricted to one state|0.110|0.124|
|Reversed|0.091|0.112|
|Null in both states|0.0284|0.034|
|Spurious state difference|0.0257|0.033|
