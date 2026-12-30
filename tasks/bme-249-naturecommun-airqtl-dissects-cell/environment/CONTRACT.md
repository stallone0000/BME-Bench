# Paired-state cis panel

## Scientific target

Each independent synthetic cohort contains normalized single-cell expression in two states measured on the same donors. Each gene has a local panel of six biallelic variants. Estimate the signed **joint additive effect** of one extra copy of the coded allele on expected normalized natural-log expression, separately by state. Hold the other local dosages and nuisance variables fixed. Keep the input allele orientation even for a common coded allele. The effect unit is log expression per copy. These are simulation parameters for association research.

The observations have already undergone read normalization. No raw library counts, physical positions, external reference genotypes or labeled calibration data are available. A gene can have zero, one or two active variants. Each active variant is either shared with equal signed effects, restricted to one state with the other effect exactly zero, or reversed with equal magnitude and opposite signs. Nonzero magnitudes span roughly 0.2 to 0.6. Both signs occur. Most variant-gene pairs are null. Among active pairs, shared and restricted effects are both common and reversals are a minority. Multiple effects add on the supplied scale.

Expect linkage within a gene's panel and population structure across panels. Repeated cells share donor variation. State-specific donor variation, low-dimensional expression programs spanning many genes, imbalanced cell recovery, nonlinear effects of cell quality, gene-dependent noise and occasional extreme cells all contribute. Programs can track ancestry and sampling depth. State baselines can differ by gene. None of these nuisance contributions count towards the cis effects. Covariate loadings, genetic architecture and noise realizations are hidden. No candidate ordering conveys causal priority. The truth remains attached to the original indices even if two observed dosage vectors coincide. There is no selection or ranking tie rule.

## Library identity and expression target

The genotype donor index is authoritative. Within each state there is exactly one library for every donor. The sample sheet can permute whole libraries among nominal donor slots. State labels are correct. Expression, quality and cell counts move together. The two unknown permutations can be independent or share errors. Either state may be more affected. In scored cohorts one state retains about half or more of its correct labels and the other can retain as few as roughly one fifth. Interface probes can be completely aligned. No explicit identities or assay regime indicators are provided.

The other target is the **latent library mean** in genotype order. For each gene, state and true donor, it includes the state baseline, local additive effects, persistent donor variation shared across states, state-specific donor variation and broad expression programs. Measured log expression adds a smooth gene- and state-dependent quality response, cell noise and occasional entrywise or whole-cell bursts. Quality distributions can shift with depth. A subset of libraries has substantially higher cell noise. The latent mean excludes these last technical and cell contributions. Its origin is arbitrary within each gene and state.

## Interface and order

Work below the exact line `# --- extension ---` in each module. Preserve the bytes through that line including its LF and leave `bridge.py` unchanged. Only these three regular files (no symlinks) are staged for evaluation. Put all implementation and helper code in the two extension regions. Use installed CPU libraries. Workers start separately in isolated Python 3 processes with a read-only working directory and no privileged access. Only arguments and return values carry data. Do not use external files, network, other processes, cross-call state, side channels or test inspection. Reserve stdout for the bridge. Use deterministic computations, seed any randomness and keep to two CPU threads. Resource limits are below.

Indices start at zero. Each invocation processes an entire cohort. There is no temporal order, streaming, padding, windowing or extrapolation. Each cell belongs to exactly one donor-state group. Gene and variant indices are local to this cohort. Preserve all axes including tied, collinear or low-variance columns. All inputs are finite NumPy arrays without missing values. Return ordinary finite float64 NumPy arrays of exactly the stated shapes. Endpoints of all numerical bounds are inclusive.

### Cell summaries in kinship.py

Implement `prepare(y, dosage, counts, quality)`. Let M be the gene count, P = 6, D the donor count, H = 2D and N the sum of counts. Allow 32–128 donors, 36–4096 genes and 2–32 cells per group. Scored cohorts contain 2560 genes and 96–104 donors. Shape probes have at most 96 genes. The resource limits apply to these workloads. The public smoke case only checks the interface.

|Argument|Shape and dtype|Meaning|
|---|---|---|
|y|(M,N) float32|Normalized log expression, gene by cell, possibly negative|
|dosage|(M,P,D) int8|Coded allele count in {0,1,2}, gene by local variant by donor, shared by both states|
|counts|(H,) int64|Number of consecutive cells per group|
|quality|(N,) float64|Dimensionless continuous technical score in the same order as y columns|

Input group h = sD + r refers to nominal slot r in state s. Its true genotype donor is πₛ(r). All groups of state 0 precede all groups of state 1. Group h occupies the half-open interval from the sum of counts before h to that sum plus counts[h]. Within-group order carries no meaning.

Return `(z, c, k)` in this order. Every group axis in these outputs uses **sD + d for true genotype donor d**, irrespective of the input permutation.

* z has shape (M,H) and contains adjusted group expression locations on the original log scale. Absolute entries must be at most 100.
* c has shape (H,20) and gives group nuisance covariates shared across genes. Use zero columns for unused slots. Absolute entries must be at most 100. The engine adds both state intercepts.
* k has shape (H,H) and gives the positive definite group component of the working covariance in nominal cell noise units. Maximum absolute entrywise asymmetry is 1e-9. All eigenvalues as measured by NumPy eigvalsh with the lower triangle must lie in [1e-5,50].

### Association statistics in heritability.py

Implement `infer(gram, cross, energy, df)`. This stage sees only the fixed engine's outputs. The following definitions specify their units and ordering. The engine already computes them.

The working group covariance is k plus diagonal independent noise with entries 1/counts[h]. This diagonal uses the original input count vector in slot order even when labels are wrong. The engine never reorders inputs or estimates a permutation. The combined matrix is a working model in genotype order. W denotes the precision after removing both state intercepts and the columns of c in this covariance metric. Equivalently, if A is the inverse working covariance and B is an orthonormal basis for these nuisance columns including intercepts, W = A − A B (Bᵀ A B)⁻¹ Bᵀ A. The engine retains left singular vectors with singular values strictly above 1e-9 times the largest singular value of the combined design. The implementation in bridge.py defines floating-point operation order.

For each gene i, X has shape (2P,H). Row sP+j holds the dosage of variant j in groups of state s and zero elsewhere. Let v be row i of z expressed as a column.

|Argument|Shape and dtype|Per-gene content|
|---|---|---|
|gram|(M,2P,2P) float64|X W Xᵀ|
|cross|(M,2P) float64|X W v|
|energy|(M,) float64|vᵀ W v|
|df|scalar int64 array|H minus the retained nuisance rank, before accounting for variants|

Return an array of shape (M,2,P). Entry [i,s,j] estimates the effect for gene i, state s, variant j. Every estimate must be in [−1.5,1.5]. There is no abstention value.

## Binary evaluation

The verifier checks the exact protected bytes and stages only the three designated files. The fixed engine must execute both protected kernels once per evaluation. Stage two must also accept valid projected statistics in isolation with the same output requirements. Interface probes cover small samples, upper donor and cell counts, negative expression, duplicate, constant and rare dosages. On a repeated probe, maximum absolute effect change must be at most 1e-9. Reordering cells and their quality values within groups must change effects by RMS at most 0.005 over all entries. Under simultaneous recoding of every dosage g to 2 − g, RMS of the sum of the two effect arrays over true nonzero entries must be at most 0.005.

The accuracy suite has six regimes with four independent cohorts each. Stresses include strong linkage, population structure, asymmetric cell recovery, shifting quality responses, correlated manifest errors and variable library precision. Each cohort contains all four effect classes. Compute six errors per cohort in float64.

* For location, subtract the latent library means from z. Subtract each gene-state row's mean residual over donors. Take the square root of the mean squared centered residual over all M × 2 × D entries, in log expression units. This uses z before any nuisance projection.
* For each of shared, restricted, reversed and null pairs, let e₀ and e₁ be the estimated minus true effects in each state. Take the square root of the mean of (e₀² + e₁²)/2 over gene-variant pairs in that class. Both states of a restricted pair count.
* For spurious state differences take the square root of the mean of (e₁ − e₀)² over the union of shared and null pairs. Class membership uses exact truth. Each eligible pair has equal weight. Effect errors are in log expression per copy.

For each row, a regime score is the arithmetic mean of its four cohort errors after square roots. Pool is the arithmetic mean of the six regime scores. Worst is their maximum. The pool and **every** regime must meet their respective limits without rounding.

|Error|Pool limit|Worst regime limit|
|---|---:|---:|
|Aligned location|0.337|0.434|
|Shared nonzero|0.118|0.127|
|Restricted to one state|0.083|0.094|
|Reversed|0.0645|0.070|
|Null in both states|0.0195|0.0240|
|Spurious state difference|0.0122|0.0161|

The entire suite including probes, generation, worker startup and scoring has a 400 second wall limit from verifier main entry through scoring on two CPUs. Peak RSS must be at most 384 MiB, measured as the larger of the verifier and child high-water marks (Linux getrusage ru_maxrss in KiB divided by 1024). The outer runner has a 580 second watchdog and a 600 second environment timeout with 4096 MiB container memory. All bounds are inclusive. Reward is 1.0 only if every requirement passes. An exception, timeout or failed check yields 0.0.
