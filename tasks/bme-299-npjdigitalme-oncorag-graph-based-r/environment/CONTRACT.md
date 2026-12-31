# Specimen-linked evidence retrieval

## Integration

Edit the body of `GraphReranker.reconcile(self, case)` in `reranker.py`. Leave the supplied prefix before its definition unchanged, including whitespace. You may add methods and module-level helpers below it and import packages there or locally. Put all submission code in this module. The verifier runs the original graph builder and score stage, then calls the submitted method on a newly constructed default instance per chart. Other entry points and edits to the graph builder have no effect. The process handles multiple independent charts. Return only from the supplied input, with no state learned across cases, external data, network, file access, test inspection or changes to the harness. Use deterministic CPU computation. The environment includes NumPy, SciPy and NetworkX.

## One chart

This is retrospective retrieval. Every chart concerns one patient and all reports are available together. There are K signed reference blocks and B batches of previously unlinked reports. Each batch covers a distinct pair of genes, with **one report per block**, independently reordered. Each report concerns exactly one registered block, including when both assays are unavailable. The assays in a report share their source. There is no cross-batch alignment of row numbers. Reports from different blocks can contain identical findings. All labels refer to exact physical provenance, even for two regions of the same tumor.

The input is a dictionary. All indexing starts at zero. Let T = B + 1. The evaluated workload has B = 8, K = 5 and L = 14 identity loci. The unscored interface examples use B = 1, K = 2 and L = 3. In tensors with T slices, slice 0 is the reference register in block order and slice b+1 is batch b in report order. The register is never a release candidate.

* `panels[b][j]` names the canonical gene at position j in batch b, j in {0,1}. No gene occurs in multiple panels.
* `depth` and `alt` are integer arrays [T,K,L] in reads. The same locus order is used everywhere in the chart. Depth is total coverage including alternate reads, 0 ≤ alt ≤ depth. At depth zero neither allele has been observed. The identity panel is distinct from the diagnostic genes. Its uncertain measurements do not themselves establish diagnostic calls.
* `purity` is a floating array [T,K] of estimated tumor fractions in (0,1]. The samples are related. Some somatic identity variants descend from a shared clone, others occur in only a subset of blocks. Heterozygous diploid signals are diluted by non-tumor cells and subclonality. Aliquots can differ in cellularity, and its estimate is noisy. Coverage, allelic sampling, missing loci and background substitution errors vary. Errors can be correlated within an assay batch. The register sequencing is also noisy.
* `day` is a floating array [T,K] in integer calendar days relative to an arbitrary common chart origin. Day zero and negative days are valid. The register contains collection dates. Reports carry noisy estimates of collection dates, possibly with shared administrative offsets. NaN indicates no date. Equal dates are possible. There is no cutoff, age window, interpolation, clipping, wrapping, or time-based precedence.
* `affinity` is a finite nonnegative floating array [T*K,T*K] from the supplied scorer. Row or column t*K+i refers to row i in slice t. Entry [u,v] scores context u against reference v (any chart row). The graph uses up to three extracted accession fields per report. Register fields are complete and distinct between blocks. In reports the corresponding aliases may be lost or confused with another block's field. Similarities reflect both direct and indirect context, can exceed one and need not be symmetric. Zero can mean no surviving fields. Only the scores are exposed.
* `candidates[gene]` is a list of retrieved sentence dictionaries in ascending integer `id` order. The order conveys no priority. `row` is the local report index i within the gene's batch. `text` is the sentence. Canonical `gene`, `call`, Boolean `family` and `planned` are authoritative annotations of what the report says. They carry no guarantee of analytical sufficiency. Each report has one non-family, non-planned assessment per panel gene. Further mentions can refer to a relative or a hypothetical result. Extra graph attributes (label, original_text, note_id, note_date and strength) are descriptive. IDs are unique nonnegative integers local to the chart. Treat them as opaque. There is no padding.

## Material review

The dictionary `qc` contains floating arrays. Slice and report indices follow the chart above. All logs in this section are base two. The quantities below define this synthetic archive's review standard. No clinical interpretation is required.

For a report i from batch b and gene position j, let A[b,i,j] be the latent log of the expected number of amplifiable total genome equivalents at the diagnostic target. Let F[b,i] be the underlying tumor fraction of that aliquot, also responsible for the identity reads. Its estimate is `purity[b+1,i]`. The review quantity is **H = A + log2(F)**. A documented POS or VUS is qualified when H ≥ 5.5 and a documented NEG when H ≥ 6.0. NA is never qualified. These thresholds refer to latent quantities before measurement error. The review is per target and uses the actual source aliquot. Neither H nor a qualification flag is supplied.

* `ladder[T,K,12]` measures log total amplifiable equivalents at twelve distinct control loci. Probe m has length 80 + 140 m/11 bp, m = 0,…,11. Probe identity and order persist across slices. Each aliquot has its own starting material and fragmentation. Log yield typically falls approximately linearly with length. Sections from one block tend to share degradation, cellularity and a reproducible pattern of relative control-locus dosage or accessibility. Block variation can be obscured by section variation. Dosage deviations apply to the controls and do not directly set target yield.
* `reference[T,12]` gives observed minus certified log yield for external ladder standards. Each slice has its own calibration errors shared across rows, including gain, length dependence and probe effects. These affect ladder and external measurements in the same direction. Abrupt shifts can occur. The standard has independent measurement noise.
* `length_bp[B,2]` gives diagnostic amplicon lengths in [80,220] bp. These assays share the aliquot's material and fragmentation. Target recovery modifies yield at that length and can differ between the two genes. `recovery[B,2]` is a noisy spike measurement of the log yield ratio to an ideal probe at that length. Positive values indicate enhanced relative yield. The target effect is shared by all rows of the batch, with additional sample-specific variability.
* `bulk[B,K,2]` is an independent noisy log measurement of A. NaN means missing, possibly throughout a chart. Bulk and recovery use separate calibration from the ladder. All other QC values are finite. Log yields can be fractional. Typical errors are a few tenths of a log unit for individual control measurements and roughly half a unit for bulk. Calibration shifts can exceed a log unit. Purity estimates can err by several percentage points. Noise levels, drift, missingness and case mix vary. No distribution or exact likelihood is guaranteed.

## Return value and hard invariants

Return a tuple or list containing a pair of NumPy arrays or equivalent nested numeric lists or tuples (no booleans) `(P, Y)`.

1. P has shape [B,K,K]. P[b,s,i] is the probability that block s owns report row i in batch b. Include all links even for unavailable assays. Every entry must be real and finite in [0,1]. Both row sums and column sums per batch must differ from 1 by at most 0.000001 in absolute value.
2. Y has shape [B,K,2] with integer entries. Y[b,s,j] is **one sentence ID** supporting the gene panels[b][j] for block s, or -1 to withhold. A release must cite a candidate for that exact gene from the same batch. Never cite family, planned or NA mentions. POS denotes a pathogenic finding, VUS an uncertain variant and NEG an explicit negative. NA means no reportable finding is available. Never substitute a negative for an unavailable assay. The released value is the cited sentence's call.
3. Within each batch a block may use only one report row and a report row may serve only one block. Either gene may be withheld independently. No forced ranking or probability cutoff applies to releases. Ties are your decision and must resolve deterministically. Truth is unique. No partial credit for a matching call with the wrong source.

## Scoring

Let I[b,s,i] indicate the true report. For each block and target the gold ID G is the corresponding report's non-family, non-planned assessment ID if qualified, and −1 otherwise. A miss means Y differs from G on a qualified slot. A release has Y ≥ 0. Score provenance against the true owner of the cited row. Score insufficient material against the cited assessment's own H even when attributed to the wrong block. A release can incur both errors. The insufficient pool includes all patient assessments with call POS, VUS or NEG below their respective thresholds. It excludes NA, family and planned mentions.

| Loss | Numerator | Denominator | Pooled maximum | Any single regime |
|---|---|---|---:|---:|
| Link Brier | Sum of (P−I)² over b,s,i | Number of block-batch pairs (B×K per chart) | 0.0475 | 0.0618 |
| Finding miss | Misses on qualified POS or VUS | All qualified POS or VUS | 0.1310 | 0.2030 |
| Negative miss | Misses on qualified NEG | All qualified NEG | 0.1700 | 0.2510 |
| False attribution | Releases to a block other than the cited report's owner | All releases | 0.01676 | 0.0229 |
| Insufficient release | Releases from the insufficient pool | Size of the insufficient pool | 0.1060 | 0.1280 |

Sum numerators and denominators separately before division. A zero denominator gives zero. The pooled comparison covers all 12 hidden regimes of 512 independent charts each. The final column bounds every regime's raw loss separately. Compare unrounded values inclusively. The binary reward is one only if all hard checks and all ten pooled and worst-regime comparisons pass.

## Execution checks

The definition line must remain `    def reconcile(self, case):` with its original indentation. Keep the original score behavior (numerical check with absolute tolerance 1e-6 and relative tolerance 1e-5). Results must be identical on repeat calls and independent of chart order. Unscored interface and invariant checks include ties, absent dates or aliases, zero read depths and all-NA assessments. With all assessments NA, withhold every slot. Resolve ties deterministically even when identity is uninformative.

The offline verifier runs on two CPUs with two worker processes and a 600 second overall verification timeout. Its 3 GiB memory limit requires (parent peak RSS + twice the largest worker peak RSS) / 1024 ≤ 3072, using KiB for RSS. There is no speed term.
