# Specimen-linked evidence retrieval

## Integration

Edit the body of `GraphReranker.reconcile(self, case)` in `reranker.py`. Leave the supplied prefix before its definition unchanged, including whitespace. You may add methods and module-level helpers below it and import packages there or locally. Put all submission code in this module. The verifier runs the original graph builder and score stage, then calls the submitted method on a newly constructed default instance per chart. Other entry points and edits to the graph builder have no effect. The process handles multiple independent charts. Return only from the supplied input, with no state learned across cases, external data, network, file access, test inspection or changes to the harness. Use deterministic CPU computation. The environment includes NumPy, SciPy and NetworkX.

## One chart

This is retrospective retrieval. Every chart concerns one patient and all reports are available together. There are K signed reference blocks and B batches of previously unlinked reports. Each batch covers a distinct pair of genes, with **one report per block**, independently reordered. Each report concerns exactly one registered block, including when both assays are unavailable. The assays in a report share their source. There is no cross-batch alignment of row numbers. Reports from different blocks can contain identical findings. All labels refer to exact physical provenance, even for two regions of the same tumor.

The input is a dictionary. All indexing starts at zero. Let T = B + 1. The evaluated workload has B = 8, K = 5 and L = 14 identity loci. The tiny interface example uses B = 1, K = 2 and L = 3. In tensors with T slices, slice 0 is the reference register in block order and slice b+1 is batch b in report order. The register is never a release candidate.

* `panels[b][j]` names the canonical gene at position j in batch b, j in {0,1}. No gene occurs in multiple panels.
* `depth` and `alt` are integer arrays [T,K,L] in reads. The same locus order is used everywhere in the chart. Depth is total coverage including alternate reads, 0 ≤ alt ≤ depth. At depth zero neither allele has been observed. The identity panel is distinct from the diagnostic genes. Its uncertain measurements do not themselves establish diagnostic calls.
* `purity` is a floating array [T,K] of estimated tumor fractions in (0,1]. The samples are related. Some somatic identity variants descend from a shared clone, others occur in only a subset of blocks. Heterozygous diploid signals are diluted by non-tumor cells and subclonality. Aliquots can differ in cellularity, and its estimate is noisy. Coverage, allelic sampling, missing loci and background substitution errors vary. Errors can be correlated within an assay batch. The register sequencing is also noisy.
* `day` is a floating array [T,K] in integer calendar days relative to an arbitrary common chart origin. Day zero and negative days are valid. The register contains collection dates. Reports carry noisy estimates of collection dates, possibly with shared administrative offsets. NaN indicates no date. Equal dates are possible. There is no cutoff, age window, interpolation, clipping, wrapping, or time-based precedence.
* `affinity` is a finite nonnegative floating array [T*K,T*K] from the supplied scorer. Row or column t*K+i refers to row i in slice t. Entry [u,v] scores context u against reference v (any chart row). The graph uses up to three extracted accession fields per report. Register fields are complete and distinct between blocks. In reports the corresponding aliases may be lost or confused with another block's field. Similarities reflect both direct and indirect context, can exceed one and need not be symmetric. Zero can mean no surviving fields. Only the scores are exposed.
* `candidates[gene]` is a list of retrieved sentence dictionaries in ascending integer `id` order. The order conveys no priority. `row` is the local report index i within the gene's batch. `text` is the sentence. Canonical `gene`, `call`, Boolean `family` and `planned` are supplied mention annotations and are authoritative. Each report has one non-family, non-planned assessment per panel gene. Further mentions can refer to a relative or a hypothetical result. Extra graph attributes (label, original_text, note_id, note_date and strength) are descriptive. IDs are unique nonnegative integers local to the chart. Treat them as opaque. There is no padding.

## Return value and hard invariants

Return a pair of NumPy arrays or equivalent nested numeric lists `(P, Y)`.

1. P has shape [B,K,K]. P[b,s,i] is the probability that block s owns report row i in batch b. Include all links even for unavailable assays. Every entry must be real and finite in [0,1]. Both row sums and column sums per batch must differ from 1 by at most 0.000001 in absolute value.
2. Y has shape [B,K,2] with integer entries. Y[b,s,j] is **one sentence ID** supporting the gene panels[b][j] for block s, or -1 to withhold. A release must cite a candidate for that exact gene from the same batch. Never cite family, planned or NA mentions. POS denotes a pathogenic finding, VUS an uncertain variant and NEG an explicit negative. NA means no reportable finding is available. Never substitute a negative for an unavailable assay. The released value is the cited sentence's call.
3. Within each batch a block may use only one report row and a report row may serve only one block. Either gene may be withheld independently. No forced ranking or probability cutoff applies to releases. Ties are your decision and must resolve deterministically. Truth is unique. No partial credit for a matching call with the wrong source.

## Scoring

Let I[b,s,i] be the hidden indicator of the true report, and G[b,s,j] the ID of its non-family, non-planned assessment or -1 when that assessment is NA. A slot is wrong when Y differs from G. Releases have Y ≥ 0. All five losses are minimized. Aggregate each numerator and denominator separately over the indicated charts before division. A zero denominator gives zero.

| Loss | Numerator | Denominator | Pooled maximum | Maximum adjusted regime loss |
|---|---|---|---:|---:|
| Link Brier | Sum of (P−I)² over b,s,i | Number of block-batch pairs (B*K per chart) | 0.162 | 0.182 |
| Finding miss | Wrong slots with true POS or VUS | All true POS or VUS slots | 0.156 | 0.171 |
| Negative miss | Wrong slots with true NEG | All true NEG slots | 0.155 | 0.175 |
| False attribution | Wrong released slots | All released slots | 0.072 | 0.088 |
| Unsupported release | Releases where G = -1 | All slots with G = -1 | 0.049 | 0.069 |

The binary reward is one only if every hard invariant holds and all ten inclusive comparisons pass, using unrounded values. The pooled column covers 12 hidden regimes of 512 independent charts each. The last column bounds the largest adjusted single-regime loss on each axis separately. Nine regimes use the raw loss. Three regimes with reduced molecular identifiability (low tumor fraction, damaged archival DNA or limited clonal diversity) use the raw loss divided by 1.16. Regime assignments are fixed before evaluation and hidden from the retriever. The pooled scores always use raw counts. The task is offline with two CPUs and a 3 GiB working memory budget. The overall verification timeout is 600 seconds. No speed term contributes to the score.
