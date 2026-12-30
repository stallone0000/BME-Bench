# Spatial tag reconstruction contract

## Biological unit and observations

One panel is a stream of reads from a tissue section with a panel-specific whitelist of distinct spatial tags. Each amplified original is identified by the tuple (gene, spatial tag, UMI). UMI means unique molecular identifier. Every truth tuple occurs at least once and represents exactly one molecule. Identical UMIs in different genes or spots remain distinct. Similar barcodes, even at one base difference, can both be active. Expression, amplification depth and the frequency of truncated reads vary. IDs and input order carry no biological meaning. No timing, cross-panel information or online constraint applies.

Before sequencing errors and in tag-first orientation, the order of bases is

| Field | Content |
|---|---|
| Primer | TACACGACGCTCTTCCGATCT |
| Left spatial segment | first 8 bases of the 14-base tag |
| Linker | TCTTCAGCGTTCCCGAGA |
| Right spatial segment | last 6 bases of the same tag |
| UMI | 9 bases with each of the last two in A,C,G |
| Tail | 30 T bases |
| Insert | gene-derived sequence |

The tag is the concatenation of its two segments in that order. All strings use uppercase A,C,G,T. UMIs are random subject to the stated restrictions. Replicates share the original tag and UMI. The sequenced end can lose any prefix through the entire left segment inclusive. Substitutions, insertions and deletions affect the remaining tag region including anchors and tail. Errors can concentrate at the exposed end. The stored direction can be reversed and complemented. Quality travels with the observed base, including inserted bases. Values are integer Phred-like confidence scores from 5 through 23. Higher generally means more reliable. For the synthetic tag region, correct bases have scores drawn uniformly from 9–23, inserted bases from 5–15 and substituted bases from 5–16, inclusive. The insert itself carries a placeholder score of 15. Error frequencies vary across reads and panels. No error probabilities are supplied.

Mapped gene and exon blocks are supplied, with no multimapping. Blocks describe the observed insert in increasing gene-local reference coordinates, zero-based, half-open, in bases. They have positive lengths, disjoint interiors and intervening introns. Span is last exclusive end minus first start, including introns. Replicates have a common latent insert extent. Mapped ends can jitter by up to four bases or be shortened substantially, potentially losing an exon. Endpoints can coincide by chance and short inserts can share a lower reporting limit. Sequence direction does not change these coordinates. The reference origin is local to the gene. No genome or external reference is needed.

## Python interface

The locked entry is `pipeline.process(whitelist, reads)`. Each invocation constructs one `Caller(whitelist)` and one `Filter()`. Implement both hooks below, retaining inheritance and the base initialization. Base dispatch, anchor extraction, assignment construction and representative selection are fixed. Do not override or patch them. There may be 1–128 tags, 1–16 genes and 1–12,000 reads per invocation. The grouped calls can be unbalanced. A read has an integer gene ID, a list of 2–3 coordinate pairs within [0,4096], a sequence string of the first and last 120 sequenced bases concatenated, and a matching list of qualities. The two windows do not overlap. No padding or interpolation is applied. The hidden panels have enough reads to define every ratio.

### caller.py

`Caller._find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits)` is called once per read in input order before grouping.

* `read_id` is the zero-based input index within this panel. `seq` and `q` are the fixed front end's proposed tag-first window of 120 bases and its 120 integer scores. Orientation is an estimate. The higher linker support wins, with the original leading window first on a tie.
* `start,end` are estimated linker coordinates in that window, both zero-based **inclusive**, with fallback (29,46). `polyt` is an estimated zero-based first tail base or -1 if unavailable. These estimates may be wrong. `hits` is a possibly empty list of (tag string, integer hit count, list of zero-based hit offsets in the provisional concatenated tag query). Exact definitions, boundary behavior and ordering for the supplied observations are in `anchors.py`. The entire whitelist is available as `self.barcode_indexer.seq_list`. Hit membership imposes no restriction on an answer.
* Return any in-memory Python object. It travels unchanged as the read's `evidence`. No intermediate score or format is required.

### umi_filtering.py

`Filter._construct_umi_dict(self, molecule_list)` is called once per observed gene, in order of first occurrence. Its argument is a list of frozen `ReadAssignment` objects in input order with fields `read_id`, `span`, `corrected_exons` (tuple of coordinate tuples) and `evidence`.

Return a dictionary mapping each reported **(whitelisted tag string, valid original-format UMI string)** to a nonempty list of its input assignments in increasing ID order. All reads with a given predicted key within a gene constitute one family. Keys must be distinct. A read may occur at most once and only within its own gene. Omissions are abstentions. Do not alter the assignments. The fixed reducer emits one representative per family, chosen by greatest number of exon blocks, then greatest span, then smallest read ID. The same ranking applies to truth. Dictionary order does not affect scores. Equal-confidence inferences are your decision. Make them deterministic.

## Evaluation

There are twelve regimes, each with three independent panels. Compute each loss separately per panel, take the arithmetic mean of the three values for each regime and then aggregate each metric. For identity, family disagreement, phantom molecules and lost representatives take the unweighted arithmetic mean over all twelve regimes. Spatial errors shift expression between spots, so the spatial aggregate is the arithmetic mean of the two largest regime spatial losses (including ties with multiplicity). All five aggregates and **every** regime must be at or below the respective limits. Comparisons use unrounded Python binary64 values with no additional tolerance.

Let N be the read count, T the set of true molecule tuples, H the set of reported tuples and M = |T|. Every tuple includes the gene. For each read i, let A(i) contain all read IDs in its true family including i. Let B(i) contain all read IDs in its predicted family including i, or be empty if i was omitted. J(i) is the size of their intersection divided by the size of their union. R and S are sets of (molecule tuple, representative ID) for true and reported families.

| Loss | Definition | Aggregate ceiling | Each regime ceiling |
|---|---|---:|---:|
| Spatial | reads with wrong tag or omitted, divided by N | 0.0187 | 0.0206 |
| Identity | reads with wrong molecule tuple or omitted, divided by N | 0.05625 | 0.109 |
| Family disagreement | 1 minus the arithmetic mean of J(i) over all reads | 0.0301 | 0.054 |
| Phantom molecules | number of elements of H absent from T divided by M | 0.155 | 0.267 |
| Lost representatives | number of elements of R absent from S divided by M | 0.133 | 0.240 |

Passing all checks earns 1.0. Invalid family output, a crash, a timeout, or any failed limit earns 0.0.

## Execution

Use offline Python 3 on CPU. You can add top-level Python modules and compiled Linux ARM64 shared libraries. Build them before submission. The worker copies regular top-level `.py` and `.so` files from `/workspace` into a clean directory, except reserved `anchors.py`, `families.py`, `pipeline.py`, `worker.py` and `smoke.py`. It supplies the original fixed modules, runs isolated Python with the clean directory first on the import path, and reuses that interpreter across panels. No symlinks. Use only the provided inputs for inference. No files from other panels, external services, subprocesses, grader inspection or standard stream I/O. Treat the directory as read-only. The inference worker has a 2688 MiB address space limit, two CPUs and a 580 second whole-suite verification deadline including data generation, transfers and scoring. The outer timeout is 600 seconds. The public smoke exercises only the interface and permits empty output.
