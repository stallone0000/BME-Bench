# Spatial tag reconstruction contract

## Biological unit and observations

One panel is a stream of reads from a tissue section with a panel-specific whitelist of distinct spatial tags. Each amplified original is identified by the tuple (gene, spatial tag, UMI). UMI means unique molecular identifier. Every truth tuple occurs at least once and represents exactly one molecule. Identical UMIs in different genes or spots remain distinct. Similar barcodes, even at one base difference, can both be active. Expression, amplification depth and the frequency of truncated reads vary. The short-read aliquot is already available. The long-read aliquot arrives in **four successive batches** in scored panels. Each batch is a whole decision interval. Its complete contents are available together, but no subsequent batch is released until its output is committed. A molecule can occur in one or more batches with any intervening gaps. Input order within a batch has no biological significance. Across batches there can be abrupt changes in clipping, including recovery after a degraded batch.

### Fragment observations

The same amplified, spatially tagged library is split before sequencing. For each gene, the short-read data consist of a tuple of distinct (tag, UMI, positive integer fragment count) records, unique by tag and UMI within that gene. The tag belongs to the panel whitelist. The UMI obeys the format below. Counts include amplification and have no fixed relation to long-read depth. The fragment library may omit genuine molecules, include molecules absent from the long reads, and include low-count one-base UMI errors. Even an exact key match need not be from the same original. No short-only observation requires output or counts as long-read truth. Fragment order has no meaning.

### Long-read observations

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

The tag is the concatenation of its two segments in that order. All strings use uppercase A,C,G,T. UMIs are random subject to the stated restrictions. Replicates share the original tag and UMI. The sequenced end can lose any prefix through the entire left segment inclusive. Substitutions, insertions and deletions affect the remaining tag region including anchors and tail. Errors can concentrate at the exposed end. The stored direction can be reversed and complemented. Quality travels with the observed base, including inserted bases. Values are integer Phred-like confidence scores from 5 through 23. Higher generally means more reliable. For the synthetic tag region, correct bases have scores drawn uniformly from 9–23, inserted bases from 5–15 and substituted bases from 5–16, inclusive. The insert itself carries a placeholder score of 15. Error frequencies vary across reads and panels. The homopolymer can have elevated error. No error probabilities are supplied. The whitelist can contain groups sharing the entire right segment and pairs differing at only one left position. The depth and spatial abundance of a gene can be highly skewed. The regimes emphasize progressive left-side loss (wash), high base error (burst), reduced short-read coverage (dropout), concentrated expression (crowd), 5′ shortening (short) and changing clipping with many unmatched fragments (reload).

Mapped gene and exon blocks are supplied, with no multimapping. Blocks describe the observed insert in increasing gene-local reference coordinates, zero-based, half-open, in bases. They have positive lengths, disjoint interiors and intervening introns. Span is last exclusive end minus first start, including introns. Replicates have a common latent insert extent. The tag is at the transcript 3′ end. In the scored panels the transcripts are on the positive reference strand and the insert in tag-first order is the reverse complement of the spliced reference sequence. The first and last outer coordinates can jitter independently by up to four bases from the latent ends. There can also be substantial shortening at the 5′ end, including loss of the first exon. Surviving splice junctions are unchanged. Different molecules can have identical junctions and coincident ends. Sequence direction does not change these coordinates. The reference origin is local to the gene. No genome or external reference is needed.

## Python interface

The locked entry is `pipeline.Stream(whitelist, short_reads)`. The inputs are a list of distinct tag strings and a dictionary from integer gene IDs to tuples of fragment records. Each panel constructs one `Caller(whitelist)` and one `Filter()`. Both persist for that panel. Implement the two hooks below, retaining inheritance and base initialization. Do not override or patch fixed dispatch, anchor extraction, assignment construction, representative selection or the pipeline. Extra helper functions, instance state and subclass constructors calling the base constructors are allowed.

The verifier calls `stream.push(reads)` once per batch. Each input list contains (gene, blocks, sequence, qualities) tuples. The panel totals are 1–128 tags, 1–16 genes, 1–12,000 long reads and 0–12,000 fragment records. Structural probes can use one batch and an empty fragment table. Gene IDs may be negative or noncontiguous. A gene can be absent from either aliquot or any batch. A read has an integer gene ID, a list of 2–3 coordinate pairs within [0,4096], a sequence string of the first and last 120 sequenced bases concatenated, and a matching list of qualities. The two windows do not overlap. No padding or interpolation is applied. The hidden panels have enough reads to define every ratio.

### caller.py

`Caller._find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits)` is called once per read in input order before grouping the current batch.

* `read_id` is the zero-based input index within this panel, continuous across batches. `seq` and `q` are the fixed front end's proposed tag-first window of 120 bases and its 120 integer scores. Orientation is an estimate. The higher linker support wins, with the original leading window first on a tie.
* `start,end` are estimated linker coordinates in that window, both zero-based **inclusive**, with fallback (29,46). `polyt` is an estimated zero-based first tail base or -1 if unavailable. These estimates may be wrong. `hits` is a possibly empty list of (tag string, integer hit count, list of zero-based hit offsets in the provisional concatenated tag query). Exact definitions, boundary behavior and ordering for the supplied observations are in `anchors.py`. The entire whitelist is available as `self.barcode_indexer.seq_list`. Hit membership imposes no restriction on an answer.
* Return any in-memory Python object. It travels unchanged as the read's `evidence`. No intermediate score or format is required.

### umi_filtering.py

`Filter._construct_umi_dict(self, molecule_list)` is called once per gene present in the current batch, in order of first occurrence there. At dispatch `self.gene` is its integer ID, `self.epoch` is the zero-based batch index, and `self.short_reads` is that gene’s tuple of fragment records or `()` if absent. Its argument is a list of frozen `ReadAssignment` objects in input order with fields `read_id`, `span`, `corrected_exons` (tuple of coordinate tuples) and `evidence`.

Return a dictionary mapping each reported **(whitelisted tag string, valid original-format UMI string)** to a nonempty list of its input assignments in increasing ID order. Return only assignments from the current call. Calls and omissions become irrevocable when the batch returns. Reusing the same key in a later batch appends to the existing family in that gene. All reads with a given predicted key within a gene constitute one family. Keys must be distinct two-tuples of built-in Python strings. A read may occur at most once and only within its own gene. Omissions are abstentions. Do not alter the assignments. The fixed reducer emits one representative per family, chosen by greatest number of exon blocks, then greatest span, then smallest read ID. The verifier takes the best of the batch representatives by that ranking for each global family. The same ranking applies to truth over all batches. Dictionary order does not affect scores. Equal-confidence inferences are your decision. Make them deterministic.

## Evaluation

Structural checks require valid deterministic output, including repeat calls on new streams in the same worker. They have no accuracy floor. They cover single reads, close tags, mixed orientation, arbitrary gene IDs, up to 128 tags and repeated streams with missing genes. Family list order is ignored.

For scoring, concatenate the committed batches in arrival order. Compute the following losses separately for each complete panel. There are six regimes with six independent panels each. Take the arithmetic mean of the six panel losses per regime for each metric. The pooled value is the arithmetic mean of the six regime means, with equal weights. All 35 values must be at or below their respective limits. Comparisons use unrounded Python binary64 values with no additional tolerance. The regime label is unavailable at inference.

Let N be the read count, T the set of true molecule tuples, H the set of reported tuples and M = |T|. Every tuple includes the gene. For each read i, let A(i) contain all read IDs in its true family including i. Let B(i) contain all read IDs in its predicted family including i, or be empty if i was omitted. J(i) is the size of their intersection divided by the size of their union. R and S are sets of (molecule tuple, representative ID) for true and reported families.

| Loss | Definition |
|---|---|
| Spatial | Reads with wrong tag or omitted, divided by N |
| Identity | Reads with wrong molecule tuple or omitted, divided by N |
| Family | 1 minus the arithmetic mean of J(i) over all reads |
| Phantom | Number of elements of H absent from T divided by M |
| Lost representative | Number of elements of R absent from S divided by M |

| Regime | Spatial | Identity | Family | Phantom | Lost representative |
|---|---:|---:|---:|---:|---:|
| wash | 0.05046 | 0.08301 | 0.08329 | 0.22353 | 0.10617 |
| burst | 0.08036 | 0.12468 | 0.13567 | 0.34844 | 0.14933 |
| dropout | 0.06633 | 0.12059 | 0.12134 | 0.34519 | 0.15293 |
| crowd | 0.063 | 0.11035 | 0.11701 | 0.29861 | 0.13407 |
| short | 0.06789 | 0.11492 | 0.12123 | 0.3304 | 0.14105 |
| reload | 0.07217 | 0.11228 | 0.12504 | 0.30998 | 0.13675 |
| pooled | 0.06661 | 0.11103 | 0.11726 | 0.30936 | 0.13628 |

Passing all checks earns 1.0. Invalid family output, a crash, a timeout, or any failed limit earns 0.0.

## Execution

Use offline Python 3 on CPU. You can add top-level Python modules and compiled Linux ARM64 shared libraries. Build them before submission. The worker copies regular top-level `.py` and `.so` files from `/workspace` into a clean directory, except reserved `anchors.py`, `families.py`, `pipeline.py`, `worker.py` and `smoke.py`. It supplies the original fixed modules, runs isolated Python with the clean directory first on the import path, and reuses that interpreter across panels. No symlinks. Use only the provided inputs for inference. Do not carry information between panels. No future batch access, external services, subprocesses, grader inspection or standard stream I/O. Treat the directory as read-only. The inference worker has a 2688 MiB address space limit, two CPUs and a 580 second whole-suite verification deadline including data generation, transfers and scoring. The outer timeout is 600 seconds. The public smoke exercises only the interface and permits empty output.
