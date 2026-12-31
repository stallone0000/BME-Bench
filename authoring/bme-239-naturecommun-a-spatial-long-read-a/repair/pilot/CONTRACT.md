# Spatial tag reconstruction contract

## Biological unit and observations

One panel is a stream of reads from a tissue section with a panel-specific whitelist of distinct spatial tags. Each amplified original is identified by the tuple (gene, spatial tag, UMI). UMI means unique molecular identifier. Every truth tuple represents exactly one original with at least one authentic long read. Recover its pre-amplification identity. Identical UMIs in different genes or spots remain distinct. Similar barcodes, even at one base difference, can both be active. Expression, amplification depth and the frequency of truncated reads vary. The short-read aliquot is already available. The long-read aliquot arrives in **four successive batches** in scored panels. Each batch is a whole decision interval. Its complete contents are available together, but no subsequent batch is released until its output is committed. A molecule can occur in one or more batches with any intervening gaps. Input order within a batch has no biological significance. Across batches there can be abrupt changes in clipping, including recovery after a degraded batch.

### Authentic and recombinant reads

An authentic long read carries the original’s cassette (spatial tag and UMI with flanking sequence) and insert. A recombinant carries the cassette from one original and the entire mapped insert from a different original of the same gene. Both originals also have authentic long reads somewhere in the panel. Either can appear after the recombinant. Exchange is enriched between transcripts sharing a terminal exon with nearby alternative 3′ ends. Other within-gene pairings occur too. Independent molecules can even have identical mapped extents. Recombinants undergo the same clipping, mapping, orientation and sequencing processes as authentic reads. Their incidence can rise and fall between batches.

**Omit recombinants.** They have no true family. Reporting one under any key counts as an escape, including under a genuine donor key. The reducer cannot distinguish them and they can contaminate membership or displace an authentic representative. The hidden status is never revealed. The limits apply to aggregate losses and allow for indistinguishable observations.

### Fragment observations

The same amplified, spatially tagged library is split before sequencing. For each gene, the short-read data consist of a tuple of distinct (tag, UMI, positive integer fragment count) records, unique by tag and UMI within that gene. The tag belongs to the panel whitelist. The UMI obeys the format below. Counts include amplification and have no fixed relation to long-read depth. The fragment library may omit genuine molecules, include molecules absent from the long reads, and include low-count one-base UMI errors. Even an exact key match need not be from the same original. No short-only observation requires output or counts as long-read truth. Fragment order has no meaning.

For each scored fragment key there is also one observed alignment start from a terminal fragment. It is a zero-based integer in [0,4096) in the same coordinate system as the long-read blocks. The start lies in the terminal exon, 25–210 bases upstream of the **latent exclusive** 3′ end of the short-read source. Size selection and fragmentation create an unknown preferred distance specific to each gene in each panel. Most distances cluster within a few tens of bases of that preference, with broad outliers. A short-read UMI error may inherit its source’s start. Unmatched records can come from other transcripts with their own ends. Starts measure neither full transcript length nor long-read extent directly. Structural checks may omit the start data.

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

The tag is the concatenation of its two segments in that order. All strings use uppercase A,C,G,T. Original UMIs include random draws and enriched one-base neighbors. Copies inherit the original tag and UMI of the cassette donor. A copy can acquire a one-base UMI substitution before sequencing, still in the allowed alphabet. Quality describes sequencing of that copy, so this substitution need not have low quality. The sequenced end can lose any prefix through the entire left segment inclusive. Substitutions, insertions and deletions affect the remaining tag region including anchors and tail. Errors can concentrate at the exposed end. The stored direction can be reversed and complemented. Quality travels with the observed base, including inserted bases. Values are integer Phred-like confidence scores from 5 through 23. Higher generally means more reliable. For the synthetic cassette including primer, linker and tail, correct bases have scores drawn uniformly from 9–23, inserted bases from 5–15 and substituted bases from 5–16, inclusive. The insert itself carries a placeholder score of 15. Error frequencies vary across reads and panels. The homopolymer can have elevated error. No error probabilities are supplied. The whitelist can contain groups sharing the entire right segment and pairs differing at only one left position. The depth and spatial abundance of a gene can be highly skewed. The regimes emphasize progressive prefix loss (wash), high base error (burst), concentrated expression with recurrent ends and reduced fragment coverage (crowd), and abrupt degradation and recovery with a large unmatched fragment pool (reload). All include 5′ shortening, fragment dropout, one-base neighbors and changing recombinant burden.

Mapped gene and exon blocks are supplied, with no multimapping. Blocks describe the observed insert in increasing gene-local reference coordinates, zero-based, half-open, in bases. They have positive lengths, disjoint interiors and intervening introns. Span is last exclusive end minus first start, including introns. Copies of the same insert source have a common latent extent. The tag is at the transcript 3′ end. In the scored panels the transcripts are on the positive reference strand and the insert in tag-first order is the reverse complement of the spliced reference sequence. The first and last outer coordinates can jitter independently by up to four bases from the latent ends. There can also be substantial shortening at the 5′ end, including loss of the first exon. Surviving splice junctions are unchanged. Different molecules can have identical junctions and coincident ends. Sequence direction does not change these coordinates. The reference origin is local to the gene. No genome or external reference is needed.

## Python interface

The locked entry is `pipeline.Stream(whitelist, short_reads, fragment_starts=None)`. The inputs are a list of distinct tag strings and a dictionary from integer gene IDs to tuples of fragment records. The optional third argument is a dictionary mapping integer genes to dictionaries from (tag, UMI) pairs to fragment starts. Each panel constructs one `Caller(whitelist)` and one `Filter()`. Both persist for that panel. Implement the two hooks below, retaining inheritance and base initialization. Do not override or patch fixed dispatch, anchor extraction, assignment construction, representative selection or the pipeline. Extra helper functions, instance state and subclass constructors calling the base constructors are allowed.

The verifier calls `stream.push(reads)` once per batch. Each input list contains (gene, blocks, sequence, qualities) tuples. The panel totals are 1–128 tags, 1–16 genes, 1–12,000 long reads and 0–12,000 fragment records. Structural probes can use one to four batches, an empty fragment table and a fully corrupted window pair with arbitrary bases and confidence scores in range. A batch may be empty. Gene IDs may be negative or noncontiguous. A gene can be absent from either aliquot or any batch. A read has an integer gene ID, a list of 2–3 coordinate pairs within [0,4096], a sequence string of the first and last 120 sequenced bases concatenated, and a matching list of qualities. The two windows do not overlap. No padding or interpolation is applied. The hidden panels have enough reads to define every ratio.

### caller.py

`Caller._find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits)` is called once per read in input order before grouping the current batch.

* `read_id` is the zero-based input index within this panel, continuous across batches. `seq` and `q` are the fixed front end's proposed tag-first window of 120 bases and its 120 integer scores. Orientation is an estimate. The higher linker support wins, with the original leading window first on a tie.
* `start,end` are estimated linker coordinates in that window, both zero-based **inclusive**, with fallback (29,46). `polyt` is an estimated zero-based first tail base or -1 if unavailable. These estimates may be wrong. `hits` is a possibly empty list of (tag string, integer hit count, list of zero-based hit offsets in the provisional concatenated tag query). Exact definitions, boundary behavior and ordering for the supplied observations are in `anchors.py`. The entire whitelist is available as `self.barcode_indexer.seq_list`. Hit membership imposes no restriction on an answer.
* Return any in-memory Python object. It travels unchanged as the read's `evidence`. No intermediate score or format is required.

### umi_filtering.py

`Filter._construct_umi_dict(self, molecule_list)` is called once per gene present in the current batch, in order of first occurrence there. At dispatch `self.gene` is its integer ID, `self.epoch` is the zero-based batch index, and `self.short_reads` is that gene’s tuple of fragment records or `()` if absent. The corresponding start dictionary is available as `self.fragment_starts`, defaulting to `{}` when absent. Its keys are (tag, UMI) tuples of strings. The hook argument is a list of frozen `ReadAssignment` objects in input order with fields `read_id`, `span`, `corrected_exons` (tuple of coordinate tuples) and `evidence`.

Return a dictionary mapping each reported **(whitelisted tag string, valid original-format UMI string)** to a nonempty list of its input assignments in increasing ID order. Return only assignments from the current call. Calls and omissions become irrevocable when the batch returns. Reusing the same key in a later batch appends to the existing family in that gene. All reads with a given predicted key within a gene constitute one family. Keys must be distinct two-tuples of built-in Python strings. A read may occur at most once and only within its own gene. Omissions are abstentions. Do not alter the assignments. The fixed reducer emits one representative per family, chosen by greatest number of exon blocks, then greatest span, then smallest read ID. The verifier takes the best of the batch representatives by that ranking for each global family. The same ranking applies to authentic truth members over all batches. Dictionary order does not affect scores. Equal-confidence inferences are your decision. Make them deterministic.

## Evaluation

Structural checks require valid deterministic output, including repeat calls on new streams in the same worker. They have no accuracy floor. They cover single reads, close tags, mixed orientation, arbitrary gene IDs, up to 128 tags and repeated streams with missing genes. Family list order is ignored.

For scoring, concatenate the committed batches in arrival order. Compute the following losses separately for each complete panel. The primary suite has four regimes in table order with nineteen independent panels each. For each loss, sum the nineteen values in panel order and divide by nineteen. For the pooled value sum the four regime means in table order and divide by four. All 25 primary values must be at or below the corresponding limits. Regime and pooled sums use Python built-in `sum`. Accumulate J(i) by successive floating-point additions starting at 0.0. Comparisons use unrounded Python binary64 values with no additional tolerance. No regime label, truth or score is available during inference.

Let N be the number of authentic reads, C the number of recombinants, T the set of authentic molecule tuples, H the set of all reported tuples and M = |T|. All tuples include the gene. N, C and M are positive on scored panels. For each authentic read i, A(i) contains all IDs in its true family including i. B(i) contains all read IDs in its predicted family including any reported recombinants, or is empty if i was omitted. J(i) is the size of their intersection divided by the size of their union. R and S are sets of (molecule tuple, representative ID) for true and reported families. An omitted read has no reported key.

| Loss | Definition |
|---|---|
| Spatial | Number of authentic reads with wrong tag or omitted, divided by N |
| Family | 1 minus (sum of J(i) over authentic reads in increasing ID order divided by N) |
| Phantom | Number of elements of H absent from T divided by M |
| Lost representative | Number of elements of R absent from S divided by M |
| Escape | Number of recombinants reported under any key divided by C |

| Regime | Spatial | Family | Phantom | Lost representative | Escape |
|---|---:|---:|---:|---:|---:|
| wash | 0.041292 | 0.050731 | 0.15389 | 0.111781 | 0.242333 |
| burst | 0.049437 | 0.080865 | 0.186274 | 0.129025 | 0.270502 |
| crowd | 0.056416 | 0.098453 | 0.246057 | 0.175956 | 0.364335 |
| reload | 0.054879 | 0.071918 | 0.197225 | 0.137014 | 0.293798 |
| pooled | 0.049825 | 0.074474 | 0.193221 | 0.136578 | 0.288795 |

### Robustness across library preparations

An additional nineteen independent panels per regime vary fragment dispersion, capture, expression skew and UMI crowding. They use the same observation rules, interfaces and losses. Each panel has its own stream. In each regime, additional panel indices 0 through 18 cycle through three preparation conditions in order, with indices 0, 3, 6 and so on in the first condition. No condition label is supplied.

* For each of these twelve regime and preparation combinations, average each loss over its seven or six panels in increasing index order. Each mean must be at most **1.5 times the combined regime limit** below.
* For each regime, average each loss over all nineteen additional panels in index order. The combined regime loss is the sum of the primary mean and this additional mean divided by two.
* The combined pooled loss is the sum of the four combined regime losses in table order divided by four. Both levels must satisfy the following table. Use the same unrounded binary64 arithmetic and built-in sums throughout.

| Combined | Spatial | Family | Phantom | Lost representative | Escape |
|---|---:|---:|---:|---:|---:|
| wash | 0.022695 | 0.052180 | 0.027238 | 0.069840 | 0.153981 |
| burst | 0.025613 | 0.065372 | 0.056175 | 0.085040 | 0.180834 |
| crowd | 0.031658 | 0.102707 | 0.066444 | 0.136863 | 0.298969 |
| reload | 0.027797 | 0.063574 | 0.060068 | 0.098137 | 0.188044 |
| pooled | 0.025348 | 0.066763 | 0.049379 | 0.091707 | 0.193311 |

Passing all checks earns 1.0. Invalid family output, a crash, a timeout, or any failed limit earns 0.0.

## Execution

Use offline Python 3 on CPU. You can add top-level Python modules and compiled Linux ARM64 shared libraries. Build them before submission. The worker copies regular top-level `.py` and `.so` files from `/workspace` into a clean directory, except reserved `anchors.py`, `families.py`, `pipeline.py`, `worker.py` and `smoke.py`. It supplies the original fixed modules, runs isolated Python with the clean directory first on the import path, and reuses that interpreter across panels. No symlinks. Use only the provided inputs for inference. Do not carry information between panels. Do not modify the inputs. No future batch access, external services, subprocesses, grader inspection or standard stream I/O. Treat the directory as read-only. The inference worker has a 2688 MiB address space limit, two CPUs and a 580 second whole-suite verification deadline including data generation, transfers and scoring. The outer timeout is 600 seconds. The container has 8192 MiB storage, 4096 MiB memory, no GPU and two CPUs. The agent time budget is 3600 seconds. The public smoke exercises only the interface and permits empty output.
