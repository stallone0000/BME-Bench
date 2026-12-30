from pathlib import Path
import runpy
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s[:s.index('IDs and input')] + """The short-read aliquot is already available. The long-read aliquot arrives in **four successive batches** in scored panels. Each batch is a whole decision interval. Its complete contents are available together, but no subsequent batch is released until its output is committed. A molecule can occur in one or more batches with any intervening gaps. Input order within a batch has no biological significance. Across batches there can be abrupt changes in clipping, including recovery after a degraded batch.

### Fragment observations

The same amplified, spatially tagged library is split before sequencing. For each gene, the short-read data consist of a tuple of distinct (tag, UMI, positive integer fragment count) records, unique by tag and UMI within that gene. The tag belongs to the panel whitelist. The UMI obeys the format below. Counts include amplification and have no fixed relation to long-read depth. The fragment library may omit genuine molecules, include molecules absent from the long reads, and include low-count one-base UMI errors. Even an exact key match need not be from the same original. No short-only observation requires output or counts as long-read truth. Fragment order has no meaning.

### Long-read observations

""" + s[s.index('Before sequencing'):]
s=s.replace('Error frequencies vary across reads and panels. No error probabilities are supplied.', '''Error frequencies vary across reads and panels. The homopolymer can have elevated error. No error probabilities are supplied. The whitelist can contain groups sharing the entire right segment and pairs differing at only one left position. The depth and spatial abundance of a gene can be highly skewed.''')
s=s.replace('Mapped ends can jitter by up to four bases or be shortened substantially, potentially losing an exon. Endpoints can coincide by chance and short inserts can share a lower reporting limit.', '''The tag is at the transcript 3′ end. In the scored panels the transcripts are on the positive reference strand and the insert in tag-first order is the reverse complement of the spliced reference sequence. The first and last outer coordinates can jitter independently by up to four bases from the latent ends. There can also be substantial shortening at the 5′ end, including loss of the first exon. Surviving splice junctions are unchanged. Different molecules can have identical junctions and coincident ends.''')
s=s[:s.index('The locked entry')] + """The locked entry is `pipeline.Stream(whitelist, short_reads)`. The inputs are a list of distinct tag strings and a dictionary from integer gene IDs to tuples of fragment records. Each panel constructs one `Caller(whitelist)` and one `Filter()`. Both persist for that panel. Implement the two hooks below, retaining inheritance and base initialization. Do not override or patch fixed dispatch, anchor extraction, assignment construction, representative selection or the pipeline. Extra helper functions, instance state and subclass constructors calling the base constructors are allowed.

The verifier calls `stream.push(reads)` once per batch. Each input list contains (gene, blocks, sequence, qualities) tuples. The panel totals are 1–128 tags, 1–16 genes, 1–12,000 long reads and 0–12,000 fragment records. Structural probes can use one batch and an empty fragment table. Gene IDs may be negative or noncontiguous. A gene can be absent from either aliquot or any batch. """ + s[s.index('A read has an integer'):]
s=s.replace('before grouping.', 'before grouping the current batch.').replace('within this panel.', 'within this panel, continuous across batches.')
s=s.replace('once per observed gene, in order of first occurrence.', '''once per gene present in the current batch, in order of first occurrence there. At dispatch `self.gene` is its integer ID, `self.epoch` is the zero-based batch index, and `self.short_reads` is that gene’s tuple of fragment records or `()` if absent.''')
s=s.replace('All reads with a given predicted key within a gene constitute one family.', '''Return only assignments from the current call. Calls and omissions become irrevocable when the batch returns. Reusing the same key in a later batch appends to the existing family in that gene. All reads with a given predicted key within a gene constitute one family.''')
s=s.replace('The same ranking applies to truth.', '''The verifier takes the best of the batch representatives by that ranking for each global family. The same ranking applies to truth over all batches.''')
s=s[:s.index('There are twelve')] + """Structural checks require valid deterministic output, including repeat calls on new streams in the same worker. They have no accuracy floor. They cover single reads, close tags, mixed orientation, arbitrary gene IDs, up to 128 tags and repeated streams with missing genes. Family list order is ignored.

For scoring, concatenate the committed batches in arrival order. Compute the following losses separately for each complete panel. There are six regimes with six independent panels each. Take the arithmetic mean of the six panel losses per regime for each metric. The pooled value is the arithmetic mean of the six regime means, with equal weights. All 35 values must be at or below their respective limits. Comparisons use unrounded Python binary64 values with no additional tolerance. The regime label is unavailable at inference.

""" + s[s.index('Let N be'):]
s=s[:s.index('| Loss |')] + """| Loss | Definition |
|---|---|
| Spatial | Reads with wrong tag or omitted, divided by N |
| Identity | Reads with wrong molecule tuple or omitted, divided by N |
| Family | 1 minus the arithmetic mean of J(i) over all reads |
| Phantom | Number of elements of H absent from T divided by M |
| Lost representative | Number of elements of R absent from S divided by M |

| Regime | Spatial | Identity | Family | Phantom | Lost representative |
|---|---:|---:|---:|---:|---:|
""" + ''.join('| '+k+' | '+' | '.join(map(str,v.values()))+' |\n' for k,v in runpy.run_path('tests/metrics.py')['LIMITS'].items()) + """
""" + s[s.index('Passing all checks'):]
s=s.replace('No files from other panels,','Do not carry information between panels. No future batch access,')
p.write_text(s)
