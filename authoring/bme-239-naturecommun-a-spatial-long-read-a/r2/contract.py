from pathlib import Path
p=Path("environment/CONTRACT.md")
s=p.read_text()
s=s.replace('Every truth tuple occurs at least once and represents exactly one molecule.', 'Every truth tuple represents exactly one original with at least one authentic long read. Recover its pre-amplification identity.')
i=s.index('### Fragment observations')
s=s[:i]+'''### Authentic and recombinant reads

An authentic long read carries the original’s cassette (spatial tag and UMI with flanking sequence) and insert. A recombinant carries the cassette from one original and the entire mapped insert from a different original of the same gene. Both originals also have authentic long reads somewhere in the panel. Either can appear after the recombinant. Exchange is enriched between transcripts sharing a terminal exon with nearby alternative 3′ ends. Other within-gene pairings occur too. Independent molecules can even have identical mapped extents. Recombinants undergo the same clipping, mapping, orientation and sequencing processes as authentic reads. Their incidence can rise and fall between batches.

**Omit recombinants.** They have no true family. Reporting one under any key counts as an escape, including under a genuine donor key. The reducer cannot distinguish them and they can contaminate membership or displace an authentic representative. The hidden status is never revealed. The limits apply to aggregate losses and allow for indistinguishable observations.

'''+s[i:]
s=s.replace('### Long-read observations','''For each scored fragment key there is also one observed alignment start from a terminal fragment. It is a zero-based integer in [0,4096) in the same coordinate system as the long-read blocks. The start lies in the terminal exon, 25–210 bases upstream of the **latent exclusive** 3′ end of the short-read source. Size selection and fragmentation create an unknown preferred distance specific to each gene in each panel. Most distances cluster within a few tens of bases of that preference, with broad outliers. A short-read UMI error may inherit its source’s start. Unmatched records can come from other transcripts with their own ends. Starts measure neither full transcript length nor long-read extent directly. Structural checks may omit the start data.

### Long-read observations''')
s=s.replace('UMIs are random subject to the stated restrictions. Replicates share the original tag and UMI.', 'Original UMIs include random draws and enriched one-base neighbors. Copies inherit the original tag and UMI of the cassette donor. A copy can acquire a one-base UMI substitution before sequencing, still in the allowed alphabet. Quality describes sequencing of that copy, so this substitution need not have low quality.')
s=s.replace('For the synthetic tag region,','For the synthetic cassette including primer, linker and tail,')
s=s.replace('progressive left-side loss (wash), high base error (burst), reduced short-read coverage (dropout), concentrated expression (crowd), 5′ shortening (short) and changing clipping with many unmatched fragments (reload).','progressive prefix loss (wash), high base error (burst), concentrated expression with recurrent ends and reduced fragment coverage (crowd), and abrupt degradation and recovery with a large unmatched fragment pool (reload). All include 5′ shortening, fragment dropout, one-base neighbors and changing recombinant burden.')
s=s.replace('Replicates have a common latent insert extent.', 'Copies of the same insert source have a common latent extent.')
s=s.replace('pipeline.Stream(whitelist, short_reads)', 'pipeline.Stream(whitelist, short_reads, fragment_starts=None)').replace('tuples of fragment records. Each','tuples of fragment records. The optional third argument is a dictionary mapping integer genes to dictionaries from (tag, UMI) pairs to fragment starts. Each')
s=s.replace('Structural probes can use one batch and an empty fragment table.', 'Structural probes can use one to four batches, an empty fragment table and a fully corrupted window pair with arbitrary bases and confidence scores in range. A batch may be empty.')
s=s.replace('Its argument is a list', 'The corresponding start dictionary is available as `self.fragment_starts`, defaulting to `{}` when absent. Its keys are (tag, UMI) tuples of strings. The hook argument is a list')
s=s.replace('The same ranking applies to truth over all batches.', 'The same ranking applies to authentic truth members over all batches.')
i=s.index('There are six regimes')
j=s.index('Passing all checks')
s=s[:i]+'''There are four regimes in table order with eleven independent panels each. For each loss, sum the eleven values in panel order and divide by eleven. For the pooled value sum the four regime means in table order and divide by four. All 25 values must be at or below the corresponding limits. Comparisons use unrounded Python binary64 values with no additional tolerance. No regime label, truth or score is available during inference.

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
LIMIT_ROWS

'''+s[j:]
s=s.replace('The outer timeout is 600 seconds.', 'The outer timeout is 600 seconds. The container has 4096 MiB memory, no GPU and two CPUs. The agent time budget is 3600 seconds.')
p.write_text(s)
