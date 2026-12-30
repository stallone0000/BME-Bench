# Allele-specific chromosome calls

## Execution boundary

Only the two modules named in the instruction are submitted. Keep each file byte-for-byte through the newline after `# EDIT BELOW`. Keep `pipeline.py` unchanged. You may define helpers and import installed Python packages below either marker. Verification checks those prefixes and the driver, then loads those three files from a clean directory using isolated system Python 3. No other workspace files are loaded. One worker handles all panels. Its standard streams are reserved. Use no files, subprocesses, network, external data, device acceleration or test introspection. Do not change the supplied functions, constants, imports or runtime by monkey-patching. Exchange observation information between stages only through the declared tensor.

Each call concerns an independent synthetic autosomal interval from one donor. Use only that call's inputs. No training labels, cross-call adaptation or keyed responses. Outputs must be deterministic. The full chromosome and all cells in a call are available together. No temporal or online constraint applies. The verifier has two CPU cores and a 570 second process deadline including evaluation, within a 600 second harness window. Stay within 3 GiB total working memory. Timing earns no credit.

## Coordinates and biology

A panel has C cells and M consecutive bins, indexed from zero. Bin j represents bases [50000j, 50000(j+1)) in local coordinates. The grid is identical across rows. No bins are skipped, including bins without informative allelic reads. There is no padding or wraparound. Chromosome ends are hard stops. Never join different rows or calls. The graded workload is 12 regimes of three independent panels each, C=144 and M=1280. Additional interface probes use smaller panels (C,M) in {(16,128), (16,192), (24,256)}. The only public smoke call has two cells and six bins.

Pairs are unordered homolog dosages, written larger first. These are integer copies of DNA before amplification, independent of observed phase. `states` is a (7,2) integer array. In zero-based index order its rows are

| index | major | minor |
|---|---:|---:|
|0|1|0|
|1|1|1|
|2|2|0|
|3|2|1|
|4|3|0|
|5|2|2|
|6|3|1|

The background is (1,1). Every other pair denotes an alteration. A maximal constant altered run is an event, including at either end of the chromosome. Events span at least three bins and distinct events in a cell have at least one background bin between them. These restrictions hold for truth and are mandatory for predictions. The majority of each panel is background. Events include focal and longer tracts, with variable sizes and no required alignment to any coarser grid.

`group` holds integer lineage labels from an independent assay. Labels have meaning only by equality inside a panel. Graded lineages have eight cells each. Rows can be shuffled and labels can be negative or nonconsecutive. A shared event has the same state and endpoints in three or more members of one lineage, potentially including the entire lineage. Private events are injected separately in single cells. Events need not agree between relatives. Chance alignments do not change the original private/shared designation. Each carrier is scored separately. No shared/private label is requested.

## Observations

The driver provides `evidence(table, qc, states)` with dictionaries of NumPy arrays. Table fields all have shape (C,M) and are aligned to the same cell and bin.

| field | meaning |
|---|---|
| OBS, EXP | observed fragment count (integer ≥0), expected diploid count (positive float) after mappability correction |
| RDR | OBS divided by EXP, dimensionless |
| A, B | nonnegative integer reads assigned to the two locally phased haplotypes at germline heterozygous sites |
| TOTAL | A+B. Zero means missing allele information |
| pBAF | B divided by (TOTAL + 1e-10) |
| BAF | smaller of pBAF and 1−pBAF |
| MAJOR, MINOR | larger and smaller of A and B, respectively. These are read counts |

The site counts are a separate measurement of the same amplified DNA. They need not sum to OBS. Zero values for both fractions when TOTAL=0 are placeholders. The order of A and B can reverse inside an event, with no reliable parental orientation across bins or cells.

All four `qc` arrays have shape (C,). Besides `group`, there are three calibrated float fields.

* `sigma` is the standard deviation of cell-bin amplification scatter in natural log depth units.
* `error` is the symmetric probability of assigning a read to the opposite local haplotype, strictly between zero and one half.
* `precision` is the positive concentration (sum of shape parameters) of the beta-distributed allelic proportion.

The following measurement conventions define the signals. An unperturbed homolog contributes half the expected diploid depth per copy. During dropout in a two-homolog state, all copies of a single homolog retain 7.5% of their contribution. A sole represented homolog is unaffected in this assay. Dropout can persist across adjacent bins and its prevalence and tract lengths vary by assay. Either homolog can be affected. Amplification does not change the target DNA pair.

The depth count is Poisson with mean proportional to the surviving dosage. Multipliers on EXP include the dosage relative to two copies, a cell-wide library offset, a spatially correlated locus effect common to the panel, and independent Gaussian scatter on the log scale with the reported sigma. Library and locus effects are centered on zero in log units over repeated draws. Locus biases and library scales are unobserved. Site totals vary with local heterozygosity, coverage and the same dosage and depth factors. Some site measurements are absent. Conditional on TOTAL, the assigned A reads are binomial with a random beta proportion centered on the surviving A fraction after symmetric assignment error. The concentration is the reported precision. Read sampling, amplification, lineage membership and shared locus bias can therefore affect different aspects of a call. Assay settings, seeds and realized tracks are hidden. A zero OBS is an observed count, even when other cells have nonzero counts there. An entire interval may lack allelic data across all cells. Neither condition changes the coordinate grid.

## Required interfaces

1. `preprocessing.evidence(table, qc, states)` returns a finite NumPy float64 array (C,M,7,3) of relative natural log evidence. Higher favors the hypothesis. Axis 2 follows the supplied state order. The last axis denotes no suppression, suppression of the larger-copy homolog, suppression of the smaller-copy homolog. For equal dosages either consistent ordering of the two homologs is allowed. For a sole homolog these conditions have the same physical dosage. Common additive offsets at a cell-bin cancel. Evidence is internal and has no separate calibration target.
2. The fixed caller exponentiates and normalizes over all 21 entries together per cell-bin after subtracting their maximum. `postprocessing.segment(prob, group, states)` receives those probabilities in the same layout, the original lineage vector and the same ordered state table. Return an ordinary NumPy integer array (C,M) of state **indices**, with a valid assignment everywhere. No abstention, probabilities or dosage pairs in this return value.
3. The driver turns those labels into maximal runs (cell, first bin, last bin, major copies, minor copies), ordered by cell then start. Both bin indices here are inclusive. Each row must tile its chromosome exactly once and obey the event restrictions. Choose any deterministic tie convention for inference. Invalid shape, dtype, nonfinite evidence, illegal states, invalid partition, exceptions, protected source edits or failure to complete earn zero.

## Interface checks

The checks include importing the protected driver, validating the state table, legal calls on small panels including boundary events, and repeating a panel before and after the workload. The resulting ordered runs must agree exactly. Interleaving a different evidence call before decoding a saved evidence array must leave its runs unchanged. On each of two nonconstant clean panels the range (maximum minus minimum) of the returned log evidence over all entries must exceed 0.001.

The segmentation stage also runs directly on a clean normalized tensor. In that check the favored dosage has at least one entry with log weight 0 and all competing dosage entries have log weight −8 before normalization. Of the central 17 bins of a 21-bin altered interval, at least 15 per carrier on average must have the correct state, checked separately for a shared and a private interval. For background cells across the shared interval, at least 18 of 21 bins per cell on average must remain background. The same legality, isolation and resource requirements apply to the probes. These checks do not contribute counts to the accuracy rates.

## Evaluation

Match events only in the same cell of the same panel and with exactly equal dosage pairs. A match requires intersection length divided by union length **at least 3/5**, counted in bins. Touching without overlap gives zero. With disjoint events on each side this cutoff permits at most one partner in either direction. No assignment tie or partial credit arises. An incorrect pair costs both an unmatched truth and an unmatched prediction.

For each row of the table below, sum numerators and denominators separately over all panels for the pooled rate. Repeat within each regime over its three panels for the regime rate. A zero denominator gives zero. Limits are inclusive, applied before rounding.

| error | numerator | denominator | pooled maximum | maximum in every regime |
|---|---|---|---:|---:|
| Private miss | unmatched private truth events | private truth events | 0.1560 | 0.2380 |
| Shared miss | unmatched shared carrier events | shared carrier events | 0.0294 | 0.0820 |
| False discovery | unmatched predicted events | predicted events | 0.0480 | 0.0775 |
| Altered-bin error | truly altered bins assigned the wrong pair, including background calls | truly altered bins | 0.0265 | 0.0540 |
| Breakpoint error | size of symmetric difference of predicted and true breakpoint sets | predicted count plus true count | 0.1495 | 0.2010 |

A breakpoint is identified by panel, cell and the index j of the right bin for each within-row pair j−1,j with different states, 1 ≤ j < M. No chromosome-end marker, direction, dosage label or positional tolerance is included in breakpoint matching. A shifted edge contributes two errors. The reward is 1.0 only if all five pooled tests, all 60 regime tests and all structural constraints pass. Otherwise it is 0.0.
