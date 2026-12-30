# Two-capture donor panel

## Scope

Each experiment has one discovery capture and one enriched readout capture from the same K diploid donors. There are 12 independent experiments. Donor identity, ordering and variant panels do not carry between experiments. Inputs are synthetic counts following alignment and variant selection. All loci are biallelic. REF and ALT orientation is fixed across captures. No donor genotype, donor identifier or true cell class is supplied.

Implement the two keyword-callable functions below in their existing files. The verifier loads each module alone in a new Python process with the installed scientific libraries and a fresh temporary directory. It passes only the specified arrays and scalars. Code must be self-contained in each module. Do not use files or processes to transfer data, inspect the verifier, exploit generation seeds, modify installed software or change the adapter, engine or evaluation. System libraries are readable, writes are restricted to the temporary directory with a 64 MiB per-file limit including the adapter's result. Network and GPU access are unavailable. Use deterministic computations and seed any randomness. The whole suite, including imports and compilation, has 600 seconds on two CPUs. Keep peak combined memory below 3 GiB. Time and memory are resource limits, with no speed bonus.

## Coordinates and assay

All indices are zero-based. Row i of a count array represents one droplet and column j represents one locus. Discovery has N rows and readout has M different rows. Both have L columns in the same order. Each stage gets its own `alt, ref` NumPy uint8 arrays of equal shape. Each entry counts observed molecules or reads of that allele. The sum at a locus ranges from 0 to 4. A zero sum means missing. A zero for just one allele is observed evidence. There is no padding in the inputs, no flanking context and no time axis. Rows have no temporal or sorting semantics. All rows in a call are available together. Return results in input order.

Graded experiments have 16–32 donors, 900–3,000 discovery droplets, 2,000–4,000 readout droplets and 1,000–1,500 loci. The tiny smoke example tests dimensions only. Realizations vary in capture yield, donor abundance, genotype sharing, ambient RNA, allelic bias, expression by cell type and dependence of repeated reads. Only a small fraction of loci are expressed per cell. Missingness varies across cells and loci independently of donor identity. Some donors contribute only a few dozen discovery singlets. Every donor is represented by singlets. Related donors may share inherited alleles. Each locus has two chromosome copies per donor, each marginally ALT with the supplied population frequency. Unrelated copies are independent. True dosage is ALT copies divided by two.

The following parameters are shared across calls.

* `k` is the Python integer K. `freq`, `het` and `ambient` are float64 vectors of length L with values in [0,1]. `freq` gives population ALT frequencies. `het` gives the expressed ALT fraction of a heterozygote before contamination and sequencing error. The corresponding fractions for the two homozygotes are 0 and 1. `ambient` gives the measured background ALT fraction before sequencing error.
* `rho` is the discovery fraction of ambient RNA. The readout fraction is `rho + 0.04`. Background replaces that share of a droplet's transcript pool. The observed allele flips with probability 0.009 in either direction.
* `rate` is the nominal discovery doublet fraction, possibly zero. Discovery doublets have equal transcript shares from two distinct donors. At each covered locus discovery counts represent independent draws conditional on the droplet and its depth.

Readout additionally provides `prior`, the nominal doublet fraction after enrichment, and `minor`, the smaller transcript share in a doublet. Either donor is equally likely to be the minor contributor. Shares are fixed across loci within that droplet. Singlet donors and unordered distinct pairs are each uniform within their class. Readout sampling is independent of discovery abundance. Fractions of doublets are rounded to whole droplets. At each covered readout locus, with probability `burst` all reads repeat one observed allele draw, including its error. Otherwise the reads are independent draws. Repeat events are independent across loci and cells. Scalar fractions are Python floats in [0,1]. No droplet contains more than two donors.

## Discovery interface

`cluster.initialize(alt, ref, k, freq, het, ambient, rho, rate)` returns a tuple `(start, reliability, lock)`.

| Array | Shape | Meaning and inclusive range |
|---|---|---|
| start | K × L | Initial observation-space ALT probabilities, [0.001,0.999] |
| reliability | N | Weight of each droplet's evidence, [0,1] |
| lock | K | Binary indicators for preserving profiles, at most floor(K/2) ones |

Profile rows define the anonymous donor indices for this experiment. The optional `observations` helper packs covered loci per row in ascending order with **REF** fractions, locus indices and a validity mask. Its trailing unused slots are zero with mask zero.

The verifier runs the supplied projection on these arrays and the unmodified discovery capture. The exact operator is the compiled `engine.rs` accessed through `bridge.project(data, result)`, where data is the discovery keyword dictionary. The installed executable supports local checks. Inputs for probabilities and reliability are converted to float32. A lock preserves an initial profile during updates, while all profiles still receive evidence. Reliability controls contribution to evidence, including for locked profiles. All droplets receive a label, even with zero reliability. The returned labels are the last pass's highest scoring indices with first index winning ties. The statistics dictionary contains the last pass's weighted ALT and combined counts with engine pseudocounts removed. Accumulation follows the supplied float32 implementation in droplet order. Roundoff can give tiny deviations from exact count identities. Only statistics and shared calibration cross into readout. There is no feedback from readout.

## Readout interface

`consensus.resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior)` receives the two K × L float64 statistics arrays `count` (ALT) and `total` (REF plus ALT) in discovery profile order. The raw count arrays now refer to readout. Return `(dosage, probability)`.

* `dosage` is K × L, estimates in [0,1] of true diploid ALT dosage, including at uncovered loci.
* `probability` is M × (K + K(K−1)/2). Columns 0 through K−1 represent singlets. Remaining columns represent pairs (a,b) with a < b, sorted by a then b, both ascending. Each entry is in [0,1]. Each complete row sums to 1 within absolute error 0.000001. No renormalization is applied.

All returned arrays must have the exact shapes given, be finite, real and numeric (binary masks may be bool), and are evaluated as float64 except where noted. Invalid results, exceptions and missing modules fail. Run `python3 smoke.py` from the workspace for an interface check.

## Scoring

In each experiment form the K × K contingency table C of true discovery singlets, indexed by true donor and projected label. Ignore discovery doublets here. The one-to-one map p from truth to profile rows is exactly the column vector returned by the installed `scipy.optimize.linear_sum_assignment(-C)` on the int64 table in truth order, including its tie resolution. This same map applies to dosage and all readout events. Map each pair's members and sort them before finding its column.

Every donor must have recall C[i,p(i)] divided by its row sum at least **0.80**. The adjusted Rand index must be at least **0.835**. Let B(n) = n(n−1)/2. Let J be the sum of B over individual entries of C, A and D the sums of B over row totals and column totals respectively, and T the sum of all entries. With E = AD/B(T), the index is (J−E)/((A+D)/2−E).

For a readout row let P be the submitted probability of its true singlet or exact unordered pair. Loss is −ln(max(P, 10⁻¹²)). All experiments contain both readout classes. Compute the following five errors separately in each experiment. RMS means square root of the arithmetic mean of squares. Each pooled score is the arithmetic mean of the 12 experiment errors with equal experiment weight. Apply all caps inclusively without rounding.

| Error | Definition | Pooled cap | Every experiment cap |
|---|---|---:|---:|
| Dosage | RMS of mapped dosage minus truth over all K × L entries | 0.139 | 0.147 |
| Singlet loss | Mean loss on true readout singlets | 0.161 | 0.282 |
| Doublet loss | Mean loss on true readout doublets | 2.50 | 3.55 |
| Pair error | Fraction of true doublets whose highest probability **pair** column is wrong, ignoring singlet columns and taking first maximum | 0.55 | 0.745 |
| False doublet mass | RMS on true singlets of the sum of all pair probabilities in each row | 0.217 | 0.303 |

Reward is 1 only when all validity checks, donor recalls, adjusted Rand floors and both sets of caps pass. Otherwise reward is 0.
