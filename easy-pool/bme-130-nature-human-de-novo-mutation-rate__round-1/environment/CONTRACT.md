# Autosomal pedigree panel

## Integration

One input is an ordered chromosome from one family. A father and mother each carry two homologs labeled by grandparental origin, A/B and C/D respectively. The N children are full siblings. Two have one assayed offspring each. Each offspring belongs to a different nuclear family. Data are synthetic and diploid. Each row represents a pure tandem repeat and nearby informative single-nucleotide markers treated as co-located. All rows may inform the estimates, including flanking rows in either direction.

Only edit below the literal `# EDIT BELOW` lines in `consistency.py` and `inheritance.py`. Both modules must be extended. Preserve the prefix of each file byte for byte, the boundary line, and all existing operators. Leave `panel.py` unchanged. The verifier copies only these three regular Python files (at most 512 KiB each) from the workspace. It calls `panel.run(raw)`, which runs the installed marker and assignment operators, calls `consistency.measure(panel, means, distances, best)`, and passes its result as `evidence` to `inheritance.infer(panel, evidence)`. Use the supplied operators and implement the two stages in those modules. The intermediate representation is yours to choose. No command line interface or output files are required.

Use deterministic Python 3 and the installed scientific libraries, offline on CPU. The worker runs in an isolated directory with a single numerical library thread. The container has two CPUs, 4096 MiB memory, 8192 MiB storage and no GPU. The single unprivileged worker must stay within 512 MiB peak resident memory (524288 KiB, sampled high water mark and final child resource usage). Individual worker files including the prediction stream and standard error are limited to 32 MiB. The verifier converts each returned array to float64 and handles all serialization. The worker receives one chromosome per call in the same process. Predictions may use only that chromosome. The outer verifier timeout is 600 seconds. Within that limit, a single 580-second wall clock starts before submission staging and includes generation and serialization of all panels, worker startup and execution across the entire suite. The verifier checks approximately every 50 ms and terminates a still-running worker when elapsed time exceeds 580 seconds. Final scoring and cleanup remain subject to the outer timeout. Operator code and execution are checked. No external data, verifier access, process manipulation, disabling checks, replacement of supplied operators, or hardcoded answers. Keep inputs read-only. `python3 smoke.py` exercises one miniature family and validates the interface only.

## Arrays

Each input is an object with NumPy array attributes. Zero-based indexing applies throughout. T is the number of rows (2–144) and N the number of children (2–5). Side order is father then mother. Lengths are unpadded bp except where specified. The experiment conditions on the supplied covariates, quality estimates and availability masks. These are fixed for each chromosome. All counts, indices, positions, lengths and discrete calls are integers. Mask valid is boolean. Probabilities and decay parameters are floating point fractions in [0,1]. Marker error and nonmissing offspring marker error lie strictly between 0 and 0.5. Random choices described below are conditionally independent unless a dependency is specified.

| Attribute | Shape | Meaning |
|---|---|---|
| pos | T | Strictly increasing 1-based autosomal positions in bp |
| switch | T,2 | Side-specific chance of a change from the preceding row, zero at row 0 |
| phase | T,2 | Local index carrying the marker alternative, 0 or 1 |
| alt | T,N,2 | Observed carriage of that alternative, 1 present, 0 absent, −1 missing |
| flip | T,2 | Probability of initial assembly reversal at row 0, then of toggling that reversal since the preceding row |
| anchor | T,2 | External observation of the parental reversal bit, −1 missing |
| bridge | T,2 | Left row of a relative phase measurement ending here, −1 missing |
| parity | T,2 | Relative reversal bit for that measurement, −1 missing |
| error | T,N,2 | Individual marker call error probability |
| unit | T | Motif length in bp, 1–10 |
| parents | T,2,2 | Exact parental allele lengths, ascending within each side, ties allowed |
| orient | T,2 | Probability that the first listed length is on the first local assembly homolog |
| risk | T | Pre-assay probability of a new event per child at this locus |
| father | T | Conditional probability that an event changes the paternal copy |
| depth | T,N+2 | Primary read counts for father, mother, then children |
| valid | T,N | True exactly when the child and both parents each have depth at least 10 |
| calls | T,N,2,2 | Assay then allele. Primary and orthogonal diploid calls, each sorted. The primary pair is always present. A missing orthogonal pair is (0,0) |
| decay, dropout | T,N,2 | Error decay parameter and allele dropout probability for each assay in the same order |
| slip | T | Probability of a shared primary length bias |
| probe | T,N | Target repeat length in bp, selected from the primary pair |
| reads, support | T,N | Independent spanning-read count (0–20) and number supporting the target (0 through reads) |
| tracked | 2 | Distinct child indices with assayed offspring, in tracking order |
| relay | T,2 | Net change probability for each offspring in tracking order, zero at row 0 |
| desc | T,N | Measured allele transmitted to an offspring of this child, 0 if unavailable |
| link | T,N | Local marker evidence for transmission of the child’s paternal copy, 0.5 if absent |

The marker operator adds `marker[T,N,2]` giving reported first local homolog membership (1 yes, 0 no, −1 missing), `bits[K,N]` giving every possible single-side membership vector in installed order, and `changes[K,K]` giving the number of differing children for each pair of vectors. K is 2 to the power N. In bits, membership 1 denotes the first homolog of a side. Marker phase codes instead use index 0 for the first homolog.

The repeat operator supplies the following arrays to `measure`. Pair index 2i+j means the father's listed allele i and mother's listed allele j, irrespective of grandparental origin. The 13 event classes are defined below.

* `means[T,4,13,2]` gives possible true child lengths in motif copies by pair, event and side.
* `distances[T,N,4,13,3,2,2,2]` gives absolute residuals in copies by pair, event, primary bias (−1, 0, +1), assay, expected side and observed allele index. Bias is included for the primary assay only. These are residuals before any dropout substitution.
* `best[T,N,4,13,3,2]` gives the smaller sum of the two residuals over the two diploid orderings. Residual entries for a missing pair carry no information.

## Observation model

Each child's initial homolog on each side is equiprobable. Between consecutive rows the side changes with probability `switch`, independently across children and sides. This is a net change indicator. The supplied genetic probabilities already account for distance. There is no continuity between chromosomes.

The assembly can disagree with the grandparental labels. For each side let F be a binary reversal, common to the entire sibship. Its initial probability of 1 is `flip[0,side]`. At each t > 0 it toggles with probability `flip[t,side]`, independently of biological crossovers. Local homolog index 0 denotes the first canonical homolog (A or C) when F = 0 and the second when F = 1. Local index 1 denotes the other homolog. The required origin and crossover probabilities always refer to canonical homologs.

An available `anchor` equals F with probability 0.955 and its complement otherwise. A relative phase assay from row i = `bridge[t,side]` to row t reports `parity[t,side]` equal to F(i) XOR F(t) with probability 0.988 and the opposite bit otherwise. Each available pair satisfies 0 ≤ i < t. On a given side, successive spans in end order have the next start at or after the previous end. A shared endpoint uses the same F in both measurements. Spans on different sides may overlap freely. The two missing sentinels occur together. Anchor and relative assay errors are independent even at shared endpoints.

Each side's marker is heterozygous in that parent and absent in the other. The alternative lies on local index `phase` (0 or 1). A child carries it exactly when the inherited local index equals that index. An available carriage call is independently inverted with probability `error`. The installed `marker` reports membership in the first **local** homolog before correction for F or individual error. Missingness is uninformative.

At a repeat the two assignments of the listed lengths to a parent's local homologs have probabilities `orient` for listed order and its complement for reversed order. Each assignment is shared by all siblings and drawn independently across loci and parents. The same F applies to both the marker and repeat. Each child inherits one length from each parent. At most one new mutation occurs in the pair per child and row. Occurrences are independent across siblings and rows given `risk`. Class 0 means unchanged. Classes 1–6 affect the father's transmitted length and 7–12 affect the mother's. Within either group the signed changes in motif copies, in order, are −4, −2, −1, +1, +2, +4, with respective conditional probabilities 0.06, 0.14, 0.30, 0.30, 0.14, 0.06. Signed size in bp is the change times `unit`. The target is the actual event even if its resulting length coincides with another family allele.

All assay errors below are in **motif copies**. Parental lengths range from 9 to 31 copies. At each row the primary assay has a shared offset of zero with probability 1−`slip`, otherwise either −1 or +1 with equal probability. This offset applies to both alleles in all children. It does not affect the orthogonal assay, parental lengths or offspring.

For each available diploid assay, the source pair is the child's true post-event pair except with probability `dropout`, when both observations come from one uniformly chosen member of that pair. Each observed length is independent given its source and the offset. With probability 0.01 it is a uniform integer from 1 through 64 copies, independent of the source and offset. Otherwise it is the source length plus the assay offset plus an integer error in −2 through +2. The five relative probabilities in order are q², q, 1, q, q² with q equal to `decay`. The two lengths are sorted after noise. All lengths supplied in bp are exact multiples of the motif size.

The primary allele farthest from the nearest of the four parental lengths in absolute bp difference becomes `probe`. Break a tie by choosing the smaller primary allele. Conditional on this target, each of `reads` additional molecules samples one of the child's two true post-event copies uniformly and independently. It supports the target with probability 0.90 for an exact length match, 0.025 otherwise. Thus `support` is binomial with size `reads` and success probability 0.025 + 0.875 times the fraction of the two true lengths matching the target. These molecules have no shared primary offset or dropout.

For each child in `tracked`, the same offspring is followed across the chromosome. At row 0 the copy passed to this offspring is equally likely to be the child's paternal or maternal copy. This choice switches between rows with probability `relay[t,k]` for tracking index k, independently in each line. This law also applies through missing observations. This is a separate meiosis. The paternal copy remains paternal regardless of which of A/B the child inherited.

When a local offspring marker is available, it reports the transmitted side with a known error probability e for that marker. The supplied `link[t,tracked[k]]` is 1−e for a paternal report, e for a maternal report. Equivalently the two likelihoods for paternal and maternal transmission are proportional to link and 1−link. An absent marker gives equal likelihoods. An available `desc` measures the true post-event length on that transmitted side with the same single-length error law at q = 0.04, including the uniform component, with no further mutation, bias or dropout. The marker and length have independent errors and availability need not coincide. For untracked children `link` is 0.5 and `desc` is zero.

Assays for a low-depth trio follow the same observation law. The depth mask governs reporting and scoring only. The experiment is candidate enriched and the given priors apply before observing these assays.

## Results and hard constraints

Return three arrays convertible to float64, in this order. All entries must be finite and within [0,1].

1. `origin[T,N,2]` is the probability of A on the paternal and C on the maternal side.
2. `interval[T,N,2]` is the probability of a change of homolog from row t−1 to t. Row 0 must equal zero. For consecutive origin probabilities a,b on the same child and side, the change probability must lie between |a−b| and 1−|a+b−1| inclusive with absolute tolerance 1e−7.
3. `event[T,N,13]` gives the class probabilities. Each vector must sum to one within absolute tolerance 1e−7. Wherever `valid` is false, return exactly (1,0,…,0) as the exclusion sentinel.

## Quantitative gates

There are four hidden cohorts of 180 chromosomes each. Every panel must satisfy the integration, resource and hard output constraints. Each cohort and the pooled set must meet all five inclusive upper bounds below for reward 1. Any violation, undefined score, exception or incomplete run gives 0. For each scope sum all contributions and denominators before dividing. Apply any square root once after division. Compare without rounding.

* **Inheritance** scores the ordered pair of canonical membership bits at the ends of every interval for each child and side. Bit 1 denotes A or C. Let a and b be consecutive origin probabilities and d the corresponding interval probability. The four probabilities in order (00, 01, 10, 11) are (2−a−b−d, b−a+d, a−b+d, a+b−d) divided by two. For each interval, child and side sum the four squared errors against the true one-hot pair. Take the square root of the mean of those sums. Every row participates, including the first as the left endpoint of the first interval.
* **Crossover** is the root mean squared error of interval against the true change indicator over the same intervals, children and sides. Both losses include low-depth rows.
* **Event** uses only valid child-row pairs. For each pair sum the squared errors across all 13 probabilities against the actual one-hot class. Take the mean of those sums over valid pairs.
* **Call error** uses the same valid pairs. A positive call requires the maximum over classes 1–12 to be at least 0.5. Choose the smallest maximizing nonzero class. A hit requires a positive call matching the actual class. Let C, E and H be the counts of positive calls, true nonzero events and hits. The loss is (C + E − 2H) divided by the valid pair count. A wrong parent, sign or size for a true event incurs both a false call and a miss.
* **Rate** is a weighted root mean squared error of per-haplotype rates. Group valid pairs separately for each chromosome, child and motif band (1–2, 3–6 or 7–10 bp). In each nonempty group let V be the valid pair count, E the actual nonzero event count and P the sum of 1 minus the class-0 probability. The estimated and true rates are P/(2V) and E/(2V). Sum (P−E)²/(4V) across groups, divide by the sum of V and take the square root. Errors cannot cancel between children, chromosomes or bands.

| Scope | Inheritance | Crossover | Event | Call error | Rate |
|---|---:|---:|---:|---:|---:|
| Assembly | 0.335 | 0.163 | 0.116 | 0.082 | 0.0235 |
| Gaps | 0.374 | 0.161 | 0.087 | 0.064 | 0.0197 |
| Stutter | 0.3 | 0.151 | 0.152 | 0.106 | 0.027 |
| Overlap | 0.391 | 0.203 | 0.122 | 0.091 | 0.0235 |
| Pooled | 0.346 | 0.168 | 0.117 | 0.084 | 0.0231 |
