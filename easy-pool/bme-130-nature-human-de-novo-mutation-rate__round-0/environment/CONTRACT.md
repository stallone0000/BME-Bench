# Autosomal pedigree panel

## Integration

One input is an ordered chromosome from one family. A father and mother each carry two homologs labeled by grandparental origin, A/B and C/D respectively. The N children are full siblings. Some have offspring with a measured transmitted allele. Data are synthetic and diploid. Each row represents a pure tandem repeat and nearby informative single-nucleotide markers treated as co-located. All rows may inform the estimates, including flanking rows in either direction.

Only edit below the literal `# EDIT BELOW` lines in `consistency.py` and `inheritance.py`. Both modules must be extended. Preserve the prefix of each file byte for byte, the boundary line, and all existing operators. Leave `panel.py` unchanged. The verifier copies only these three regular Python files (at most 512 KiB each) from the workspace. It calls `panel.run(raw)`, which runs the installed marker and assignment operators, calls `consistency.measure(panel, means, distances, best)`, and passes its result as `evidence` to `inheritance.infer(panel, evidence)`. Use the supplied operators and implement the two stages in those modules. The intermediate representation is yours to choose. No command line interface or output files are required.

Use deterministic Python 3 and the installed scientific libraries, offline on CPU. The worker runs in an isolated directory with a single numerical library thread. The worker has a 3 GiB working memory budget. The outer verifier timeout is 600 seconds. Within that limit, a single 580-second wall clock starts before submission staging and includes generation and serialization of all panels, worker startup and execution across the entire suite. The verifier checks approximately every 50 ms and terminates a still-running worker when elapsed time exceeds 580 seconds. Final scoring and cleanup remain subject to the outer timeout. No external data, verifier access, process manipulation, replacement of supplied operators, or hardcoded answers. Keep inputs read-only. `python3 smoke.py` exercises one miniature family and validates the interface only.

## Arrays

The panel is an object with NumPy array attributes. Zero-based indexing applies throughout. T is the number of rows (2–160) and N the number of children (2–6). Side order is father then mother. Lengths are unpadded bp except where specified. The experiment conditions on the supplied covariates, quality estimates and availability masks. These are fixed for each chromosome. Probabilities are given as fractions. Random choices described below are conditionally independent unless a dependency is specified.

| Attribute | Shape | Meaning |
|---|---|---|
| pos | T | Strictly increasing 1-based autosomal positions in bp |
| switch | T,2 | Side-specific chance of a change from the preceding row, zero at row 0 |
| phase | T,2 | Reported homolog carrying the marker alternative, 0 for A or C, 1 for B or D |
| alt | T,N,2 | Observed carriage of that alternative, 1 present, 0 absent, −1 missing |
| flip | T,2 | Probability that the reported marker phase is reversed for this whole sibship |
| error | T,N,2 | Individual marker call error probability |
| unit | T | Motif length in bp, 1–10 |
| parents | T,2,2 | Exact parental allele lengths, ascending within each side, ties allowed |
| orient | T,2 | Chance the first listed length belongs to A or C respectively |
| risk | T | Pre-assay probability of a new event per child at this locus |
| father | T | Conditional probability that an event changes the paternal copy |
| depth | T,N+2 | Primary read counts for father, mother, then children |
| valid | T,N | True exactly when the child and both parents each have depth at least 10 |
| calls | T,N,2,2 | Assay then allele. Primary and orthogonal diploid calls, each sorted. A missing orthogonal pair is (0,0) |
| decay, dropout | T,N,2 | Error decay parameter and allele dropout probability for each assay in the same order |
| slip | T | Probability of a shared primary length bias |
| desc | T,N | Measured allele transmitted to an offspring of this child, 0 if unavailable |
| link | T,N | Chance the offspring inherited the child's paternal copy |

The marker operator adds `marker[T,N,2]` giving reported A or C membership (1 yes, 0 no, −1 missing), `bits[K,N]` giving every possible single-side membership vector in installed order, and `changes[K,K]` giving the number of differing children for each pair of vectors. K is 2 to the power N. Membership 1 always means the first homolog. Marker phase codes instead use index 0 for the first homolog.

The repeat operator supplies the following arrays to `measure`. Pair index 2i+j means the father's listed allele i and mother's listed allele j, irrespective of grandparental origin. The 13 event classes are defined below.

* `means[T,4,13,2]` gives possible true child lengths in motif copies by pair, event and side.
* `distances[T,N,4,13,3,2,2,2]` gives absolute residuals in copies by pair, event, primary bias (−1, 0, +1), assay, expected side and observed allele index. Bias is included for the primary assay only. These are residuals before any dropout substitution.
* `best[T,N,4,13,3,2]` gives the smaller sum of the two residuals over the two diploid orderings. Residual entries for a missing pair carry no information.

## Observation model

Each child's initial homolog on each side is equiprobable. Between consecutive rows the side changes with probability `switch`, independently across children and sides. This is a net change indicator. The supplied genetic probabilities already account for distance. There is no continuity between chromosomes.

Each side's marker is heterozygous in that parent and absent in the other. With probability `flip` the true alternative lies on the opposite homolog to `phase`. This one reversal applies to all siblings for that side and row. The child's true carriage is determined by the transmitted homolog. An available carriage call is independently inverted with probability `error`. Missingness is uninformative.

At a repeat, the two assignments of the listed lengths to a parent's homologs have probabilities `orient` for listed order and its complement for reversed order. The assignment is shared by all siblings and independent across loci and parents. It is independent of marker phase errors. Each child inherits one length from each parent. At most one new mutation occurs in the pair per child and row. Occurrences are independent across siblings and rows given `risk`. Class 0 means unchanged. Classes 1–6 affect the father's transmitted length and 7–12 affect the mother's. Within either group the signed changes in motif copies, in order, are −4, −2, −1, +1, +2, +4, with respective conditional probabilities 0.06, 0.14, 0.30, 0.30, 0.14, 0.06. Signed size in bp is the change times `unit`. The target is the actual event even if its resulting length coincides with another family allele.

All assay errors below are in **motif copies**. Parental lengths range from 9 to 31 copies. At each row the primary assay has a shared offset of zero with probability 1−`slip`, otherwise either −1 or +1 with equal probability. This offset applies to both alleles in all children. It does not affect the orthogonal assay, parental lengths or offspring.

For each available diploid assay, the source pair is the child's true post-event pair except with probability `dropout`, when both observations come from one uniformly chosen member of that pair. Each observed length is independent given its source and the offset. With probability 0.01 it is a uniform integer from 1 through 64 copies, independent of the source and offset. Otherwise it is the source length plus the assay offset plus an integer error in −2 through +2. The five relative probabilities in order are q², q, 1, q, q² with q equal to `decay`. The two lengths are sorted after noise. All lengths supplied in bp are exact multiples of the motif size.

An available offspring call measures one of the child's true post-event alleles according to `link`, with no further mutation, bias or dropout. The same single-length error law applies with q = 0.04, including the uniform component. Assays for a low-depth trio follow the same observation law. The depth mask governs reporting and scoring only. The experiment is candidate enriched and the given priors apply before observing these assays.

## Results and hard constraints

Return three arrays convertible to float64, in this order. All entries must be finite and within [0,1].

1. `origin[T,N,2]` is the probability of A on the paternal and C on the maternal side.
2. `interval[T,N,2]` is the probability of a change of homolog from row t−1 to t. Row 0 must equal zero. For consecutive origin probabilities a,b on the same child and side, the change probability must lie between |a−b| and 1−|a+b−1| inclusive with absolute tolerance 1e−7.
3. `event[T,N,13]` gives the class probabilities. Each vector must sum to one within absolute tolerance 1e−7. Wherever `valid` is false, return exactly (1,0,…,0) as the exclusion sentinel.

## Quantitative gates

The verifier uses 12 regimes with six chromosomes each. All gates are inclusive upper bounds. Every pooled limit and every individual regime limit must pass, with all hard constraints satisfied, for reward 1. Otherwise reward is 0. Ratios use summed numerators and denominators over the scope in question. No intermediate rounding. A regime with no positive calls fails.

| Loss | Pooled | Each regime |
|---|---:|---:|
| Inheritance | 0.00167 | 0.00290 |
| Crossover | 0.00311 | 0.00515 |
| Event | 0.102 | 0.140 |
| False discovery | 0.155 | 0.248 |
| Miss | 0.425 | 0.655 |
| Rate | 0.00540 | 0.00770 |

Inheritance is the mean squared difference between `origin` and the actual first-homolog indicator over every row, child and side. Crossover is the analogous mean squared difference between `interval` and the actual net change indicator, excluding the first row of each chromosome. Both include low-depth rows.

The remaining four losses use only valid child-row pairs. Event loss is the mean over these pairs of the sum over all 13 classes of squared differences from the true one-hot vector. A positive call is made when the largest probability among classes 1–12 is at least 0.5. The chosen class is the smallest maximizing nonzero index. A hit requires a positive call matching the exact true class. False discovery is (calls − hits) / calls. Miss is (true nonzero events − hits) / true nonzero events. A wrong parent, sign or size can count against both.

Rate loss uses separate groups within each chromosome for motif lengths 1–2, 3–6 and 7–10 bp. In each nonempty group let V be the valid pair count, E the true nonzero event count and P the sum of (1 − probability of class 0) over valid pairs. Estimated and true rates per haplotype per locus are P/(2V) and E/(2V). The loss is the sum of |P−E| across groups divided by the sum of 2V. Errors cannot cancel between chromosomes or motif groups.
