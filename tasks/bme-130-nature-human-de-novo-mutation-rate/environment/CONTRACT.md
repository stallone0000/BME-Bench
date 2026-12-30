# Autosomal pedigree panel

## Integration

One input is an ordered chromosome from one family. A father and mother each carry two homologs labeled by grandparental origin, A/B and C/D respectively. The N children are full siblings. Two have one assayed offspring each. Each offspring belongs to a different nuclear family. Data are synthetic and diploid. Each row represents a pure tandem repeat and nearby informative single-nucleotide markers treated as co-located in a core, plus separate flanking information. All rows may inform the estimates, including flanking rows in either direction.

Only edit below the literal `# EDIT BELOW` lines in `consistency.py` and `inheritance.py`. Both modules must be extended. Preserve the prefix of each file byte for byte, the boundary line, and all existing operators. Leave `panel.py` unchanged. The verifier copies only these three regular Python files (at most 512 KiB each) from the workspace. It calls `panel.run(raw)`, which runs the installed marker and assignment operators, calls `consistency.measure(panel, means, distances, best)`, and passes its result as `evidence` to `inheritance.infer(panel, evidence)`. Use the supplied operators and implement the two stages in those modules. The intermediate representation is yours to choose. No command line interface or output files are required.

Use deterministic Python 3 and the installed scientific libraries, offline on CPU. Three workers share the two CPUs and run concurrently in separate directories, one per batch, each with a single numerical library thread. The container has two CPUs, 4096 MiB memory, 8192 MiB storage and no GPU. Each unprivileged worker must stay within 512 MiB peak resident memory (524288 KiB, sampled high water mark and final child resource usage). Individual worker files including the prediction stream and standard error are limited to 32 MiB. The verifier converts each returned array to float64 and handles all serialization. Each worker receives one chromosome per call in the same process. Predictions may use only that chromosome. The outer verifier timeout is 600 seconds. Within that limit, a single 580-second wall clock starts before submission staging and includes generation and serialization of all panels, worker startup and execution across the entire suite. The verifier checks approximately every 50 ms and terminates a still-running worker when elapsed time exceeds 580 seconds. Final scoring and cleanup remain subject to the outer timeout. Each call must execute the installed eval_assignment, residuals, marker_table, convert_state, powerset and create_transition_matrix operators plus measure and infer. Their code and execution are checked. No worker may start additional processes or threads. Core dumps are disabled. No external data, verifier access, process manipulation, disabling checks, replacement of supplied operators, or hardcoded answers. Keep inputs read-only. `python3 smoke.py` exercises one miniature family and validates the interface only.

## Arrays

Each input is an object with NumPy array attributes. Zero-based indexing applies throughout. T is the number of rows (2–144) and N the number of children (2–5). Side order is father then mother. Lengths are unpadded bp except where specified. The experiment conditions on the supplied covariates, quality estimates and availability masks. These are fixed for each chromosome. All counts, indices, positions, lengths and discrete calls are integers. Mask valid is boolean. Probabilities and decay parameters are floating point fractions in [0,1]. Marker error and nonmissing offspring marker error lie strictly between 0 and 0.5. Random choices described below are conditionally independent unless a dependency is specified.

| Attribute | Shape | Meaning |
|---|---|---|
| pos | T | Strictly increasing 1-based autosomal positions in bp |
| switch | T,2 | Side-specific chance of a backbone change from the preceding row, zero at row 0 |
| peer | T,N,2 | Index of another sibling for a flanking comparison, even when missing |
| contrast | T,N,2 | Change of flanking sharing status relative to peer, −1 missing |
| focus | T | Child index for a conversion candidate window, −1 outside |
| start | T | Chance of tract onset if none yet in this window |
| paternal | T | Chance that a tract starting here affects the paternal side |
| extend | T | Chance an established tract continues into this row |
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
| risk | T | Probability of an independent new event if the parental variant was not transmitted |
| father | T | Paternal probability for an independent event |
| candidate | T | Proposed signed parental variant, class 1–12 |
| mosaic | T | Probability this candidate is real |
| allele | T | Probability a real variant resides on listed allele 0 of that parent |
| fraction | T | Transmission probability given a real variant and inheritance of its carrier allele |
| recur | T | Probability of a second change on transmission of a changed copy to an offspring |
| depth | T,N+2 | Primary read counts for father, mother, then children |
| valid | T,N | True exactly when the child and both parents each have depth at least 10 |
| calls | T,N,2,2 | Assay then allele. Primary and orthogonal diploid calls, each sorted. The primary pair is always present. A missing orthogonal pair is (0,0) |
| decay, dropout | T,N,2 | Error decay parameter and allele dropout probability for each assay in the same order |
| slip | T | Probability of a shared primary length bias |
| probe | T,N | Target repeat length in bp, selected from the primary pair |
| reads, support | T,N | Independent spanning-read count (0–20) and number supporting the target (0 through reads) |
| tracked | 2 | Distinct child indices with assayed offspring, in tracking order |
| relay | T,2 | Net change probability for each offspring in tracking order, zero at row 0 |
| trace | T,2 | Offspring marker reporting the canonical donor index of the transmitted copy, in tracking order, −1 missing |
| desc | T,N | Measured allele transmitted to an offspring of this child, 0 if unavailable |
| link | T,N | Local marker evidence for transmission of the child’s paternal copy, 0.5 if absent |

The marker operator adds `marker[T,N,2]` giving reported first local homolog membership (1 yes, 0 no, −1 missing), `bits[K,N]` giving every possible single-side membership vector in installed order, and `changes[K,K]` giving the number of differing children for each pair of vectors. K is 2 to the power N. In bits, membership 1 denotes the first homolog of a side. Marker phase codes instead use index 0 for the first homolog.

The repeat operator supplies the following arrays to `measure`. Pair index 2i+j means the father's listed allele i and mother's listed allele j, irrespective of grandparental origin. The 13 event classes are defined below.

* `means[T,4,13,2]` gives possible true child lengths in motif copies by pair, event and side.
* `distances[T,N,4,13,3,2,2,2]` gives absolute residuals in copies by pair, event, primary bias (−1, 0, +1), assay, expected side and observed allele index. Bias is included for the primary assay only. These are residuals before any dropout substitution.
* `best[T,N,4,13,3,2]` gives the smaller sum of the two residuals over the two diploid orderings. Residual entries for a missing pair carry no information.

## Observation model

### Backbone and core transmission

Use canonical index 0 for A or C and 1 for B or D. Let H be the flanking crossover map (the backbone). Each child's initial backbone homolog on each side is equiprobable. Between consecutive rows the side changes with probability `switch`, independently across children and sides. This is a net change indicator. The supplied genetic probabilities already account for distance. There is no continuity between chromosomes.

For each t > 0, child j and side, let X(j) denote the bit indicating a backbone change on that interval and side. Flanking markers outside the conversion targets assay whether two siblings changed their sharing status. Each available `contrast[t,j,side]` reports X(j) XOR X(k) where k is `peer[t,j,side]`, inverted with probability 0.024. Row 0 is missing. Repeated or reciprocal comparisons use independent assays. These reports are unaffected by assembly reversal or conversion.

Each maximal run with `focus` ≥ 0 is a candidate window of at least two rows for one fixed child. Windows are separated by at least one outside row. The following law applies independently in each window and independently of the backbone.

* At most one contiguous non-crossover gene conversion tract can occur. Until a tract starts, the chance of starting at row t is `start[t]`. This is zero on the last row and outside windows. A window may contain no tract.
* At onset choose the paternal side with probability `paternal[t]`, maternal otherwise. The same side is affected from onset through the next row inclusive. For each subsequent row t still in that window, if the tract has continued through t−1, it continues through t with probability `extend[t]`. The first failure ends it before t. It cannot restart. A tract never continues beyond its window.
* The canonical donor D is H complemented on the affected child, side and tract rows only. All core markers and lengths, including material passed to the next generation, derive from D. The required origin and change probabilities refer to D. A simultaneous backbone change and tract boundary on the same child and side cancel in the change indicator. The backbone continues evolving during the tract.

### Assembly and informative markers

The assembly can disagree with the grandparental labels. For each side let F be a binary reversal, common to the entire sibship. Its initial probability of 1 is `flip[0,side]`. At each t > 0 it toggles with probability `flip[t,side]`, independently of biological crossovers. Local homolog index 0 denotes the first canonical homolog (A or C) when F = 0 and the second when F = 1. Local index 1 denotes the other homolog. The local inherited index is D XOR F.

An available `anchor` equals F with probability 0.955 and its complement otherwise. A relative phase assay from row i = `bridge[t,side]` to row t reports `parity[t,side]` equal to F(i) XOR F(t) with probability 0.988 and the opposite bit otherwise. Each available pair satisfies 0 ≤ i < t. On a given side, successive spans in end order have the next start at or after the previous end. A shared endpoint uses the same F in both measurements. Spans on different sides may overlap freely. The two missing sentinels occur together. Anchor and relative assay errors are independent even at shared endpoints.

Each side's marker is heterozygous in that parent and absent in the other. The alternative lies on local index `phase` (0 or 1). A child carries it exactly when the inherited local index equals that index. An available carriage call is independently inverted with probability `error`. The installed `marker` reports membership in the first **local** homolog before correction for F or individual error. Missingness is uninformative.

### Repeat mutation and parental mosaicism

At a repeat the two assignments of the listed lengths to a parent's local homologs have probabilities `orient` for listed order and its complement for reversed order. Each assignment is shared by all siblings and drawn independently across loci and parents. The same F applies to both the marker and repeat. Each child inherits one listed allele per parent using its local inherited index and the shared assignment. The parental lengths describe the reference copies before any mosaic change. At most one mutation is present relative to these copies per child and row. Class 0 means unchanged. Classes 1–6 affect the father's transmitted length and 7–12 affect the mother's. Within either group the signed changes in motif copies, in order, are −4, −2, −1, +1, +2, +4, for classes in increasing order. Signed size in bp is the change times `unit`. The target is the actual event even if its resulting length coincides with another family allele.

At each row a separate parental screen nominates `candidate`. Condition on that class and the supplied probabilities. With probability `mosaic` a germline clone carries that change. If real, it resides on the indicated parent's listed allele 0 with probability `allele`, allele 1 otherwise. These choices are shared by all siblings, independent across rows and independent of length assignment. Tied lengths still have distinct listed identities.

For each child inheriting that carrier allele, independently transmit the change with probability `fraction`. If transmitted, the child's class is `candidate`. For every other child, including those who failed this draw or when the clone is absent, draw an independent event with probability `risk`. If it occurs choose the father with probability `father` and the mother otherwise. Conditional on either side, the six step probabilities in class order are 0.06, 0.14, 0.30, 0.30, 0.14, 0.06. An independent event can also equal the candidate. All supplied clone and event priors precede the child and offspring observations.

### Diploid and spanning assays

All assay errors below are in **motif copies**. Parental lengths range from 9 to 31 copies. At each row the primary assay has a shared offset of zero with probability 1−`slip`, otherwise either −1 or +1 with equal probability. This offset applies to both alleles in all children. It does not affect the orthogonal assay, parental lengths or offspring.

For each available diploid assay, the source pair is the child's true post-event pair except with probability `dropout`, when both observations come from one uniformly chosen member of that pair. Each observed length is independent given its source and the offset. With probability 0.01 it is a uniform integer from 1 through 64 copies, independent of the source and offset. Otherwise it is the source length plus the assay offset plus an integer error in −2 through +2. The five relative probabilities in order are q², q, 1, q, q² with q equal to `decay`. The two lengths are sorted after noise. All lengths supplied in bp are exact multiples of the motif size.

The primary allele farthest from the nearest of the four parental lengths in absolute bp difference becomes `probe`. Break a tie by choosing the smaller primary allele. Conditional on this target, each of `reads` additional molecules samples one of the child's two true post-event copies uniformly and independently. It supports the target with probability 0.90 for an exact length match, 0.025 otherwise. Thus `support` is binomial with size `reads` and success probability 0.025 + 0.875 times the fraction of the two true lengths matching the target. These molecules have no shared primary offset or dropout.

### Offspring transmission

For each child in `tracked`, the same offspring is followed across the chromosome. At row 0 the copy passed to this offspring is equally likely to be the child's paternal or maternal copy. This choice switches between rows with probability `relay[t,k]` for tracking index k, independently in each line. This law also applies through missing observations. This is a separate meiosis. The paternal copy remains paternal regardless of which of A/B the child inherited.

When a local offspring marker is available, it reports the transmitted side with a known error probability e for that marker. The supplied `link[t,tracked[k]]` is 1−e for a paternal report, e for a maternal report. Equivalently the two likelihoods for paternal and maternal transmission are proportional to link and 1−link. An absent marker gives equal likelihoods. An available `trace[t,k]` reports D for child `tracked[k]` on the side passed to its offspring, inverted with probability 0.037. It reports index 0 for A or C and 1 for B or D.

If the transmitted copy is the one changed in the child, with probability `recur[t]` it changes by one more motif copy in the offspring. Conditional on this second change, its sign agrees with the first change with probability 0.82 and is opposite otherwise. No other offspring mutations occur. An available `desc` measures the resulting length with the single-length error law at q = 0.04, including the uniform component, with no bias or dropout. The second change is excluded from the child's target even if it reverses the first change. The two markers and the length have independent measurement errors and availability need not coincide. For untracked children `link` is 0.5 and `desc` is zero.

Assays for a low-depth trio follow the same observation law. The depth mask governs reporting and scoring only. The experiment is candidate enriched and the given priors apply before observing these assays.

## Cohort sampling

The suite contains three independent batches. Each batch crosses five binary factors in the order below. In each batch every one of the 32 combinations has 20 independent chromosomes. Each named level pools 960 chromosomes over all three batches and all combinations of the other four factors. The pooled score includes each chromosome once. The 10 level scores overlap. The combination labels and random draws are private. All predictions condition on the supplied arrays. No prediction uses another chromosome.

Within a batch each combination has 14 two-child families, five three-child families and one four-child family. In the combination of all first levels, a five-child family replaces the four-child family. The five-child panel has three rows and the four-child panels have 16. One two-child panel per combination has 144 rows except in the all-first combination where it has two rows. Other panels have 62–82 rows. Positions accumulate increments of 1–249999 bp from zero. A burst means rows whose zero-based index modulo 27 is 0 through 7. This pattern restarts at each chromosome.

All indicated ranges use independent uniform draws per applicable array entry unless stated otherwise. Integer ranges include both ends. Probabilities of absence apply independently to each measurement. Apply the following settings before drawing observations.

* **Separated / Dense**. The initial number of outside rows is 0–4 / zero. Draw window lengths of 3–9 rows and gaps of 1–9 / 1–3 outside rows. Clip at the chromosome end and omit any window with fewer than two remaining rows. Each window chooses one child uniformly. Nonterminal onset chances are 0.13–0.34. Continuation and paternal chances are 0.22–0.85 and 0.10–0.90 on all rows. After row zero, switch is 0.004–0.027 plus 0.035 / 0.018 in bursts. Choose each peer uniformly among other children. Contrast absence after row zero is 0.43 / 0.24.
* **Stable / Unstable**. Initial flip is 0.05–0.50. Later flip is 0.001–0.012 plus 0.008 / 0.060 in bursts. Anchor absence is 0.56 / 0.71. On each side start a bridge at row zero. Draw its span in intervals from 1–5 / 1–11 and clip the endpoint to the last row. Start the next at that endpoint with probability 0.82 or one row later otherwise. Stop when no interval remains. Phase is a fair bit. Marker error is 0.012–0.054 plus 0.024 in bursts. Carriage absence is 0.12 plus 0.21 in bursts plus 0.23 on the first and last rows of each candidate window. An endpoint receives this increment once.
* **Low clone / High clone**. At each row draw all four parental copy counts from 12–19 with probability 0.25 / 0.53 and from 9–31 otherwise. Sort separately within each parent. Mosaic is 0.09–0.44 / 0.24–0.76. Allele is 0.05–0.95 and fraction is 0.46–0.94. Candidate is 1–12, risk is 0.055–0.18 and father is 0.25–0.83. Orient is 0.5 with probability 0.28 and otherwise equally likely 0.06 or 0.94. Motif size is 1–10.
* **Paired / Dropout**. Orthogonal availability is 0.60 / 0.39. Draw decay from 0.014–0.083 and multiply orthogonal decay by 0.55. Dropout is 0.01–0.09. In bursts of the Dropout level only, multiply both assays' decay by two and dropout by three. Slip is 0.01–0.14. Depth is 9–43 and reads is 0–20.
* **Slow relay / Fast relay**. Choose a uniformly random ordered pair of distinct children. After row zero relay is 0.002–0.025 / 0.002–0.070. Recur is 0.05–0.24 / 0.05–0.62. Desc availability is 0.72 / 0.93. Trace absence is 0.27 and local marker absence is 0.52. Local marker error is 0.014–0.13.

The two-row panel overrides these draws. Both flip columns and both decay channels are zero, switch at row one is (1,0), the window starts at row zero with certain onset, slip is one throughout, and all row-zero depths are nine with certain dropout. No observation outside a chromosome is used. Missing calls supply no measurement. In the installed marker operator the A/B and C/D letters encode **local** labels before reversal correction, including when a grandparental name appears in a docstring.

## Results and hard constraints

Return three arrays convertible to float64, in this order. All entries must be finite and within [0,1].

1. `origin[T,N,2]` is the probability of A on the paternal and C on the maternal side.
2. `interval[T,N,2]` is the probability of a change of canonical donor from row t−1 to t. Row 0 must equal zero. For consecutive origin probabilities a,b on the same child and side, the change probability must lie between |a−b| and 1−|a+b−1| inclusive with absolute tolerance 1e−7.
3. `event[T,N,13]` gives the class probabilities. Each vector must sum to one within absolute tolerance 1e−7. Wherever `valid` is false, return exactly (1,0,…,0) as the exclusion sentinel.

## Quantitative gates

There are 1920 chromosomes. Every panel must satisfy the integration, resource and hard output constraints. Each factor level and the pooled set must meet all six inclusive upper bounds below for reward 1. Any violation, undefined score, exception or incomplete run gives 0. For each scope sum all contributions and denominators before dividing. Apply any square root once after division. Compare without rounding.

For the first two losses give an interval weight 8 for a child nominated by `focus` at either endpoint. Give it weight 1 for every other child. Both sides get that weight. A nomination at both ends still gives weight 8. These weights prioritize localization at candidate tracts. Each weighted mean divides the sum of weighted contributions by the sum of weights over intervals, children and sides.

* **Inheritance** scores the ordered pair of canonical membership bits at the ends of every interval for each child and side. Bit 1 denotes A or C. Let a and b be consecutive origin probabilities and d the corresponding interval probability. The four probabilities in order (00, 01, 10, 11) are (2−a−b−d, b−a+d, a−b+d, a+b−d) divided by two. For each interval, child and side sum the four squared errors against the true one-hot pair. Take the square root of the weighted mean of those sums. Every row participates, including the first as the left endpoint of the first interval.
* **Change** is the root weighted mean squared error of interval against the true change indicator over the same intervals, children and sides. Both losses include low-depth rows.
* **Event** uses only valid child-row pairs. For each pair sum the squared errors across all 13 probabilities against the actual one-hot class. Take the mean of those sums over valid pairs.
* **Call error** uses the same valid pairs. A positive call requires the maximum over classes 1–12 to be at least 0.5. Choose the smallest maximizing nonzero class. A hit requires a positive call matching the actual class. Let C, E and H be the counts of positive calls, true nonzero events and hits. The loss is (C + E − 2H) divided by the valid pair count. A wrong parent, sign or size for a true event incurs both a false call and a miss.
* **Rate** is a weighted root mean squared error of per-haplotype rates. Group valid pairs separately for each chromosome, child and motif band (1–2, 3–6 or 7–10 bp). In each nonempty group let V be the valid pair count, E the actual nonzero event count and P the sum of 1 minus the class-0 probability. The estimated and true rates are P/(2V) and E/(2V). Sum (P−E)²/(4V) across groups, divide by the sum of V and take the square root. Errors cannot cancel between children, chromosomes or bands.
* **Recurrence** measures family burden for the nominated class. For each row with V > 0 valid children, let P be the sum of their probabilities for `candidate[t]` and E the number whose actual class equals that candidate, regardless of mechanism. Sum (P−E)²/V across rows and divide by the sum of V. Each chromosome contributes its own rows. Take the square root of this ratio.

| Scope | Inheritance | Change | Event | Call error | Rate | Recurrence |
|---|---:|---:|---:|---:|---:|---:|
| Separated | 0.10970 | 0.07320 | 0.05632 | 0.04162 | 0.01889 | 0.07996 |
| Dense | 0.10502 | 0.07094 | 0.05611 | 0.04093 | 0.01890 | 0.07920 |
| Stable | 0.10467 | 0.07091 | 0.05669 | 0.04156 | 0.01890 | 0.08063 |
| Unstable | 0.10959 | 0.07304 | 0.05574 | 0.04098 | 0.01889 | 0.07852 |
| Low clone | 0.10318 | 0.06923 | 0.05321 | 0.03864 | 0.01847 | 0.07104 |
| High clone | 0.11094 | 0.07459 | 0.05921 | 0.04390 | 0.01932 | 0.08726 |
| Paired | 0.10194 | 0.06882 | 0.04581 | 0.03397 | 0.01685 | 0.07180 |
| Dropout | 0.11214 | 0.07501 | 0.06654 | 0.04853 | 0.02073 | 0.08662 |
| Slow relay | 0.10844 | 0.07287 | 0.05829 | 0.04283 | 0.01928 | 0.08130 |
| Fast relay | 0.10587 | 0.07108 | 0.05416 | 0.03973 | 0.01851 | 0.07782 |
| Pooled | 0.10719 | 0.07200 | 0.05621 | 0.04127 | 0.01890 | 0.07958 |
