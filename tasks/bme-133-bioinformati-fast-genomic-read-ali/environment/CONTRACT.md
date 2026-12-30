# Paired alignment export

## Submission and execution

Edit both `seed.cpp` and `pe.cpp` after their respective `// EXTENSION POINT` lines. Keep each file at most 1 MiB and leave the prefixes (including the marker and newline), headers, C sources and driver byte-identical. Implement the two functions declared in `panel.hpp`. You may add helpers and standard headers within those regions. Use C++17 and the standard library. Additional files, binaries and Makefile edits do not enter grading.

The fixed driver supplies a batch of capture fragments and read pairs. For every eligible locus and each mate it calls

```cpp
Extension mb_extend(const Library&, const Read&, const string& ref);
```

Within each panel the driver visits pairs in input order, then hits in ascending locus ID order and ends in order 0, 1. The function receives one oriented reference window and one read in the same orientation. An Extension contains a vector of Row objects with expanded path strings in `ops`. An empty vector declines that end at that locus. The two doubles in each `value` and in `total` are private scratch fields for communication between the modules. They have no prescribed meaning and the scorer ignores them. The driver then calls once per pair

```cpp
vector<Pick> mb_pair(const Library&, const vector<Hit>&);
```

A Hit holds one Locus with two windows and its two Extensions. Return 1 to 64 Picks. Each Pick holds three **zero-based indices** into the current hit vector, that hit's first row vector and that hit's second row vector, respectively. The hit index can differ from the locus ID. No input storage is valid beyond its owning call or batch. Private counters may persist between calls in the same process. Only the current and earlier calls are available when a list is returned. Each new regime starts a fresh process. Do not change input data, perform I/O, override the driver, launch other programs or access external state. Respect these interfaces even when selecting a single path.

For local use, `make` builds `./mapper`, which reads stdin and writes stdout. `./smoke.sh` uses one tiny panel and checks framing only. In grading, the frozen units are compiled separately and your units are built with `g++ -O3 -std=c++17 -static` on ARM64. Each regime runs in a new process with a 1 GiB address-space limit, a 32 MiB output limit and no external files. There are two CPU cores. Allow 150 s for compilation and at most 360 s combined for the 12 regime executions including the path checks between runs. The full verifier timeout is 600 s. These are failure guards. Speed within them earns no additional credit.

## Coordinates and inputs

The stream contains whitespace-delimited ASCII panels through EOF. The header has ten fields

```
fragment_count pair_count span mean sd mix conv0 conv1 open0 open1
```

Then come `fragment_count` records of `abundance DNA` and `pair_count` records of `R1 Q1 R2 Q2`. No FASTA markers or spaces occur inside strings. A panel has 1–12 fragments, 1–48 pairs and a common span L of 32–144 bp. Fragment DNA is uppercase A/C/G/T of length F in [2L, 1000]. The insert mean is in [2L,1000] bp, sd in [1,100] bp and |F−mean| ≤ 5 sd. Abundances are positive relative weights in [0.1,10]. State probability mix is in [0.05,0.95], conversion probabilities are in [0,1] and openings in [0.001,0.04]. Each read has length n in [L−8,L+8], uses uppercase A/C/G/T/N and comes with n qualities. N denotes a missing base call and still occupies one read position. A quality byte minus 33 gives its integer Phred score Q in [3,42].

Counts and span are integers. The remaining header fields and abundances are real numbers read as doubles. The two state indices in the header refer to the same states on both ends.

All coordinates are zero based, with half-open slices and no padding or wraparound. Fragment index f follows input order. Locus ID 2f uses the stored sequence, 2f+1 its reverse complement (A↔T, C↔G, N↔N). For this oriented sequence S, windows 0 and 1 are S[0,L) and S[F−L,F). End 0 is R1. End 1 is the reverse complement of R2 with Q2 reversed. The driver already performs this transformation. Both paths advance from left to right in these oriented windows. Fragment length is measured between the two outer boundaries, independent of read gaps.

Only the loci actually supplied in the hit vector participate, including in all denominators. The fixed index selects candidates from both ends using projected sequence matches and original-base checks. One supported mate suffices. Seed support imposes no restriction on individual paths within a retained locus. Every graded pair has at least one hit, with IDs distinct and ascending. Locus.prior is the fragment abundance times
`exp(0.721 * ln(2 * erfc(abs(F−mean)/(sd * sqrt(2)))))`
for either orientation. erfc is the complementary error function. Loci with equal windows remain distinct.

## Path and molecule weights

Each path is a nonempty expanded string over M, I and D. M consumes one read and one reference base, including mismatches. I consumes just one read base and D just one reference base. Start with zero consumed from each side. Finish with exactly n read bases and L reference bases consumed. The first and last operations must be M. I and D cannot touch in either order. After **every** operation the absolute difference between the two consumed counts is at most 8, inclusive. No clipping, counts, separators or implicit end operations are allowed. For instance, a run of two insertions is written II.

The following positive weights define the target distribution. They are scores of complete alignments and need no further gap-closing or boundary factors. For library state h in {0,1}, the weight W of one path is the product of these factors.

* For M, take the current read base y, its quality Q and the reference base r. Put e = 10^(−Q/10), with real division. For y=N the factor is 1/4. Otherwise let B(x) be 1−e if x=y and e/3 otherwise. For r=C the factor is (1−conv[h]) B(C) + conv[h] B(T). For any other r the factor is B(r). This convention applies to both oriented ends.
* For a maximal run of k identical gap operations the factor is open[h] times max(0.21^(k−1), 0.04 × 0.73^(k−1)). For an insertion run multiply this by 4^(−k) as well. No other quality or base factor applies to inserted or deleted positions. Each run counts once even if the two terms tie.

A hypothesis is (locus ID, path 0, path 1). Its unnormalized mass is

```
locus.prior × ((1−mix) W₀(path 0) W₀(path 1) + mix W₁(path 0) W₁(path 1))
```

Here each W subscript denotes the **shared state**, evaluated on the indicated mate and that locus. Normalize by the sum over **all legal path pairs at all eligible loci for this read pair**, including unreported paths. There is no normalization within a locus, path length, state or end. No paths are identified by sequence equivalence, gap shifting or score equality.

## Acceptance

The driver serializes a count followed by that many `locus_id path0 path1` triples per read pair in input order. All picks must resolve. Illegal paths, duplicate triples within a pair, missing or extra output, crashes or changes to the fixed source invalidate the entire submission. Unselected rows are not scored. Order within the list does not matter. Any deterministic choice among ties is valid. Two indices that resolve to the same row string at the same locus and end count as one row, including for duplicate detection.

Let P be the normalized distribution above, H the submitted set of triples for one read pair and R the set of distinct (locus ID, end number, path string) rows used by H. Let Q_H be P conditioned on membership in H, so Q_H(t) = P(t) / sum_{u in H} P(u) for t in H and zero elsewhere. For distributions D and E on the same discrete domain, TV(D,E) is half the sum of |D(x)−E(x)| over the entire domain. A projection sums the distribution over triples with the specified key. Compute six costs per read pair.

* **Joint loss J** is 1 minus the sum of P over H.
* **Mate loss M** is 1 minus half the sum, over R, of each row's marginal probability. A row's marginal sums P over all triples at its locus containing that path on that end, including all legal partner paths, even when absent from H.
* **Pair work A** is |H|, the number of downstream paired evaluations.
* **Row work U** is |R|, the number of distinct single-end alignment records to materialize. No reuse across input pairs is credited.
* **Locus distortion T** is TV between the projections of P and Q_H onto locus ID. Opposite orientations remain separate.
* **Mate distortion V** is the arithmetic mean over ends j = 0,1 of TV between the projections of P and Q_H onto (locus ID, path j). For Q_H, only exported triples contribute to a row, even if its other potential partners also appear elsewhere in H. Neither distortion conditions separately within a locus.

## Workload and aggregation

Each hidden regime contains 960 read pairs in 40 panels of 24 pairs. These are enriched stress samples. In each regime 58–68% of pairs differ from L in length on both ends, and 44–61% differ by exactly one base on both ends (either sign on each end). In 20–70% of panels at least two distinct fragments have identical pairs of reference windows after choosing their orientations. Equality here compares the two full DNA strings per fragment before conversion. The stream includes both dispersed gaps and gaps in short runs of identical bases. In a subset comprising 30–45% of panels both ends have a gap in a repeated base in every pair and a related fragment differs at one run boundary. The remaining panels can also contain repeats. One mate may consist entirely of missing calls even when its length differs from L. These fractions describe the inputs and impose no subgroup scoring rules.

There are 12 equally weighted regimes. The first pair of each process starts a new regime. Panel boundaries do not reset work or loss accounting. No previous panel contributes probability to the current pair. Within a regime use the arithmetic mean over its pairs. The pooled score uses the arithmetic mean over all 11,520 pairs. The worst score for **each column separately** is the largest of its 12 regime means. Lower is better throughout.

| Upper bounds | J | M | A | U | T | V |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.171 | 0.0496 | 19 | 14.5 | 0.00157 | 0.0598 |
| Worst | 0.365 | 0.102 | 21.5 | 19.4 | 0.00224 | 0.108 |

Each read pair is scored independently. Every bound must hold with absolute tolerance 1e-10 applied after averaging, without intermediate rounding to displayed precision. There is no per-pair quota beyond the hard list and validity rules. Reward is 1.0 for passing all checks and 0.0 otherwise.
