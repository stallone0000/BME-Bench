# Paired fragment and inheritance contract

## Build and scope

Work in `/workspace/src` using C++17 and the standard library. Implement both functions below in their existing translation units. In each editable file keep everything through the line `#include "kernel.hpp"` byte for byte, including its position. Replace the starter below that line, adding helpers or further standard includes there as needed. Preserve the existing namespace and function types. Each of these two files must change. The fixed sources and headers must remain unchanged. The verifier checks their bytes, the two fixed prefixes and the two changes. Only the original files under `src` are staged from regular files, up to 1 MiB each. No extra source files, alternate drivers or prebuilt binaries are used.

From `/workspace`, `make smoke` builds and checks one small example. The grading build uses `g++ -O3 -DNDEBUG -std=c++17` on the original .cpp filenames in lexical order. The fixed driver owns all I/O. Write deterministic, in-process numerical code using only the supplied arguments. No external I/O, persistent family data, subprocesses, wall clock dependence, cross-call signaling or changes to the driver or verification process. Numerical tables independent of the observations may be reused. Each family is a complete offline problem. No future family carries information about it.

## Input and coordinates

The driver reads whitespace-delimited ASCII. The first integer counts independent families. Each starts with six fields `L H N mean sd gap`, followed by L·H path records `frequency sequence`, then N fragment records `member read1 quality1 read2 quality2`. The header library parameters apply to all members. Families can differ. All base coordinates and indices start at zero. Intervals are half-open and distances are in bases. There is no padding, circular wrap, clipping or shared coordinate transform between paths.

* There are L diploid loci and H complete phased paths per locus. Column j = l·H + h means local path h at locus l. The strings already include the phased substitutions and length changes. Each path has its own forward coordinate axis. Equal strings in different columns retain their distinct labels. Frequencies are positive and sum to one per locus up to decimal roundoff.
* Member 0 is the first parent, 1 the second parent and 2 their child. For each locus, each parent carries two independent draws with replacement from that locus's frequencies. One uniformly chosen copy per parent passes intact to the child. Loci segregate independently. Transmitted and remaining copies may have identical labels. There is no mutation between generations and no off-panel source.
* Conditional on the family, each fragment independently chooses a uniform locus and a uniform one of the member's two copies there. A single fragment always comes from one path. Locus counts are random even when member totals are equal. Sequence identity, the number of matching paths and insert length do not alter these sampling weights.
* Both ends have m cycles. Fragment span is a normal variate with the stated mean and standard deviation, rounded to the nearest integer (half to even), conditioned after rounding on [2m+2, path length], inclusive. All fitting starts for that span are equally likely. Read 1 starts at the left boundary. Read 2 starts at the last included base and runs toward the left on the complementary strand. The right boundary is one past that last base.
* In each end's original sequencing direction, independently with probability `gap` there is one instrument indel, equally likely insertion or deletion. An insertion places a uniform DNA base at an output index chosen uniformly from 1 through m−2, consuming m−1 template bases in total. A deletion skips a template base at offset 1 through m−1 uniformly, consuming m+1 in total. Otherwise the first m template bases are used. On each emitted base independently, the probability of substitution is 10^(-Q/10), with equal probability for each other nucleotide. Q is the unsigned ASCII value of the corresponding quality character minus 33. This applies after indels, including inserted bases. Qualities are observed. Their distribution can vary by cycle and library.
* Legal sizes include 2–4 loci, 2–6 paths per locus (at most 4 for four loci), 3–300 fragments per family, 1–450 families per invocation. DNA is uppercase A,C,G,T. Paths are 200–900 bases, m is 50–150 and constant within each family. Every path has length at least 2m+2. Q is 5–41. Mean is 140–450, sd is 5–80 and gap is 0–0.2. These bounds describe the interface. The scored data are fixed synthetic homologous regions, with differing sequence composition, allele sharing, phased edits, coverage, insert distributions and noise.

## Function interfaces

`kernel.hpp` defines types in namespace `panel`. A Row is a vector of doubles. A Matrix is a vector of Rows.

**Sequence stage** in `sequence_utils.cpp`

```cpp
Row extend(const Library&, const End& left, const End& right,
           const std::vector<Candidate>& candidates);
```

Called once per pair. Both `End` objects are already oriented to increasing forward path coordinates. The driver reverse-complements read 2 and reverses its quality string. The candidate vector is in column order. Each candidate has the total path length and a Window for each mate. A window has an absolute path coordinate `start`, an estimated absolute leftmost coordinate `diagonal` and a borrowed view `bases`. For diagonal d, it covers [max(0,d−8), min(length,d+m+8)). An empty view means no anchor and both integer fields are zero. Negative diagonals and truncated windows are possible. Views expire on return.

The fixed front end uses the supplied sketch kernel with k=11 and w=5 on forward path and oriented end. Each matching key with equal strand contributes a vote for the difference of their center coordinates (path minus read). Highest count wins, smallest difference breaks a tie. This nomination has no correctness guarantee. No path is removed from the output even if an end lacks anchors.

Return one finite natural-log evidence score in [−1000000,1000000] per path for this pair. Larger values indicate stronger evidence. Scores are internal and share an arbitrary additive offset per pair. The driver sends their normalized exponentials in column order to the next stage. There is no separate score target.

**Family stage** in `alignment_utils.cpp`

```cpp
Calls resolve(const Family&);
```

Called once after all pairs. The fields `loci`, `h`, `frequency`, `member` and `evidence` contain L, H, the flat frequency vector, member IDs in input order and the N by L·H normalized evidence matrix. Return the following two matrices.

* `origin` has N rows, one per fragment in input order. Each row is a distribution over all L·H columns for the true source path of both mates. Its sum must be one.
* `copies` has four rows of L·H entries. Rows 0 and 1 are the transmitted and remaining copies of parent 0 respectively. Rows 2 and 3 are the transmitted and remaining copies of parent 1 respectively. Each contiguous H-entry locus block in every row is a separate probability distribution and must sum to one. These are marginal probabilities, including for homozygous parents. The child's copies are rows 0 and 2.

The driver prints origin followed by copies, one row per line with 15 significant digits. Every entry must be finite in [0,1]. Absolute sum tolerance is 0.000001 after serialization. No row may be missing. Values are scored as emitted, without rounding to calls, renormalization, or tie breaking. Probability ties are legal.

## Acceptance

All five errors are minimized. Each average uses its own denominator. For a fragment let p be its output row, j its true column and b its true locus. Let q_l be the sum of p within locus l. For a parent or child copy at one locus, e_r is the predicted H-vector for row r minus the one-hot vector of the simulated true label for that row. Squared norm means sum of squares over H labels.

| Error | Observation and quantity averaged |
|---|---|
| Location | Every fragment, 1 − 2q_b + sum over l of q_l² |
| Path | Every fragment, −ln(max(0.000001,p_j)) |
| Minor path | Same as Path, restricted to fragments whose true column has frequency strictly below 0.145 |
| Transmission | Every locus and each r in {0,2}, squared norm of e_r |
| Dosage | Every locus and each pair (r,s) in {(0,1),(2,3),(0,2)}, squared norm of e_r+e_s |

All scored regimes have minor-path observations. Pooling concatenates observations across all families and regimes before taking each mean. Each regime is also scored independently with the same definitions. Regime numbers here start at zero. The table gives inclusive upper limits without any additional tolerance.

| Scope | Location | Path | Minor path | Transmission | Dosage |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.326 | 0.605 | 0.735 | 0.148 | 0.246 |
| Each of 0, 1, 3, 4, 6, 8, 9, 11 | 0.325 | 0.626 | 0.742 | 0.168 | 0.306 |
| Each of 2, 5, 7, 10 | 0.415 | 0.812 | 1.010 | 0.245 | 0.400 |

Reward is 1 only if integration, execution, all probability invariants and every limit pass. Any failure yields 0. There are 12 independent process invocations with 450 families each. The verifier allows 120 seconds to compile, 150 seconds per invocation and 600 seconds overall, on two CPU cores. The address-space limit is 2700 MiB per process and the output file limit is 96 MiB per invocation. Do not use a GPU.
