# Serial single-cell capture and inheritance contract

## Build and scope

Work in `/workspace/src` using C++17 and the standard library. Implement both functions below in their existing translation units. In each editable file keep everything through the line `#include "kernel.hpp"` byte for byte, including its position. Replace the starter below that line, adding helpers or further standard includes there as needed. Preserve the existing namespace and function types. Each of these two files must change. The fixed sources and headers must remain unchanged. The verifier checks their bytes, the two fixed prefixes and the two changes. Only the original files under `src` are staged from regular files, up to 1 MiB each. No extra source files, alternate drivers or prebuilt binaries are used.

From `/workspace`, `make smoke` builds and checks one small example. The grading build uses `g++ -O3 -DNDEBUG -std=c++17` on the original .cpp filenames in lexical order. The fixed driver owns all I/O. Write deterministic, in-process numerical code using only the supplied arguments. No external I/O, persistent family data, subprocesses, wall clock dependence, cross-call signaling or changes to the driver or verification process. Numerical tables independent of the observations may be reused. Each family is a complete offline problem. No future family carries information about it.

## Input and coordinates

The driver reads whitespace-delimited ASCII. The first integer counts independent families. Each starts with six fields `L H N mean sd gap`, followed by L·H path records `frequency sequence`, then a partition table, then N fragment records `member read1 quality1 read2 quality2`. The header library parameters apply to all members. Families can differ. All base coordinates and indices start at zero. Intervals are half-open and distances are in bases. There is no padding, circular wrap, clipping or shared coordinate transform between paths.

The partition table contains consecutive records until their counts total exactly N. Each record has the form

```text
count collision capture[0] ... capture[L*H-1] switch_prob[0] ... switch_prob[count-2]
```

A record covers the next `count` fragment rows, all from one member, in physical subspot order. Count ranges from 1 to 16. The last array is empty for a singleton. Each capture efficiency is in [0.1,10], collision in [0,1] and each switch probability in [0,0.5]. These calibration values, partition sizes, member IDs and qualities are supplied covariates. Their distributions do not depend on the hidden genotypes or template choices.

* There are L diploid loci and H complete phased paths per locus. Column j = l·H + h means local path h at locus l. The strings already include the phased substitutions and length changes. Each path has its own forward coordinate axis. Equal strings in different columns retain their distinct labels. Frequencies are at least 0.001 and sum to one per locus up to decimal roundoff.
* Member 0 is the first parent, 1 the second parent and 2 their child. For each locus, each parent carries two independent draws with replacement from that locus's frequencies. One uniformly chosen copy per parent passes intact to the child. Loci segregate independently. Transmitted and remaining copies may have identical labels. There is no mutation between generations and no off-panel source.

### Serial capture

A partition is one capture pulse. Read each member's pulses in table order, ignoring intervening pulses from the other members. Each successive group of D = 2L pulses of that member is one train. A final train may be shorter. Each train starts with a separate diploid cell from this member. All trains share the family's genotypes but have independent capture and sequencing randomness conditional on those genotypes and the stated covariates.

* At the start of a train the reservoir contains one physical template per chromosomal copy at each targeted locus, D in total. Two copies of the same label are distinct templates. At every pulse, including the first, exactly one fresh template is drawn. Write d_j for the **remaining** number of templates in column j just before this draw and a_j for this pulse's capture efficiency. The probability of drawing column j is d_j a_j / (sum over k of d_k a_k). Within a column, remaining templates are equiprobable. The draw permanently removes one template from the reservoir even if it yields no fragments. A train never borrows from another cell.
* The first pulse uses its fresh template alone, regardless of the collision field. At every later pulse independently, with probability 1 − collision the old material washes out and only the fresh template emits. With probability collision, the template that emitted the **last fragment of the preceding pulse of this train** persists alongside the fresh one. Its presence does not alter the fresh draw. In that case the first fragment is from the persistent template. For each successive fragment, independently switch between those same two physical templates with probability switch_prob[i] on the link from i to i+1, otherwise stay. The physical templates may have equal labels. In a single-template pulse all switches are ignored.
* Only the last emitting template can persist into the next pulse. The other, if any, is lost. The same template may persist through several pulses. Nothing persists across train boundaries. Both mates of a fragment always use the same template.

### Read generation

* Fragments represent independent sublibrary draws from amplified material given their source columns. Starts and spans can recur. Subspot order is distinct from base coordinate order.
* Both ends have m cycles. Fragment span is a normal variate with the stated mean and standard deviation, rounded to the nearest integer (half to even), conditioned after rounding on [2m+2, path length], inclusive. All fitting starts for that span are equally likely. Read 1 starts at the left boundary. Read 2 starts at the last included base and runs toward the left on the complementary strand. The right boundary is one past that last base.
* In each end's original sequencing direction, independently with probability `gap` there is one instrument indel, equally likely insertion or deletion. An insertion places a uniform DNA base at an output index chosen uniformly from 1 through m−2, consuming m−1 template bases in total. A deletion skips a template base at offset 1 through m−1 uniformly, consuming m+1 in total. Otherwise the first m template bases are used. On each emitted base independently, the probability of substitution is 10^(-Q/10), with equal probability for each other nucleotide. Q is the unsigned ASCII value of the corresponding quality character minus 33. This applies after indels, including inserted bases. Qualities are observed. Their distribution can vary by cycle and library.
* Legal sizes include 2–4 loci, 2–6 paths per locus (at most 4 for four loci), 3–300 fragments per family, 1–6000 families per invocation. DNA is uppercase A,C,G,T. Paths are 200–900 bases, m is 50–150 and constant within each family. Every path has length at least 2m+2. Q is 5–41. Mean is 140–450, sd is 5–80 and gap is 0–0.2. These bounds describe the interface. The scored data are fixed synthetic homologous regions, with differing sequence composition, allele sharing, phased edits, coverage, insert distributions and noise.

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

Called once after all pairs. The fields `loci`, `h`, `frequency`, `member` and `evidence` contain L, H, the flat frequency vector, member IDs in input order and the N by L·H normalized evidence matrix. The `partitions` vector contains the table in order, with `begin` equal to the zero-based global index of its first fragment within the family. Return the following two matrices.

* `origin` has N rows, one per fragment in input order. Each row is a distribution over all L·H columns for the true source path of both mates. Its sum must be one.
* `copies` has four rows of L·H entries. Rows 0 and 1 are the transmitted and remaining copies of parent 0 respectively. Rows 2 and 3 are the transmitted and remaining copies of parent 1 respectively. Each contiguous H-entry locus block in every row is a separate probability distribution and must sum to one. These are marginal probabilities, including for homozygous parents. The child's copies are rows 0 and 2.

The driver prints origin followed by copies, one row per line with 15 significant digits. Every entry must be finite in [0,1]. Absolute sum tolerance is 0.000001 after serialization. No row may be missing. Values are scored as emitted, without rounding to calls, renormalization, or tie breaking. Probability ties are legal. Two adjacent fragments within a partition must have equal origin probabilities in every column to absolute tolerance 0.000001 whenever the pulse starts a train, collision is zero or their connecting switch probability is zero. Such pairs necessarily share one origin.

### Physical inventory

On scored families, every member has one complete train. A pulse is known to use only its fresh template if it is first in the train or collision equals zero. For each member and column j let F_j be the sum of the origin probabilities in column j from **only the first fragment** of each such pulse. Count a qualifying pulse once. Let C_j be the sum of that member’s two predicted copy entries in column j (rows 0 and 1 for parent 0, 2 and 3 for parent 1, 0 and 2 for the child). Require F_j − C_j ≤ 0.000001. If all D pulses qualify, require |F_j − C_j| ≤ 0.000001. The other pulses can consume a fresh copy without ever showing it. This check uses the serialized probabilities and is applied separately to every scored family. No inventory check applies to unscored probes.

## Acceptance

All six errors are minimized. Each average uses its own denominator. For a fragment let p be its output row, j its true column and b its true locus. Let q_l be the sum of p within locus l. For a parent or child copy at one locus, e_r is the predicted H-vector for row r minus the one-hot vector of the simulated true label for that row. Squared norm means sum of squares over H labels.

| Error | Observation and quantity averaged |
|---|---|
| Location | Every fragment, 1 − 2q_b + sum over l of q_l² |
| Path | Every fragment, −ln(max(0.000001,p_j)) |
| Exhaustion | Same as Path for the first fragment of pulse D of each train (pulses counted from 1) |
| Junction | Same as Path for the first fragment of each noninitial pulse with collision ≥ 0.9, regardless of the realized collision |
| Transmission | Every locus and each r in {0,2}, squared norm of e_r |
| Dosage | Every locus and each pair (r,s) in {(0,1),(2,3),(0,2)}, squared norm of e_r+e_s |

All scored regimes have both Exhaustion and Junction observations. Pooling concatenates observations across all families and regimes before taking each mean. Each regime is also scored independently with the same definitions. Regime numbers here start at zero. The table gives inclusive upper limits without any additional tolerance.

| Scope | Location | Path | Exhaustion | Junction | Transmission | Dosage |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.1016 | 0.1671 | 0.2867 | 0.1469 | 0.2114 | 0.2923 |
| 1 | 0.0939 | 0.1593 | 0.3042 | 0.1360 | 0.2232 | 0.3433 |
| 2 | 0.1218 | 0.2091 | 0.4237 | 0.1873 | 0.2502 | 0.3662 |
| 3 | 0.1495 | 0.2565 | 0.5018 | 0.2333 | 0.2653 | 0.4060 |
| 4 | 0.1218 | 0.2030 | 0.3937 | 0.1847 | 0.2291 | 0.2970 |
| 5 | 0.1383 | 0.2449 | 0.4597 | 0.2162 | 0.2663 | 0.4422 |
| Pooled | 0.1235 | 0.2105 | 0.3950 | 0.1899 | 0.2423 | 0.3570 |

## Execution and verification

Reward is 1 only if integration, execution, probability and inventory checks and all 42 accuracy limits pass. Any failure yields 0. Limits apply before display rounding. The verifier checks repeated execution of a family, its inclusion between two other families and its inclusion before another family for per-entry absolute differences at most 1e-12. Unscored stress inputs check output validity and locked links and may use extreme legal values, repeated sequences, fixed starts and atypical read combinations. They are not random draws for accuracy estimation.

Each scored regime is one process invocation with 6000 families. The verifier runs up to two invocations concurrently on two CPU cores. Candidate compilation has a 120 s limit. The verifier helper has a separate 60 s compilation limit. Each mapper invocation, scored or unscored, has a 150 s limit, 2700 MiB address-space limit and 192 MiB output file limit. The internal elapsed-time limit through scoring is 580 s including compilation, probes, data generation and all regimes. The outer verifier timeout is 600 s. Container memory is 4096 MiB. Do not use a GPU.
