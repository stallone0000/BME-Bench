# Diploid structural variation in a nuclear family

## Unit of inference

One record is a separate autosomal block. It covers n ordered, nonoverlapping biallelic sites with reference and alternate DNA branches at each site. Known candidate alleles delimit the search space. No variant discovery outside this panel is scored. Intervening sequence is masked. Only order and molecule linkage are meaningful across sites. All DNA is uppercase A,C,G,T oriented in increasing reference direction. Strings include local flanking sequence. A deletion is represented by the complete shorter branch. Sequence offsets start at zero, intervals are half-open, lengths count bases. All indices start at zero. There is no temporal ordering of reads or streaming restriction within a block. Blocks are independent. Do not use other records, their order or any hidden files as evidence.

Four parental chromosome paths are independent. Within each path the true branch at site i is 1 with the supplied population frequency f[i], independently across sites, otherwise 0. Individuals 0 and 1 are the parents, 2 and 3 their children. Each child receives one uniformly chosen chromosome from each parent, independently, intact over this block. There are no mutations, recombinations or copy count exceptions. For reporting, name the two transmitted to child 2 first within their respective parents. This naming induces no extra sequence prior.

## Graph input and measurement law

The driver reads whitespace-separated records to EOF. The first line is `n m`, followed by n lines of `f ref alt`, then m lines of the form

    sample split k   site alias substitution gap anchor bases   ...

The six fields starting at site repeat k times. Bounds are 3–16 sites, 1–240 molecules, 1–3 distinct sites per molecule in strictly increasing order with last minus first at most two. An omitted site gives no evidence. Templates have 4–128 bases. Frequencies are strictly between zero and one. All other probabilities are in [0,1]. Depth, sample, covered sites, error parameters and clipping specifications are observed design variables independent of the actual transmitted alleles given the panel. They may vary within a block. Only measurement noise and finite sampling obscure the true paths.

* A molecule belongs to its named individual. With probability split, each observed site independently selects either chromosome with equal probability. Otherwise a single fair chromosome choice applies to every observation of this molecule. Different molecules sample independently, with replacement.
* At each observed site the allele recorded by the instrument is flipped to the other branch with probability alias. This models misassignment, including unresolved repeat copies. The following operations apply to that recorded template in order.
* Anchor 0 retains all bases. Positive h retains [0,h), negative −h retains [length−h,length). The magnitude fits both branches. No padding applies. Bases outside this range carry no observation.
* With probability gap there is one single-base indel, equally likely insertion or deletion. Delete a uniform retained position, or insert a uniform DNA letter at a uniform boundary including both ends. Otherwise length is unchanged. Each resulting base, including any inserted base, independently changes to one of its three alternatives uniformly with probability substitution. These errors, including alias, are conditionally independent between observations even on the same molecule.

The graph driver inserts both templates and then every observed sequence for one site in input order. It computes each alignment to the graph so far, using the shipped global alignment implementation. Sequence labels 0 and 1 are templates. Label r+2 corresponds to noise[r]. All sequence labels preserve the complete inserted string. Alignment gaps are structural, carry no letter and must not be counted as observed bases. Paths may share nodes and edges. Graph alignment ties are resolved by the supplied implementation. No particular alignment interpretation is required for scoring.

## Required extension

Change only the suffix below `// BEGIN EXTENSION` in `src/graph.cpp`. Define both methods there. You may add helper code in that suffix. The verifier checks the original graph prefix, source dependencies, headers, main and build script byte for byte, then rebuilds the executable. An existing executable is overwritten. Use standard C++17 and the supplied code, with no other programs, file access, network, changes to driver behavior or alternative entry point.

* `Graph::Evidence(noise)` receives the populated site graph as its object. Return one finite nonnegative pair per observation in noise order, summing to one within 1e-7. Entries are relative support for true branches 0 and 1, respectively. The evidence scale is your choice. This is the only stage with access to sequences. Pass information across stages only in these pairs.
* `Graph::Resolve(freq,reads)` receives all frequencies and molecule records. In each Fragment, sites[j] and evidence[j] refer to the same measurement. Return a Calls object as specified below. The quality of the final predictions is scored against simulated chromosomes, with no target intermediate values.

## Output and hard invariants

The driver serializes one line per record. It writes four length-n binary strings A, B, C, D, two integer choices u,v, then all genotype triples and finally all cis probabilities. No extra output is allowed.

* Each path has one character per site, in site order, 0 for ref and 1 for alt. Parent 0 has (A,B), parent 1 has (C,D), child 2 has (A,C), child 3 has ((A,B)[u],(C,D)[v]) where u,v are each 0 or 1, constant throughout this block. This representation enforces diploidy and inheritance. If parental paths coincide either corresponding index is valid. Calls need not maximize the reported probabilities.
* genotype contains exactly 4n triples, sample-major then increasing site. Entries estimate probabilities for 0, 1 and 2 alternate copies in that order. Each triple sums to one within absolute 1e-6.
* cis contains exactly 4 times n(n−1)/2 scalars, sample-major, then all pairs i<j ordered lexicographically by (i,j). Each predicts the probability that **given both sites are heterozygous** the two alternate alleles are on the same chromosome. Report every pair regardless of hard calls. All probabilities must be finite and in [0,1], including unscored pairs.

Any equal-risk decisions are allowed with deterministic tie handling. The standard driver prints 12 significant digits. The grader evaluates the serialized numbers as binary64 with no further rounding, clipping, tolerance on score limits or tie preferences.

## Scoring

For each individual let x,y be its two true binary paths, p,q the two called paths, G[i]=x[i]+y[i] and H the count of positions at which two strings differ. Aggregate numerators and denominators separately across the specified set of blocks.

* GErr is the fraction of individual-sites with p[i]+q[i] different from G[i].
* GBrier is the mean over individual-sites of the **sum** over d=0,1,2 of (genotype[d] − 1{G[i]=d})² using the corresponding triple.
* Path is the sum over individuals of min(H(x,p)+H(y,q), H(x,q)+H(y,p)) divided by twice the total number of individual-sites. A swap is global within one individual and block.
* Cis is the mean of (cis − 1{x[i]=x[j]})² over all individual-pairs i<j with G[i]=G[j]=1. Every scored group contains such pairs.

All four losses must be at or below the pooled limits and also at or below every corresponding group limit. Groups are disjoint hidden acquisition regimes of equal block count. Group IDs are for scoring only. Pooling uses all observations directly. Reward is 1 for satisfying all checks, 0 otherwise.

| Group | GErr | GBrier | Path | Cis |
|---|---:|---:|---:|---:|
| Pooled | 0.1700 | 0.2340 | 0.1140 | 0.1120 |
| 1 | 0.1328 | 0.1883 | 0.0848 | 0.0729 |
| 2 | 0.1421 | 0.1984 | 0.0933 | 0.0816 |
| 3 | 0.1527 | 0.2119 | 0.0984 | 0.0789 |
| 4 | 0.1368 | 0.1919 | 0.0933 | 0.1015 |
| 5 | 0.2383 | 0.3218 | 0.1615 | 0.1621 |
| 6 | 0.1160 | 0.1634 | 0.0771 | 0.0721 |
| 7 | 0.2420 | 0.3273 | 0.1673 | 0.1697 |
| 8 | 0.1481 | 0.2054 | 0.0988 | 0.0931 |
| 9 | 0.1191 | 0.1704 | 0.0764 | 0.0947 |
| 10 | 0.2271 | 0.3048 | 0.1548 | 0.1481 |
| 11 | 0.2116 | 0.2893 | 0.1420 | 0.1356 |
| 12 | 0.1892 | 0.2606 | 0.1281 | 0.1342 |

## Execution

The hidden invocation covers 9,600 blocks. The verifier runs the build once with an 80 s timeout and runs one caller process with a 470 s timeout, a 1,400 MiB address-space limit and 96 MiB output file limit. Total verifier budget is 600 s. The process must exit successfully. Use at most two CPU threads. No accelerator is available. The supplied smoke check tests only the interface.

