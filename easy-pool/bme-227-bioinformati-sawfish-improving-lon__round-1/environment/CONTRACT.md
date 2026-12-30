# Diploid structural variation in a nuclear family

## Unit of inference

One record is a separate autosomal block. It covers n ordered, nonoverlapping biallelic sites with reference and alternate DNA branches at each site. Known candidate alleles delimit the search space. No variant discovery outside this panel is scored. Intervening sequence is masked. There is no distance information beyond the supplied site order and measurements. All DNA is uppercase A,C,G,T oriented in increasing reference direction. Strings include local flanking sequence. Sequence offsets start at zero, intervals are half-open, lengths count bases. All indices start at zero. There is no temporal ordering of reads or streaming restriction within a block. Blocks are independent. Do not use other records, their order or any hidden files as evidence.

Four parental chromosome paths are independent. Within each path the true branch at site i is 1 with the supplied population frequency f[i], independently across sites, otherwise 0. Individuals 0 and 1 are the parents, 2 and 3 their children. Each child receives one uniformly chosen chromosome from each parent, independently, intact over this block. No mutation or recombination occurs. Each parent contributes exactly one chromosome to each child. For reporting, name the two transmitted to child 2 first within their respective parents. This naming induces no extra sequence prior.

## Two assays on the same chromosomes

The driver reads whitespace-separated records to EOF. Each starts with `n m` for 3–16 sites and 1–240 molecules. The next n rows describe successive intervals. Each has six fields followed by four groups of four fields in sample order 0 through 3.

    f ref alt change retention leakage   exposure flip count0 count1   ...

The final m rows each describe one sequenced molecule. After the first five fields, the six fields beginning at site repeat k times.

    sample split tag tag_error k   site alias substitution gap anchor bases   ...

Templates have 4–128 bases. They describe local breakpoint signatures, not the entire affected interval. Their lengths need not reflect the direction of copy change. The n frequencies f lie strictly between zero and one. Each molecule visits k = 1, 2 or 3 distinct sites in strictly increasing order with last minus first at most two. An omitted site has no measurement on this molecule. All probabilities below are in [0,1]. Treat the panel, assay parameters, number of molecules, sample assignments, site lists and clipping specifications as fixed design variables independent of the family draws given f. Neither the counts nor the observed tags are design variables.

### Chromosome labels and copy counts

Within each sample, number its two chromosomes 0 and 1 as ordered in the inheritance definition below. Write X(s,h,i) for the branch bit on chromosome h at site i. The copy count on that chromosome in the affected interval is

    C(s,h,i) = 1 + change[i] * X(s,h,i)

where change is −1 for deletion or +1 for duplication. Each chromosome still has one junction signature even with zero interval copies. Copy number is determined by the inherited paths. There is no separate copy state in a child.

Each sample has its own local haplotype labeling from a shared phase scaffold used by both assays. Its unobserved orientation Z(s,0) is a fair bit. At each subsequent site i, Z(s,i) equals Z(s,i−1) XOR a fresh bit with probability flip(s,i) of being 1. All initial orientations and switch draws are mutually independent and independent of the chromosomes. The first flip field is zero and ignored. Flip is in [0,0.5]. At 0.5 the old label carries no information about the new one. A label switch never changes the underlying inherited paths.

A local bin b in {0,1} refers to chromosome h = b XOR Z(s,i). Given the chromosomes and orientations, depth counts are independent Poisson draws across sites, bins and samples. The mean for count b is

    0.15 + exposure(s,i) * ((1 − leakage[i]) * C(s,h,i)
                             + leakage[i] * C(s,1−h,i))

Leakage is in [0,0.5] and exposure in [0,8]. Zero exposure leaves only background. Counts are nonnegative integers. The two bins partition the expected signal before background.

### Sequenced molecules

Molecules are independent given the family and orientations and are conditionally independent of the depth counts. Sampling is with replacement. The following law is conditional on the molecule's sample s and listed sites.

* For a set S of observed sites, the relative capture weight W(h,S) is the product of retention[i] over i in S where X(s,h,i)=1. The empty product is 1. Retention is a positive ratio in [0.03,2]. A chromosome drawn for S has probability W(h,S)/(W(0,S)+W(1,S)) of being h.
* With probability split, each listed site i independently draws its own chromosome for the singleton set {i}. Otherwise draw one chromosome for the full listed set and use it for every site. Split is already the probability among sequenced molecules.
* Let j be the last listed site and h the chromosome actually drawn there. The reported binary tag equals h XOR Z(s,j) XOR E, where E is an independent bit equal to 1 with probability tag_error in [0,0.5]. This applies to split molecules too. Tags refer to physical origin before any branch misassignment.
* At each observed site the allele recorded by the instrument is flipped to the other branch with probability alias. This models misassignment, including unresolved repeat copies. The following operations apply to that recorded template in order.
* Anchor 0 retains all bases. Positive h retains [0,h), negative −h retains [length−h,length). A nonzero magnitude is at least two and fits both branches. No padding applies. Bases outside this range carry no observation.
* With probability gap there is one single-base indel, equally likely insertion or deletion. Delete a uniform retained position, or insert a uniform DNA letter at a uniform boundary including both ends. Otherwise length is unchanged. Each resulting base, including any inserted base, independently changes to one of its three alternatives uniformly with probability substitution. These errors, including alias, are conditionally independent between observations even on the same molecule.

The graph driver inserts both templates and then every observed sequence for one site in input order. It computes each alignment to the graph so far, using the shipped global alignment implementation. Sequence labels 0 and 1 are templates. Label r+2 corresponds to noise[r]. All sequence labels preserve the complete inserted string. Alignment gaps are structural, carry no letter and must not be counted as observed bases. Paths may share nodes and edges. Graph alignment ties are resolved by the supplied implementation. No particular alignment interpretation is required for scoring.

## Required extension

Change only the suffix below `// BEGIN EXTENSION` in `src/graph.cpp`. Define both methods there. You may add helper code in that suffix. The verifier checks the original graph prefix through the marker line, source dependencies, headers, main and build script byte for byte. These must be regular files. Only these sources and the modified graph file enter a clean build. An existing executable is ignored. Use standard C++17 and the supplied code, with no other programs, file access, network, changes to driver behavior or alternative entry point.

* `Graph::Evidence(noise)` receives the populated site graph as its object. Return one finite nonnegative pair per observation in noise order, summing to one with absolute error strictly less than 1e-7. Entries are relative support for true branches 0 and 1, respectively. Only their relative support is used. This is the only stage with access to sequences. Pass information across stages only in these pairs.
* `Graph::Resolve(freq,reads)` receives all frequencies and molecule records. The interval data for all n sites are in reads.front().panel in site order. Each interval contains its change, retention, leakage and four sample records. All other panel vectors are empty. In each Fragment, sites[j] and evidence[j] refer to the same measurement. Return a Calls object as specified below. The quality of the final predictions is scored against simulated chromosomes, with no target intermediate values.

## Output and hard invariants

The driver serializes one line per record. It writes four length-n binary strings A, B, C, D, two integer choices u,v, then all genotype triples and finally all cis probabilities. No extra output is allowed.

* Each path has one character per site, in site order, 0 for ref and 1 for alt. Parent 0 has (A,B), parent 1 has (C,D), child 2 has (A,C), child 3 has ((A,B)[u],(C,D)[v]) where u,v are each 0 or 1, constant throughout this block. This representation enforces diploidy and inheritance. If parental paths coincide either corresponding index is valid. Calls need not maximize the reported probabilities.
* genotype contains exactly 4n triples, sample-major then increasing site. Entries estimate probabilities for 0, 1 and 2 chromosomes carrying the alternate branch in that order, regardless of interval copy count. Each triple sums to one within absolute 1e-6.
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
| Pooled | 0.10620 | 0.15050 | 0.06165 | 0.03920 |
| 1 | 0.11950 | 0.16900 | 0.06880 | 0.04255 |
| 2 | 0.09230 | 0.13220 | 0.05510 | 0.03960 |
| 3 | 0.11240 | 0.15860 | 0.06260 | 0.03045 |
| 4 | 0.10700 | 0.15200 | 0.06390 | 0.04625 |

## Execution

The verifier runs the build once with an 80 s timeout. It runs 24 additional valid boundary blocks twice with a 60 s timeout per invocation. These require valid output and byte-identical replay. They do not enter the loss calculation. The scored invocation passes 16,000 blocks (4,000 per group) to one caller process with a 470 s timeout. Each invocation has a 1,400 MiB address-space limit and a 96 MiB output file limit. The caller runs in a separate directory with only the executable. It must exit successfully and emit exactly one line per block. Total verifier budget is 600 s. Use at most two CPU threads. No accelerator is available. The supplied smoke check tests only the interface.
