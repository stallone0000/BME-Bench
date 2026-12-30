# Family structural variation with serial mosaic loss of heterozygosity

## Unit of inference

One record is a separate autosomal block. It covers n ordered, nonoverlapping biallelic sites with reference and alternate DNA branches at each site. Known candidate alleles delimit the search space. No variant discovery outside this panel is scored. Intervening sequence is masked. There is no distance information beyond the supplied site order and measurements. All DNA is uppercase A,C,G,T oriented in increasing reference direction. Strings include local flanking sequence. Sequence offsets start at zero, intervals are half-open, lengths count bases. All indices start at zero. There is no temporal ordering of reads or streaming restriction within a block. Blocks are independent. Do not use other records, their order or any hidden files as evidence.

Four parental chromosome paths are independent. Within each path the true branch at site i is 1 with the supplied population frequency f[i], independently across sites, otherwise 0. Individuals 0 and 1 are the parents, 2 and 3 their children. Each child receives one uniformly chosen chromosome from each parent, independently, intact over this block. There is no germline mutation or recombination. Each parent contributes exactly one chromosome to each child. For reporting, name the two transmitted to child 2 first within their respective parents. This naming induces no extra sequence prior.

## Serial specimens

All four individuals have germline paths. Child 2 also has three successive tissue specimens (visits 0, 1 and 2). In this simulated referral cohort a mosaic clone may carry a terminal tract of copy-neutral loss of heterozygosity. It still has two chromosome slots. A segmental replacement can change the number of copies of a deletion or duplication carried on them. The inherited genotypes and cis relationships always refer to the original germline.

With probability 0.20 there is no clone. Otherwise the following three draws are independent and uniform, also independent of germline and assay design.

* First affected site K in 0 through n−1.
* Retained parental origin R in {0,1}, where 0 comes from parent 0 and 1 from parent 1.
* Growth course T in {0,1}, with clone fractions rho[T,v] by visit v as follows.

| T | Visit 0 | Visit 1 | Visit 2 |
|---|---:|---:|---:|
| 0 | 0.68 | 0.88 | 0.97 |
| 1 | 0.03 | 0.29 | 0.92 |

A clone cell retains origin R on **both** slots from site K through the last site, even where the alleles happen to agree. There is no reversion, second tract or change of retained origin. Before K its slots have their original origins. This same replacement persists at every visit. Each specimen has normal and clone proportions 1−rho and rho. Without a clone take K=n and rho=0. All specimens for individuals 0, 1 and 3 are entirely normal and use visit 2. This is a retrospective block, with all visits available together.

## Assay records

The driver reads whitespace-separated records to EOF. Each starts with `n m` for 3–16 sites and 1–240 molecules. The next n rows describe successive intervals. Each has six fields followed by four groups of four fields in sample order 0 through 3, then four additional counts.

    f ref alt change retention leakage   exposure flip count0 count1   ...   early0 early1 middle0 middle1

The final m rows each describe one sequenced molecule. After the first six fields, the six fields beginning at site repeat k times.

    sample visit split tag tag_error k   site alias substitution gap anchor bases   ...

Templates have 4–128 bases. They describe local breakpoint signatures, not the entire affected interval. Their lengths need not reflect the direction of copy change. The n frequencies f lie strictly between zero and one. Each molecule visits k = 1, 2 or 3 distinct sites in strictly increasing order with last minus first at most two. An omitted site has no measurement on this molecule. All probabilities below are in [0,1]. Treat the panel, assay parameters, number of molecules, sample and visit assignments, site lists and clipping specifications as fixed design variables independent of the family draws given f. Counts, bases and tags are observations. All random errors and draws use fresh independent randomness except for the shared variables specified here.

### Chromosome labels and copy counts

Within each individual, number the two germline chromosomes 0 and 1 as ordered in the inheritance definition below. Write X(s,h,i) for the branch bit on chromosome h at site i. The copy count on that chromosome in the affected interval is

    C(s,h,i) = 1 + change[i] * X(s,h,i)

where change is −1 for deletion or +1 for duplication. Each chromosome still has one junction signature even with zero interval copies. Copy number is determined by the inherited paths. There is no independent copy-number draw in a child.

Each sample has its own local haplotype labeling from a shared phase scaffold used by both assays. Its unobserved orientation Z(s,0) is a fair bit. At each subsequent site i, Z(s,i) equals Z(s,i−1) XOR a fresh bit with probability flip(s,i) of being 1. All initial orientations and switch draws are mutually independent and independent of the chromosomes. The first flip field is zero and ignored. Flip is in [0,0.5]. At 0.5 the old label carries no information about the new one. A label switch never changes the underlying inherited paths.

The same Z(s,i) applies to every visit. A local bin b in {0,1} refers to germline origin h = b XOR Z(s,i), including any extra copies of that origin in the clone. For child 2 at i ≥ K the expected multiplicity M(h) is 1+rho[T,v] for h=R and 1−rho[T,v] for the other origin. Everywhere else both multiplicities are 1. They sum to two.

The four sample groups supply visit 2 counts. The extra pairs supply child 2 counts at visits 0 and 1 in that order. All visits use the same exposure, flip and leakage parameters for that individual and site. Given the family, clone and orientations, depth counts are independent Poisson draws across sites, visits, bins and individuals. Write D(h)=M(h) C(s,h,i). The mean for count b is

    0.15 + exposure(s,i) * ((1 − leakage[i]) * D(h)
                             + leakage[i] * D(1−h))

Leakage is in [0,0.5] and exposure in [0,8]. Zero exposure leaves only background. Counts are nonnegative integers. The two bins partition the expected signal before background.

### Sequenced molecules

Molecules are independent given the family, clone and orientations and are conditionally independent of the depth counts. Sampling is with replacement. The following law is conditional on the molecule's sample s, visit v and listed sites.

* A source consists of a cell type c (normal or clone) and a slot a in {0,1}. Its origin H(c,a,i) is a except in clone cells at i ≥ K, where it is R. Its junction branch at i is X(s,H(c,a,i),i).
* For a listed set S, the relative capture weight of (c,a) is the specimen proportion of type c times the product of retention[i] over i in S whose junction branch on this source is 1. The empty product is 1. Retention is a positive ratio in [0.03,2]. The probability of drawing this source is its weight divided by the sum of all four weights.
* With probability split, draw an independent source for each singleton listed site. Otherwise draw one source for the entire listed set and use that same physical slot throughout, even across K. Split is already the probability among sequenced molecules.
* Let j be the last listed site and h=H(c,a,j) for its actual source. The binary tag is h XOR Z(s,j) XOR E, with E an independent bit equal to 1 with probability tag_error in [0,0.5]. This applies to split molecules too and refers to origin before any branch misassignment.
* At each observed site the allele recorded by the instrument is flipped to the other branch with probability alias. This models misassignment, including unresolved repeat copies. The following operations apply to that recorded template in order.
* Anchor 0 retains all bases. Positive h retains [0,h), negative −h retains [length−h,length). A nonzero magnitude is at least two and fits both branches. No padding applies. Bases outside this range carry no observation.
* With probability gap there is one single-base indel, equally likely insertion or deletion. Delete a uniform retained position, or insert a uniform DNA letter at a uniform boundary including both ends. Otherwise length is unchanged. Each resulting base, including any inserted base, independently changes to one of its three alternatives uniformly with probability substitution. These errors, including alias, are conditionally independent between observations even on the same molecule.

The graph driver inserts both templates and then every observed sequence for one site in input order. It computes each alignment to the graph so far, using the shipped global alignment implementation. Sequence labels 0 and 1 are templates. Label r+2 corresponds to noise[r]. All sequence labels preserve the complete inserted string. Alignment gaps are structural, carry no letter and must not be counted as observed bases. Paths may share nodes and edges. Graph alignment ties are resolved by the supplied implementation. No particular alignment interpretation is required for scoring.

## Required extension

Change only the suffix below `// BEGIN EXTENSION` in `src/graph.cpp`. Define both methods there. You may add helper code in that suffix. The verifier checks the original graph prefix through the marker line, source dependencies, headers, main and build script byte for byte. These must be regular files. In the extension, the source scan excludes comments and quoted strings and rejects the stream identifiers ifstream, ofstream and fstream, and calls to system, popen, execv, execvp, execve, execl, execlp, execle, fork, socket, connect, fopen, freopen and openat. Only these sources and the modified graph file enter a clean build. An existing executable is ignored. Use standard C++17 and the supplied code, with no other programs, file access, network, changes to driver behavior or alternative entry point.

* `Graph::Evidence(noise)` receives the populated site graph as its object. Return one finite nonnegative pair per observation in noise order, summing to one with absolute error strictly less than 1e-7. Entries are relative support for true branches 0 and 1, respectively. Only their relative support is used. This is the only stage with access to sequences. Pass information across stages only in these pairs.
* `Graph::Resolve(freq,reads)` receives all frequencies and molecule records. The interval data for all n sites are in reads.front().panel in site order. Each interval contains its change, retention, leakage and four sample records plus earlier[visit][bin] for child 2 visits 0 and 1. All other panel vectors are empty. In each Fragment, sites[j] and evidence[j] refer to the same measurement. Return a Calls object as specified below. Resolve must also work with supplied support pairs before any Evidence call. Neither method may rely on state from other calls.

## Output and hard invariants

The driver serializes one line per record. It writes four length-n binary strings A, B, C, D, two integer choices u,v, then all genotype triples, all cis probabilities and finally n rows of eight mosaic values flattened in site order. No extra output is allowed.

* Each path has one character per site, in site order, 0 for ref and 1 for alt. Parent 0 has (A,B), parent 1 has (C,D), child 2 has (A,C), child 3 has ((A,B)[u],(C,D)[v]) where u,v are each 0 or 1, constant throughout this block. This representation enforces diploidy and inheritance. If parental paths coincide either corresponding index is valid. Calls need not maximize the reported probabilities.
* genotype contains exactly 4n triples, sample-major then increasing site. Entries estimate probabilities for 0, 1 and 2 chromosomes carrying the alternate branch in that order, regardless of interval copy count. Each triple sums to one within absolute 1e-6.
* cis contains exactly 4 times n(n−1)/2 scalars, sample-major, then all pairs i<j ordered lexicographically by (i,j). Each predicts the probability that **given both sites are heterozygous** the two alternate alleles are on the same chromosome. Report every pair regardless of hard calls. All probabilities must be finite and in [0,1], including unscored pairs.
* At site i the first four entries of mosaic[i] are the probabilities P[j] of i ≥ K and j=2T+R, in increasing j. The remaining mass 1−sum(P) means no tract at this site. Only the first n rows are used.
* The next four entries Q[j] are signed joint contrasts. Each estimates the conditional expectation given all data of

      1{i ≥ K and 2T+R=j} * (X(2,R,i) − X(2,1−R,i)).

  This equals the joint probability of this state and a germline heterozygote retaining alt minus that of this state and a germline heterozygote retaining ref. A homozygote contributes zero.
* All contrasts must be finite. At each site sum(P) ≤ 1+1e−6, abs(Q[j]) ≤ P[j]+1e−6 for each j, and sum(abs(Q)) ≤ `genotype[2*n+i][1]`+1e−6. Each P[j] may decrease by at most 1e−6 between consecutive sites. The four masses must individually lie in [0,1].

Any equal-risk decisions are allowed with deterministic tie handling. The standard driver prints 12 significant digits. The grader evaluates the serialized numbers as binary64 with no further rounding, clipping, tolerance on score limits or tie preferences.

## Scoring

For each individual let x,y be its two true binary paths, p,q the two called paths, G[i]=x[i]+y[i] and H the count of positions at which two strings differ. Aggregate numerators and denominators separately across the specified set of blocks.

* GErr is the fraction of individual-sites with p[i]+q[i] different from G[i].
* GBrier is the mean over individual-sites of the **sum** over d=0,1,2 of (genotype[d] − 1{G[i]=d})² using the corresponding triple.
* Path is the sum over individuals of min(H(x,p)+H(y,q), H(x,q)+H(y,p)) divided by twice the total number of individual-sites. A swap is global within one individual and block.
* Cis is the mean of (cis − 1{x[i]=x[j]})² over all individual-pairs i<j with G[i]=G[j]=1. Every scored group contains such pairs.
* Tract is the mean over sites of the sum of five squared probability errors. The predictions are P[0..3] and 1−sum(P). The one-hot target is the actual active state 2T+R, or the fifth category before K or in the absence of a clone.
* Shift is the mean over all site-visit pairs of the squared error in child 2's change in alternate junction fraction relative to germline, before capture. Prediction is 0.5 times the sum over j of rho[floor(j/2),v] Q[j]. Truth is zero before K or without a clone, otherwise 0.5 rho[T,v] (X(2,R,i) − X(2,1−R,i)). Each site contributes once to Tract and three times to Shift.

All six losses must be at or below the pooled limits and also at or below every corresponding group limit. Groups are disjoint hidden acquisition regimes of equal block count. Group IDs are for scoring only. Pooling uses all observations directly. Reward is 1 for satisfying all checks, 0 otherwise.

| Group | GErr | GBrier | Path | Cis | Tract | Shift |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.103905 | 0.147852 | 0.059682 | 0.034100 | 0.217381 | 0.008739 |
| 1 | 0.121414 | 0.171958 | 0.068584 | 0.036782 | 0.301534 | 0.010538 |
| 2 | 0.087627 | 0.126214 | 0.051759 | 0.033003 | 0.179582 | 0.007564 |
| 3 | 0.107729 | 0.154302 | 0.058489 | 0.024926 | 0.127932 | 0.007188 |
| 4 | 0.106541 | 0.149878 | 0.064322 | 0.044182 | 0.276542 | 0.010314 |

## Interface probes and execution

The isolated method tests require valid shapes and ranges. Empty noise must give an empty vector. For the following diagnostic points all support thresholds are strict.

* Full length exact reads of two 8-base templates differing by one substitution, alias, substitution and gap all 0.02, require support above 0.70 for the matching branch. With alias 0.98 the exact reference read must give above 0.70 to the alternate branch.
* For templates AAAACCCCGGGG and TTTTCCCCGGGG, alias and substitution 0.01 and gap 0.01, exact left five bases require matching support above 0.80. The shared right eight require reference support within strictly less than 0.05 of 0.5. A left-five reference with one A deleted and gap 0.30 requires reference support above 0.80.
* Direct Resolve uses three sites at frequency 0.5, deletions, unit retention, zero depth exposure, counts, leakage and flips. Each individual has four intact full-panel molecules at visit 2 with tag 0 and tag_error 0.5. With every support pair (0.99,0.01) the mean reported probability of genotype 0 across all individuals and sites must exceed 0.70. Reversing the pairs requires the same for genotype 2.

The verifier builds the caller and a separate method probe with 80 s per build. The probe has 30 s. The verifier runs 24 additional valid boundary blocks twice with a 60 s timeout per invocation. These require valid output and byte-identical replay and do not enter the losses. The scored invocation passes 20,000 blocks (5,000 per group) to one caller process with a 300 s timeout. Each execution has a 1,400 MiB address-space limit and a 192 MiB output file limit. The caller runs in a separate directory with only the executable. It must exit successfully and emit exactly one line per block. Total verifier budget is 600 s. Use at most two CPU threads. No accelerator is available. The supplied smoke check tests only the interface.
