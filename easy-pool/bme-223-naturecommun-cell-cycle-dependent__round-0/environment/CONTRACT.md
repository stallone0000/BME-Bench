# Paired daughter assay

## Submission

Implement `Probabilities infer(const Genome& g)` in `genome.cpp` in C++17, including `path.hpp`. The return type is a vector of vectors of doubles. Keep `main.cpp` and `path.hpp` byte-identical. The grader copies only these three regular files (each at most 1 MiB) to a clean directory and builds with `g++ -O3 -std=c++17 main.cpp genome.cpp -o evaluate`. Use the standard library and the supplied in-memory graph. No external files, process launches, network, accelerator, driver replacement, or extra stdout. Use deterministic results. The child address space limit is 2 GiB, file size limit 64 MiB and the entire verification including generation and build has 600 seconds on two CPUs. There is no speed score.

Each call is an independent observed division. All its measurements are available together. There is no across-call state or time series. All indices except chromosome IDs and genomic positions are zero-based. Genomic positions are integer base pairs on the reference, one-based and inclusive on both ends. No padding, interpolation, periodic extension or rounding of overlaps applies.

## Input and graph

For local testing the first input line is the number of calls. Each call has five counts C N J K W and the following blocks in order. A record occupies one line in the supplied whitespace-delimited driver.

* C `chromosomes` records contain `id length first last flip`. IDs are distinct autosomes 1–22. The centromere spans [first,last]. The telomeric ends are 1 and length.
* N `intervals` records contain `chr hap lo hi`. On each chromosome the intervals exactly partition each homolog (hap 0 and 1) from 1 through length. Node 2i is the low end of interval i, node 2i+1 the high end. An interval edge has ID i. No centromere is split.
* J junctions contain two node IDs each, unordered. A node has at most one junction and telomeric nodes have none. Junction edges follow interval edges. A junction between the ends of a single interval is possible.
* K `sites` records contain `interval after weight`. This marks the gap between reference bases after and after+1 strictly inside that interval, independent of traversal direction. Weights are positive relative masses. Sites have no duplicates.
* W `windows` records contain `chr lo hi total contrast st sc`. These include two observed real values and their positive standard deviations in copy units.

The driver has already decomposed the G1 genome into `g.paths`. Its ordering is authoritative. The walk starts at a free telomeric node when present, otherwise a free node, otherwise any node of a circle. Within each pass the lowest remaining eligible node wins. Walks start with an interval and alternate with junctions. Consecutive pairs of `p.nodes` are the directed intervals, even for circles (no repeated start). `p.edges` includes the closing junction when `p.is_circle`. Use `g.bp[node].path_ID` for membership. The walk may switch chromosomes, switch homologs and reverse direction. `p.n_centromere` counts entire centromeres, `p.type` encodes free telomeres at the start and end of the walk. Other legacy fields such as sibling and repair flags do not encode observations.

## Latent outcomes and row order

Return one row per path in vector order followed by one row per chromosome in input order. Each row is a marginal probability vector conditional on all observations. Every entry must be finite in [0,1] and the row sum within 1e-7 of one. There is no rounding or tie rule for discrete decisions because no hard call is requested. The three path classes below exhaust the domain. Their priors and the phase variables are mutually independent before measurements. There is one replication and one segregation, with no selection, whole-genome doubling, secondary fragmentation or additional repair.

At each reference base on each homolog the parent has one copy. Write x for daughter A's copy count minus one. Daughter B has one minus x copies. Thus the only allowed local outcomes are x in {-1,0,+1}. Each path outcome fixes its entire profile, including segments on different chromosomes. The same row must represent the outcome everywhere on that path. The grader derives all dosage predictions from these rows.

* A **bridge** has one centromere, one telomere and a free broken end. After replication the two sisters are fused at that end. A single rupture between centromeres leaves one centromere in each daughter. There are k candidate sites belonging to this path, all distal to the centromere toward the broken end. Site probability is proportional to its weight within this path. For each site in original input order provide two entries, first for A losing the distal portion, then for A gaining it. Both directions are equally likely a priori. Up to the cut from the telomere, x is zero. From the gap toward the free end, x is respectively -1 or +1 throughout. For a decreasing interval this distal portion includes base after and extends to lo. For increasing traversal it starts at after+1 and extends to hi. All subsequent intervals are entirely distal.
* A **linear acentric** has no centromere and zero or one telomere. Fusion of the replicated copies at every broken end creates one inseparable product, even if it becomes circular. The two equiprobable entries are x=-1 and x=+1 throughout.
* A **G1 circle** has no centromere. Its two copies segregate independently with equal probability to either daughter. The three entries are x=-1,0,+1 throughout, with prior probabilities 1/4,1/2,1/4. No acentric path has rupture sites.
* Each chromosome has one assay phase variable. Its two entries are normal and flipped. The probability of flipped is `flip`. This applies to the reference chromosome of the window, irrespective of derivative membership.

## Assay

Let u and v denote the arithmetic means of x over all bases in a window on haplotypes 0 and 1 respectively. Partial intervals count in exact proportion to covered bases divided by window length. The paired total is measured as half the difference between the daughters' total copy counts, with mean u+v. The contrast mean is u-v in normal phase and v-u in flipped phase. Total and contrast have independent additive zero-mean Gaussian errors with standard deviations st and sc. Errors are independent across windows conditional on outcomes, including for overlapping windows. Missing coverage adds no observation. Values are neither clipped nor standardized further. Coordinates, weights, phase priors and window layout are fixed covariates, with no extra selection on outcomes.

## Domain and scoring

There are 12 hidden panels of 480 independent calls each, one invocation of the executable per panel. Each call has 1–10 chromosomes of at most 250 million bp, 2–200 intervals, 0–N junctions, 1–4 sites per bridge, at most 80 sites overall and 1–200 windows. Weights lie in [0.1,2], flip in [0.1,0.5], st and sc in [0.05,10]. Each scored call contains all three path classes. The example is for interface checks only.

For each probability row with true index t its loss is the sum over all entries j of (p[j] − 1[j=t])², without division by row length. Average row losses separately within each of the first four groups below per call. For dosage, the prediction for each window and homolog is the mean deviation under the submitted path probabilities, using the same base weighting as the assay. Its target is the realized noise-free homolog deviation in daughter A, before assay phase. Average squared prediction error over all 2W values per call. Average each of the five call scores equally within each panel and then average panels equally for pooled scores.

| Loss | Pooled maximum | Maximum for every panel |
|---|---:|---:|
| Bridge site and direction | 0.279 | 0.346 |
| Linear acentric | 0.0355 | 0.0508 |
| G1 circle | 0.0765 | 0.112 |
| Phase | 0.032 | 0.0535 |
| Homolog dosage | 0.0343 | 0.049 |

All ceilings are inclusive, without numerical slack. All rows and all ceilings must pass for reward 1. Any violation, malformed or extra output, failed build or run earns 0. The driver emits each row as a separate line with 15 significant digits.
