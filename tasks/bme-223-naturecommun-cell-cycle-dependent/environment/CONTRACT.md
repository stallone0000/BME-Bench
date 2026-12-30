# Three-division lineage assay with pooled marker counts

## Submission

Implement `Probabilities infer(const Genome& g)` in `genome.cpp` in C++17, including `path.hpp`. The return type is a vector of vectors of doubles. Keep `main.cpp` and `path.hpp` byte-identical. The grader copies only these three regular files (each at most 1 MiB) to a clean directory and builds with `g++ -O3 -std=c++17 main.cpp genome.cpp -o evaluate`. Use the standard library and the supplied in-memory graph. No external files, process launches, network, accelerator, driver replacement, or extra stdout. Use deterministic results. The child address space limit is 2 GiB, file size limit 256 MiB and the entire verification including generation and build has 600 seconds on two CPUs. The candidate build has a 120 second wall limit. There is no speed score.

Each call is an independent three-division lineage. All its measurements are available together. There is no across-call state. Array indices are zero-based. Division numbers are 1 to 3. Genomic positions are integer base pairs on the reference, one-based and inclusive on both ends. No padding, interpolation, periodic extension or rounding of overlaps applies.

## Input and graph

For local testing the first input line is the number of calls. Each call has five counts C N J K W and the following blocks in order. All fields are whitespace-delimited.

* C `chromosomes` records contain `id length first last flip`. IDs are distinct autosomes 1–22. The centromere spans [first,last]. The telomeric ends are 1 and length.
* N `intervals` records contain `chr hap lo hi`. On each chromosome the intervals exactly partition each homolog (hap 0 and 1) from 1 through length. Node 2i is the low end of interval i, node 2i+1 the high end. An interval edge has ID i. No centromere is split.
* J junctions contain two node IDs each, unordered. A node has at most one junction and telomeric nodes have none. Junction edges follow interval edges. A junction between the ends of a single interval is possible.
* K `sites` records contain `interval after weight`. This marks the gap between reference bases after and after+1 strictly inside that interval, independent of traversal direction. Weights are positive relative masses. Sites have no duplicates.
* W `windows` records contain `chr lo hi total contrast st sc`. These include two observed real values and their positive standard deviations in the corresponding observation units.
* One record contains `q2 q3 phase_switch swap_prior`. The first two are integer percentages. The last two are probabilities.
* W pairs of late records follow, in window order. Each pair contains `total contrast st sc` for slot 0 then the same fields for slot 1. The driver sets the coordinates of `g.late[i][j]` equal to those of `g.windows[i]`.
* A count M followed by M records in `g.pools`. Each record contains nine integers `i0 x0 i1 x1 i2 x2 early slot0 slot1`. The three pairs are probes with interval index i and reference base x within that interval, on its specified homolog. The last three fields are exact pooled counts. Each pool covers three distinct paths. Each probe on a bridge lies on the original arm. A path can occur in two pools, with a distinct probe in each. No probe is reused.

The driver has already decomposed the G1 genome into `g.paths`. Its ordering is authoritative. The walk starts at a free telomeric node when present, otherwise a free node, otherwise any node of a circle. Within each pass the lowest remaining eligible node wins. Walks start with an interval and alternate with junctions. Consecutive pairs of `p.nodes` are the directed intervals, even for circles (no repeated start). `p.edges` includes the closing junction when `p.is_circle`. `g.bp[node].path_ID` gives membership. The walk may switch chromosomes, switch homologs and reverse direction. `p.n_centromere` counts entire centromeres, `p.type` encodes free telomeres at the start and end of the walk. Other legacy fields such as sibling and repair flags do not encode observations.

## Lineage and conservation

The starting genome is the repaired G1 parent. At division t in {1,2,3}, the parent replicates once and yields a retained daughter A_t and a side daughter B_t. Only A_t continues to the next division. At each reference base on each homolog let D_t denote its copy count in A_t, with D_0 = 1. The count in B_t is exactly 2 D_(t-1) − D_t. All counts are nonnegative integers. All repeated occurrences count, regardless of orientation. A lost base stays absent from the retained lineage. There is no new damage, repair, selection, whole-genome doubling or secondary fragmentation beyond the events specified below.

Each original path has one history shared across all its intervals. Conditional on supplied covariates, path histories, chromosome phase pairs and a single library order are mutually independent before observations. The three path classes below exhaust the domain. Return one marginal distribution over **complete histories** per path in `g.paths` order, then one marginal over phase pairs per chromosome in input order, all conditional on the entire assay. No separate order or dosage output is requested.

### Bridge

A bridge has one telomere at the walk start, one centromere and one broken end. The prefix through the entire centromere is inherited once by each daughter each cycle. The arm R is everything beyond that prefix toward the broken end. Its first base in the centromeric interval is last+1 in increasing traversal or first−1 in decreasing traversal if present. The arm continues through all subsequent intervals.

In each cycle before healing the two copies fuse at the broken end. If the current arm has L bases and the rupture is at offset b from the proximal end, write R = U V with |U| = b. One daughter inherits arm U and the other inherits R followed by reverse(V), with every occurrence in V traversed backwards. Bit 0 means A_t receives U, bit 1 means A_t receives the longer product. Bits are independent fair draws. The inherited arm in A_t becomes the entire arm for the next cycle. An empty arm stays empty. Histories with indistinguishable products retain separate bit labels.

* At division 1, the site is drawn among this path's k sites with probability weight divided by their weight sum. All lie on the arm or its proximal boundary. The offset b counts arm bases through base `after` for increasing traversal, or through base `after+1` for decreasing traversal, including all preceding arm intervals.
* At divisions 2 and 3 the nominal offset is r = floor(L q_t / 100) using the **current** arm length and q2 or q3. Among existing fold junctions j with |j−r| ≤ floor(L/4), rupture at the closest to r, breaking a tie toward the smaller offset. In the absence of such a junction use b = r. Cuts at ordinary junctions or at the proximal boundary are allowed.
* The initial arm has no fold junctions, even at inverted G1 joins. A fold junction is an internal gap indexed by the number of arm bases before it. On the short product the surviving folds are precisely the old j < b. On the long product all old j survive in R, each j > b also has a mirrored copy at 2L−j, and a new fold occurs at L if b < L. No other gaps count as folds. The new fold is ineligible for the rupture that creates it.
* Rupture at an existing fold heals the retained broken end **after** the usual short or long product is formed. Once healed, the derivative stays stable. At any remaining division each daughter inherits a copy of that entire derivative without fusion or rupture. The corresponding fair bit is still drawn and labelled. Healing changes no genomic coordinates or counts at the division of rupture. These rules define an idealized model.

Return 8k entries. With i the zero-based site rank among this path's sites in original input order, index 8i + 4 bit1 + 2 bit2 + bit3 labels the history.

### Acentric paths

A linear acentric has no centromere and zero or one telomere. In the first replication its sisters fuse at all broken ends into one inseparable product containing two copies of the path. It goes to A_1 or B_1 with equal probability. In subsequent cycles the intact products replicate and segregate independently as two-copy units, including when fusion closed a circle. In contrast, a G1 circle has no centromere and replicates and segregates in single-copy units from the first cycle onward.

Let u be 2 for an originally linear acentric and 1 for a G1 circle. For every base on this path D_t = n_t. With n_0 = 1, the conditional law of n_t/u is Binomial(2 n_(t-1)/u, 1/2) in every division. Each trial is independent. Return all possible (n_1,n_2,n_3) triples in increasing lexicographic order, including zero descendants of extinct products. There are 10 entries for a linear acentric and 35 for a G1 circle.

## Assay

For each chromosome, an early phase bit e has probability `flip` of being 1. Its late bit l differs from e with probability `phase_switch`, independently of e. Return four probabilities at indices 2e+l. Phase belongs to the reference chromosome of the window, even on a translocation. The two late slots share l. There is one random order bit H for the whole call, equal to 1 with probability `swap_prior`. Slot H measures B_2 and slot 1−H measures A_3, consistently across every window.

For window w, let d(t,h) be the sum of D_t on homolog h over [lo,hi] divided by hi−lo+1. Partial intervals count exactly by covered bases. For the early record set x = d(1,0)−1 and y = d(1,1)−1. The paired half-difference in total dosage and its phased contrast have respective means

    total     x + y
    contrast  (−1)^e (x − y)

For a late record let (a,b) be the two absolute homolog means in the assayed cell. For B_2 these are 2 d(1,h) − d(2,h), and for A_3 they are d(3,h), in homolog order 0 then 1. Late assays have a one-copy background and log depth relative to diploid baseline. Their respective means are

    total     ln((1 + a + b) / 3)
    contrast  (−1)^l (a − b) / (1 + a + b)

Each field is the indicated mean plus a zero-mean Gaussian error, with its record's supplied standard deviation st for total or sc for contrast. These errors are mutually independent conditional on the latent variables, including across overlapping windows. The standard deviations belong to the observed slots. There is no clipping or other normalization. Layout, geometry, uncertainties and priors are fixed covariates with no selection on outcomes.

## Exact marker assay and conservation

For each probe, count every occurrence of its original homolog and base in A_t, including any reversed or translocated copies. Let S_t be the sum of those counts for the three probes in a pool. The exact readout has no phase, background, normalization or noise.

    early       S_1
    slot[H]     2 S_1 − S_2
    slot[1−H]   S_3

The order H is the same across all pools and all noisy records in this call. Counts are observations of the same latent histories. The probe layout is fixed before any history is drawn.

The following conservation check applies to every call including boundary checks. For pool m let E_m, U_m, V_m denote the supplied early, slot 0 and slot 1 counts. Let s_mt be the sum over its probes of expected retained copy counts from the returned path rows, weighting each history by its reported probability. Define three vectors indexed by m

    x_m = V_m − U_m
    y_m = 2 s_m1 − s_m2 − U_m
    z_m = s_m3 − V_m

The implied common swap probability a is zero if all x_m are zero. Otherwise it is the value of Σ_m x_m (y_m − z_m) / (2 Σ_m x_m²) clipped to [0,1]. For each pool the absolute values of s_m1 − E_m, y_m − a x_m and z_m + a x_m must each be ≤ 1e−6. There is no additional output for this check.

## Domain and verification

Each call includes all three classes, 1–7 chromosomes of at most 250 million bp each, 2–200 intervals, 0–N junctions, 1–4 sites per bridge (at most 80 overall), 1–200 windows and 1–14 pools. Exact counts are integers from 0 to 6 for early and 0 to 24 for either late slot. Windows are nonempty and within their chromosome. Input reals are finite. Weights are in [0.1,2], flip in [0.1,0.5], q2 and q3 in [15,80], phase_switch in [0.1,0.5], swap_prior in [0.2,0.8], and all standard deviations in [0.05,20]. The genome can span multiple translocated components. Physical lengths include all copies and can exceed a signed 32-bit count.

There is one unscored boundary panel of 10 calls for execution, output validity and conservation. There are ten scored panels of independent calls. Inversions, circles, mixed and proximal rupture each contain 18,000 calls. Homolog cancellation contains 27,000. Each remaining panel contains 9,000. Each panel is one fresh invocation with a 100 second wall limit. The translocation relay panel is repeated in a fresh process and must produce byte-identical stdout. The driver emits each row on one line at 15 significant digits. The row count, order and lengths must match exactly. Each probability must be finite in [0,1] with each row sum within 1e-7 of 1. The public example checks shape and ranges only.

For a row with realized index j the loss is the sum over entries i of (p_i − 1[i=j])². Within each call, average row losses separately for bridge histories, linear acentric histories, G1 circle histories and phase pairs. The fifth loss is mean squared error on the fraction d(t,h) / 2^t over the 6W combinations of window, cycle and homolog in the retained lineage. Predictions are the expected copy means implied by the submitted history rows, counting each path's contributions with those weights and summing across paths. Both predictions and realized noise-free targets are divided by 2^t before squaring their difference. No phase, background or sample permutation applies to these retained copies.

Average each loss equally over calls within a panel, then equally over the ten scored panels for the pooled score, regardless of panel size. Every cell below is an inclusive upper limit, with no numerical slack.

| Scope | Bridge | Linear | Circle | Phase pair | Dosage |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.54067533 | 0.11035704 | 0.31856684 | 0.22171702 | 0.00376897 |
| Inversions | 0.50363638 | 0.07232148 | 0.27355361 | 0.16196355 | 0.00271506 |
| Translocation relay | 0.53624797 | 0.11310441 | 0.26278038 | 0.12926807 | 0.00298400 |
| Homolog cancellation | 0.40528759 | 0.04432721 | 0.21161115 | 0.27373927 | 0.00138769 |
| Circles | 0.54292234 | 0.08486858 | 0.29630334 | 0.12628120 | 0.00333335 |
| Multiple chromosomes | 0.48983057 | 0.08867801 | 0.24524052 | 0.17752229 | 0.00181054 |
| Mixed | 0.47633784 | 0.09105636 | 0.17347130 | 0.17756922 | 0.00136069 |
| Proximal rupture | 0.30622789 | 0.07124491 | 0.27699637 | 0.20842250 | 0.00212899 |
| Weak depth | 0.81360620 | 0.16057922 | 0.61842571 | 0.26385494 | 0.00888080 |
| Phase instability | 0.74855600 | 0.18459254 | 0.38689330 | 0.33017974 | 0.00763462 |
| Noisy late | 0.58410055 | 0.19279770 | 0.44039277 | 0.36836940 | 0.00545398 |

Reward is 1 only when all ceilings, conservation, file, build, run, output and repeatability checks pass. Any failure earns 0.
