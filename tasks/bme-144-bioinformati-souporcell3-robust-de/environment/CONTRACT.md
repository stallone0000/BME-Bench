# Split-library donor panel

## Operating boundary

Recover the same anonymous diploid donors from a discovery capture and four consecutive readout lanes. There are 24 independent scored experiments, six in each of four regimes. No donor identifier, genotype, class label or pedigree is supplied. This is a synthetic assay at the aligned, biallelic count matrix stage. Donors and loci do not carry between experiments.

Implement only the two functions specified below, in their respective files. Both submitted files must be regular files, without symlinks. Each call is by keyword in a fresh Python process, with only that module copied to a fresh working directory. Installed scientific libraries are available. Work offline on CPU. Use deterministic computations, including seeded randomness. No processes or files for communication, persistent state, access to other calls, seed exploitation, verifier inspection or changes to the adapter, engine, installed software or grading are allowed. Use only the provided inputs as assay data. Scratch writes are limited to the temporary working directory. The file size limit is 64 MiB per file including serialized results. Do not write to the workspace during evaluation.

Each lane is a batch. All its rows are available together. Commit both outputs before the next lane. There is no access to future observations, previous raw counts or previous predictions. The only data carried by the instrument are the statistics below, the fixed donor indexing and the applicable calibration. The verifier generates the next lane after the commit. No revision or reordering of earlier results is possible.

## Coordinates

All indices are zero-based. Each panel contains L = 2W loci, in two contiguous blocks of W. Panels are (A,B), (B,C), (C,D), (D,E), (E,F), starting with discovery. Column W+j becomes column j on the next panel with the same REF/ALT orientation, donor genotypes and calibration vectors. Each right block is new. There is no cross-panel droplet matching. Discovery has one row per droplet in random order. Readout rows follow the partial barcode layout below. Return results in input order.

* The Python integer `k` is the number K of donors. Scored sizes are K = 16–24, L = 1024–1216, N = 1500–2300 discovery rows and M = 640–960 rows in each readout lane. M is divisible by 10.
* `alt, ref` are equally shaped uint8 NumPy arrays with L columns and N or M rows. Their sum d lies in {0,1,2,3,4}. Only d = 0 is missing. Conditional on the retained targets, coverage varies by row, locus, expression module, panel block and lane, independently of current assignments and expression states. Each row has its own coverage draw. Each scored discovery droplet covers at least 12 loci. Each scored readout row covers at least 12 loci in each block.
* `freq, het, ambient` are length-L float64 arrays in (0,1). Each donor has two chromosome copies with independent marginal ALT draws of probability `freq[j]` at locus j. Loci segregate independently. Relatives may share copies through Mendelian inheritance, including parent-child relationships and sibships. True dosage is the number of ALT copies divided by two.
* All other scalar inputs are Python floats. `rho` is in [0.05,0.15] and `rate` in [0,0.22]. They are constant within an experiment. The lane-specific `burst`, `minor`, `prior` lie in [0.25,0.65], [0.17,0.27], [0.20,0.36] respectively. Values passed to the functions are the calibration for that call.

## Observation law

A cell with zero or two ALT copies expresses ALT with fraction 0 or 1 respectively. For one ALT copy discovery uses `het[j]`. In readout each contributing cell independently has one of two equally probable expression states. A heterozygote expresses `het[j]` in the first state and `1-het[j]` in the second. The state is fixed across both libraries, both blocks and all loci of that cell. Opposing allelic biases can be strong. Neither state is observed.

Discovery has round(N × rate) doublets. All other discovery droplets are singlets, with at least 26 per donor and potentially large abundance differences. A discovery doublet mixes two distinct donors in equal shares. Draw them sequentially in proportion to discovery singlet counts without replacement within each doublet.

Each readout lane has M/2 droplets, each split across two complementary RNA enrichment libraries. Exactly round((M/2) × prior) droplets are doublets. Use Python rounding in both captures. Both readout classes are present. Singlet donors and unordered distinct pairs are uniform within their respective classes, independently across droplets conditional on class. In library 1 a fair coin independently selects which of the two cells contributes fraction `minor`. The other supplies `1-minor`. In library 2 their shares are reversed. This models enrichment of different components of heterotypic doublets in two fractions. Shares are constant across loci within a library. Singlets contribute the same cell to both libraries. No droplet contains more than two cells.

The physical droplets are shuffled and partitioned into groups of five sharing a partial barcode. In each consecutive group of ten rows, offsets 0–4 are those five droplets in library 1 and offsets 5–9 are the same five in library 2 in an independent uniform permutation. No full barcode is available. Different droplets in a group may have identical donor assignments. The true event of a row is the singlet donor or unordered donor pair of its physical droplet. Score and transfer both libraries in the supplied row order.

For a given row and locus let x be the single cell's expressed ALT fraction or the share-weighted sum of the two expressed fractions. Background replaces fraction b of the transcript pool, with b = rho in discovery and b = rho + 0.04 in readout. The supplied `ambient[j]` is the background ALT fraction before sequencing error. Each independent observed draw is ALT with probability

    0.009 + 0.982 × ((1-b) × x + b × ambient[j]).

Discovery uses d independent draws. At each covered readout locus, with probability `burst`, all d reads repeat one observed draw including its error. Otherwise d independent draws are used. Repeat events and draws are conditionally independent across loci and rows given the stated variables.

## Discovery

`cluster.initialize(alt, ref, k, freq, het, ambient, rho, rate)` returns `(start, reliability, lock)`.

| Array | Shape | Meaning and inclusive range |
|---|---|---|
| start | K × L | Initial observation-space ALT probabilities, [0.001,0.999] |
| reliability | N | Weight of each droplet's evidence, [0,1] |
| lock | K | Binary indicators for preserving profiles, at most floor(K/2) ones |

Rows of start fix donor indices throughout this experiment. The optional `observations` helper packs covered loci in ascending order with REF fractions, indices and a validity mask. Trailing unused slots have mask zero.

The projection is defined exactly by the supplied `engine.rs` and `bridge.project(data, result)`, with data the discovery keyword dictionary. The verifier freshly compiles the same operator. The installed executable is available for local use. Probabilities and reliabilities are converted to float32. Locks preserve initial profiles through the updates. Every profile still receives evidence weighted by reliability. Every droplet gets a label, including those of zero reliability. Labels use the final pass's highest score, first index on ties. The statistics are final-pass weighted ALT and combined counts with pseudocounts removed. Float32 accumulation in droplet order can give small deviations from count identities.

The compiled projection uses three passes t = 0, 1, 2. For a cell with ALT and REF vectors a and r, depth d = a+r, and profile h with current probabilities u, the score is

    z_h = ln(1/K) + Σ_j [ln choose(d_j, a_j) + a_j ln u_j + r_j ln(1-u_j)].

Let z* be the maximum score, D = ln Σ_h exp(25(z_h − z*)) and q_h = −50 z* + 27 z_h − 2D. Subtract ln Σ_h exp(q_h) from each q_h, divide by temperature, and apply softmax over profiles. Temperature is max(1, Σ_j d_j / (0.5 × 2^t)) for t < 2 and 1 otherwise. Multiply by cell reliability to give weights w_ih. Each pass resets S_hj = 1 + Σ_i w_ih a_ij and T_hj = 2 + Σ_i w_ih d_ij. Unlocked probabilities become S_hj / T_hj clipped to [0.01,0.99]. The final statistics are S−1 and T−2. Natural logarithms and the operation order and precision in the supplied code apply.

## Rolling readout

`consensus.resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior)` returns `(dosage, probability)` for the current lane.

* `count, total` are K × L float64 statistics in the fixed profile order. The right halves are zero. For the first lane the left halves are the right halves of the projected discovery ALT and combined counts. For later lanes they come from the preceding readout commit as specified below.
* `dosage` is K × L in [0,1]. Report diploid ALT dosage for both blocks, including uncovered sites.
* `probability` is M × (K + K(K−1)/2) in [0,1]. First come K singlet columns in profile order, then all unordered distinct pairs (a,b), a < b, sorted by a then b ascending. Sum over expression states and orientations. Every row must sum to one within absolute error 0.000001. There is no renormalization.

The entire right block of discovery is eligible for the first readout. After readout lanes 1–3, `bridge.retain(data, dosage, probability)` returns a statistics dictionary and the indices of targets that remain active on the next left block. For right-block index j in 0..W−1, compute the population variance of `dosage[:, W+j]` over donors (`np.var` with axis 0 on the float64 right block, ddof 0). Keep exactly floor(2W/3) indices of largest variance, breaking ties by smaller j. At every discarded index both inherited statistics and all new left-block reads are zero. Columns stay in place. All right-block targets of the next panel are eligible.

Before masking discarded indices, `bridge.transfer` pools singlet evidence from the outgoing right block. For each row i and right-block column W+j set

    d_i = alt[i,W+j] + ref[i,W+j]
    v_i = 1 / (1 + burst × max(d_i - 1, 0))
    count_next[h,j] = Σ_i probability[i,h] × v_i × alt[i,W+j]
    total_next[h,j] = Σ_i probability[i,h] × v_i × d_i

Here h ranges over the K singlets and burst is from the outgoing lane. Pair mass contributes no counts. The adapter uses float64 matrix products. The selected indices affect counts and coverage. No dosage values or explicit index list are passed into the next call.

## Validity and limits

Each result must be a tuple or list of the indicated length with exact array shapes. Arrays must be finite real NumPy-compatible values (boolean, integer or floating), evaluated as float64 except as specified. Every call must succeed. The serialized output is the concatenation in return order of C-order little-endian float64 arrays. The verifier checks the supplied bridge and Rust source by SHA-256 and requires byte equality of installed and freshly compiled projection outputs on a small fixture with ties, locks and zero reliability and on the zero-rate probe. Compilation has a 60 second timeout and each binary invocation in parity tests has 30 seconds. Workspace file contents must remain unchanged during verification, excluding Python bytecode caches.

Separate validity probes use K = 6, L = 160, N = 180, M = 120 with at least 15 discovery singlets per donor. Discovery is probed with zero and 0.15 doublet rates. Readout is probed with projected counts including zeros and again with transferred statistics on the same readout fixture. The zero-rate discovery and readout probes are repeated in fresh processes. Each corresponding element must satisfy |first − second| ≤ 0.000001 × (1 + |second|). Probes have no accuracy thresholds. The smaller `python3 smoke.py` fixture checks the interface only.

The verifier has 960 seconds on two CPUs from the start of its main routine including compilation, worker imports, generation, probes and scoring. The outer verifier timeout is 1080 seconds. The container has 4096 MiB of memory. Worker BLAS and OpenMP thread counts default to one. Each probe subprocess has 60 seconds and each scored module call has at most 120 seconds within the overall budget. Combined memory must be at most 3072 MiB, computed as verifier peak RSS plus the largest isolated worker peak RSS. No speed bonus applies.

## Scoring

In each experiment, form the int64 K × K contingency table C of true discovery singlets, rows by true donor and columns by projected label. Ignore discovery doublets. Use exactly the column vector p returned by the installed `scipy.optimize.linear_sum_assignment(-C)` in truth order, including tie resolution. This same permutation applies to all four lanes. Map each pair's members through p and sort before finding its column.

Every donor must have recall C[i,p(i)] divided by its row sum at least **0.80**. The adjusted Rand index must be at least **0.83**. Let B(n) = n(n−1)/2. Let J be the sum of B over individual entries, A and D the sums of B over row and column totals respectively, and T the sum of all entries. With E = AD/B(T), the index is (J−E)/((A+D)/2−E).

Compute these five errors separately in each lane. Both library rows of each droplet count individually. RMS is the square root of the mean square over the indicated entries.

| Axis | Lane error |
|---|---|
| Dosage | RMS of estimated minus true dosage over K × L entries after mapping |
| Singlet | RMS of 1 minus the probability of the exact true donor column on true singlets |
| Escape | RMS of total singlet probability on true doublets |
| Doublet | Square root of the mean of −ln(max(P, 10⁻¹²)) on true doublets, where P is the probability of the exact true pair column |
| Pair | RMS of the binary error indicator on true doublets, equal to 1 when the highest probability **pair** column is wrong, ignoring singlets and taking the first maximum |

Average each error over the four lanes with equal weights to obtain the experiment value. Take the arithmetic mean of experiment values within each regime and separately across all 24 experiments. Each cell in the table is an inclusive maximum, applied without rounding. Regime names label evaluation groups only.

| Group | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|
| Skew | 0.2529 | 0.1736 | 0.2219 | 1.0245 | 0.5051 |
| Sibships | 0.2564 | 0.3082 | 0.2155 | 1.2688 | 0.6278 |
| Coincidence | 0.2494 | 0.1801 | 0.2265 | 1.0097 | 0.4997 |
| Compound | 0.2651 | 0.2517 | 0.205 | 1.176 | 0.6026 |
| Pooled | 0.256 | 0.2299 | 0.2172 | 1.1197 | 0.5596 |

Reward is 1 only when every validity, integrity, determinism and resource check passes, every experiment satisfies both discovery floors and all regime and pooled errors meet their caps. Any failure gives 0.
