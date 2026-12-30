# Reusable likelihood boundaries for sequencing panels

## Submission

Edit only the interiors of the three `// BEGIN EDIT` through `// END EDIT` regions, retaining the marker lines and all fixed source bytes. The verifier copies only `main.cu`, `types.hpp`, `utility_kernels.cuh`, `pairhmm_kernels.cuh` and `tuningconfigs.hpp` into a clean directory. Each source must be a regular text file at most 1 MiB. It rebuilds with the nvcc command in the supplied Makefile. Use C++17 and CUDA, with the provided headers. No network or external files are needed.

Keep the given function signatures. You may define helpers and extra state within the regions. The host planner must be a deterministic function of the supplied panel. Device code must compute the boundaries and answers in the supplied launches. Preserve the driver, input, output, memory ownership and launch structure. No other computation paths, external I/O, macro or build overrides, interaction with the checker, or hidden-case lookups. Do not mutate inputs or access beyond the specified records.

The nvcc build must finish within 240 seconds and the whole engine invocation within 120 seconds. The verifier allows 600 seconds including compilation and auditing. The engine has a combined host and GPU memory budget of 3 GiB within the container allocation. The verifier adds the highest observed process VmHWM (KiB) to the highest reported GPU process memory (MiB converted to KiB), even if observed at different times. It polls host usage roughly every 40 ms and queries nvidia-smi roughly every 400 ms. Unavailable GPU samples contribute no new measurement. A sum above 3,145,728 KiB fails.

## Input and placement

The driver reads consecutive panels to EOF. A panel starts with decimal counts R H, then R read lines, then H candidate lines. Fields are separated by single spaces. A read line contains the read, base qualities, insertion qualities, deletion qualities and gap continuation qualities. All five strings have equal length m. Each candidate line contains one haplotype of length n. All sequences are already oriented, over uppercase A,C,G,T,N. There is no clipping, reverse complement or inter-panel sharing. Bounds are 1–8 reads, 1–160 candidates, 1–128 read bases and 2–512 candidate bases. Inputs are valid. Each quality is an ASCII byte minus 33, interpreted independently per base. Base values lie in 4–42, insertion and deletion in 5–44 and continuation in 1–16.

`partition(panel)` receives candidates in input order. Return one integer cut c per candidate, 1 ≤ c < n. Its left fragment is the first c letters and its right fragment the remaining n−c letters. All reads use the same plan. Each distinct literal string per side is one job per read, regardless of multiplicity or full candidate length. N is literal for this comparison. Duplicate candidates still have individual cuts and outputs. Any legal plan meeting the thresholds is accepted. No tie preference. All arrays use zero-based indices unless specified otherwise.

## Path measure

Use one-based coordinates (i,j) for consumed read and haplotype lengths. The lattice states M, I, D denote a paired base, an extra read base and a skipped haplotype base. A path can begin at any virtual D(0,j) for 0 ≤ j < n with unit weight. Its only first move goes to M(1,j+1) with the D-to-M weight below. There are no other boundary paths, including at positive read coordinates in column zero. No movement along row zero. All moves must stay inside the sequences.

For quality Q let its probability be 10 raised to −Q/10. At the **destination read index i**, denote insertion, deletion and continuation probabilities by δ, σ and ε, and the base error probability by q. This convention also applies to a D move that consumes no read base. Multiply the path weight by the following factors.

| Destination | Increment (read, haplotype) | From M | From I | From D |
|---|---|---:|---:|---:|
| M | (1,1) | 1−δ−σ | 1−ε | 1−ε |
| I | (1,0) | δ | ε | forbidden |
| D | (0,1) | σ | forbidden | ε |

Each arrival at M also contributes 1−q for equal letters or either letter N, and q/3 otherwise. I and D have no additional emission factor. Count one extension on each I-to-I or D-to-D move, including repeated extensions. An opening, a match, and a virtual start count zero.

Accept every path ending in M or I at i=m and any positive j, with no trailing cost. All possible endpoints contribute. Each collection of paths is represented by a `Weight`. Its `p` is the sum of path weights and `count` the sum of each path weight times that path's extension count. Empty collections give two zeros. These are raw sums without length normalization.

## Required device data

For each read and left fragment, return the following raw quantities in `Boundary`.

* `m[i-1]`, `i[i-1]`, `d[i-1]` cover all partial paths ending in the respective state at (i,c), for 1 ≤ i ≤ m. Include paths arriving by insertions in column c.
* `total` covers all accepted paths ending in columns 1 through c inclusive.

For a right fragment, regard its left edge as column c. Use only the right letters for these quantities.

* Each state entry covers all accepted **continuations** of a unit-weight path already in that state at (i,c). The first move must consume a haplotype letter. No initial insertion in column c, no stop in column c, no extra emission at the supplied state. Count only subsequent extensions, including a D-to-D first move. The supplied state need not be reachable from any particular prefix.
* `total` covers accepted paths whose first paired base lies strictly to the right of c, including the first right letter. All their virtual starts and extensions use the original rules.

`combine` must return an `Answer` for the complete read and candidate. If Z and C are the raw weight and weighted extension count of **all** accepted paths, `log10p` is log10(Z/n) and `mean` is C/Z. No prior, clipping, rounding, top-candidate selection or logarithm floor. Graded inputs have positive evidence.

## CUDA interface and ordering

The driver converts letters to 0–4 in A,C,G,T,N order. It provides position-specific coefficients in `coeffs` with `alpha=1−δ−σ`, `beta=1−ε`, `delta=δ`, `sigma=σ`, `epsArray=ε`. The four `emission` entries already include the appropriate M emission for the current letter.

* A single 32-lane warp owns a read and fragment. Each lane owns zero-based read slots `base` through `base+3`, with `base=4*lane`. Local index k corresponds to i=base+k+1. Slots at or beyond `length` are padding, contribute nothing and are ignored on output. Their input coefficients are unspecified. Padded lanes still participate.
* `State<4>` starts zero-initialized. Each lane gets one `relax<right>` call per letter, in increasing haplotype order for left and decreasing for right. In zero-based driver iteration t, the zero-based letter ordinal in traversal order is t minus lane for left and t minus (31−lane) for right. Calls occur only for valid ordinals. `incoming` is the preceding iteration's `send` from lane−1 for left or lane+1 for right, zero at the outer edge. Its four fields are yours to define. A call can be warp-divergent.
* After the last call, `M,I,D` give the local entries and `myResult` supplies total from lane floor((m−1)/4) for left or lane 0 for right. All 32 lanes enter `combine` together with the complete paired records and original lengths. Only lane zero's answer is used.

For local inspection run `./engine INPUT OUTPUT` after building. Each panel's native little-endian binary output contains H signed 32-bit cuts, then all left boundaries, all right boundaries and all answers. Each array uses read-major order, with fragments numbered by first occurrence on their side and answers in candidate order. See `types.hpp` for the fixed binary64 layouts, including padding to 128 entries per state. The supplied driver handles serialization.

## Binary grading

Any build or execution failure, invalid plan, malformed result or numerical violation gives zero. For every valid entry including totals both fields must be finite, nonnegative and within absolute error 1e−250 + 1e−7 times the absolute reference field. Both answer fields must be finite with absolute error at most 1e−7 each and mean nonnegative. The verifier uses independent binary64 sums including an unsplit evaluation of every complete pair.

There are twelve hidden regimes with five panels each. For any set of panels, define the following sums, resetting fragment identities each panel. Within a panel T is the sum of read lengths. A and B are the sets of distinct left and right strings. Lengths are in bases.

* N = Σ T times the sum of all H candidate lengths in each panel.
* F and G are the analogous sums using lengths in A and B respectively.
* U = Σ R (|A| + |B|), V = Σ R H.
* S = Σ T times the sum over candidates of |2c−n|.
* On each side separately the driver sorts jobs by descending length, stable in first-occurrence order, then launches consecutive groups of four warps per block per read. For each group, including a partial last group, sum the differences between its maximum length and each present length. Absent warps cost zero. W is the sum of these differences across both sides and all panels, weighted by each panel's T. This measures uneven useful cell work within blocks and excludes fixed pipeline fill and drain.

All ratios use sums over the specified set, with no intermediate rounding. Every ceiling is inclusive. Reward is 1.0 only if the pooled checks and **each** regime's checks all pass together with the numerical and execution checks. Otherwise it is 0.0.

| Metric | Ratio | Pooled ceiling | Each regime |
|---|---:|---:|---:|
| Left work L | F/N | 0.108 | 0.109 |
| Right work R | G/N | 0.108 | 0.109 |
| Boundary storage B | U/(2V) | 0.216 | 0.218 |
| Per-pair length imbalance S | S/N | 0.0390 | 0.0398 |
| Within-block idle work W | W/(F+G) | 0.00680 | 0.00695 |

These are suite budgets. Arbitrary unrelated sequences and the tiny smoke input need not admit those ratios. The smoke test checks only compilation and interface.
