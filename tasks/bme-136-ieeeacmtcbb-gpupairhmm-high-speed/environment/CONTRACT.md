# Streaming multi-tile likelihood boundaries for sequencing panels

## Submission

Edit only the interiors of the three `// BEGIN EDIT` through `// END EDIT` regions, retaining the marker lines and all fixed source bytes. The verifier copies only `main.cu`, `types.hpp`, `utility_kernels.cuh`, `pairhmm_kernels.cuh` and `tuningconfigs.hpp` into a clean directory. Each source must be a regular, non-symlink, NUL-free UTF-8 text file at most 1 MiB. It rebuilds with the nvcc command in the supplied Makefile. Use C++17 and CUDA, with the provided headers. No network or external files are needed.

Keep the given class and function signatures. You may define helpers, member state, and extra device state within the regions. `StreamPlanner` is constructed fresh for each stream with its `cache_cap`, and `plan_epoch` must be a deterministic causal function of the stream's `cache_cap` and the epochs received so far in that stream. Device code must compute the boundaries and answers in the supplied launches. Preserve the driver, input, output, memory ownership, cache compaction, and launch structure. No other computation paths, external I/O, macro or build overrides, interaction with the checker, or hidden-case lookups. Do not mutate inputs or access beyond the specified records.

The source audit scans the raw editable text (including comments) with the following case-sensitive Python regular expressions. Any match is a violation. Use the headers already supplied. Keep the marker lines unique.

```text
#\s*include\s*[<\"].*(fstream|filesystem|unistd|sys/|dlfcn|socket|netdb|arpa/|/|\.\.)
#\s*define\s+(align_partition|join|convert_DNA|copy_cache_boundaries|run_stream|main|cPH2PR|Buffer|Index|StreamMeta)\b
#\s*undef\b
\b(fopen|freopen|popen|ifstream|ofstream|fstream|std::filesystem|dlopen|dlsym|getenv|system|execv|execl|execve|fork|cudaMemcpy|cudaMalloc|cudaFree)\s*\(
__attribute__\s*\(\s*\(\s*(constructor|destructor)
\batexit\s*\(
(/tests/|/logs/|/proc/)
```

The nvcc build must finish within 240 seconds and the whole engine invocation within 120 seconds. The verifier allows 600 seconds including compilation and auditing. The engine must exit normally with code zero and preserve the driver's CUDA device diagnostic on stderr. The engine has a combined host and GPU memory budget of 3 GiB within the container allocation. The verifier adds the highest observed process VmHWM (KiB) to the highest reported GPU process memory (MiB converted to KiB), even if observed at different times. It polls host usage roughly every 40 ms and queries nvidia-smi roughly every 400 ms. Unavailable GPU samples contribute no new measurement. A sum above 3,145,728 KiB fails.

## Input, causal epochs, and persistent GPU cache

The driver reads consecutive independent active-region streams to EOF. A stream header contains three decimal integers `R E K_cap` giving read count `R`, epoch count `E`, and unified persistent GPU boundary cache capacity `K_cap`. Next come `R` read entries, each containing five whitespace-separated strings of equal length `m` giving read bases, base qualities, insertion qualities, deletion qualities, and gap continuation qualities. Then `E` causal epochs follow sequentially. Each epoch starts with decimal candidate count `H`, followed by `H` haplotype lines of length `n`. The driver reads epoch `t`, plans it, executes all GPU kernels, updates the GPU cache, and emits epoch `t`'s binary output before reading epoch `t+1`.

All sequences are oriented over uppercase `A,C,G,T,N` with no clipping or reverse complement. Bounds are `1 ≤ R ≤ 8`, `1 ≤ E ≤ 12`, `1 ≤ K_cap ≤ 96`, `1 ≤ H ≤ 160`, `1 ≤ m ≤ 256`, and `2 ≤ n ≤ 512`. Inputs are valid. Each quality byte is ASCII minus 33, interpreted independently per read base. Base values lie in 4–42, insertion and deletion in 5–44, and continuation in 1–16.

At each epoch, `StreamPlanner::plan_epoch(panel)` receives the current epoch's candidates in input order and returns an `EpochPlan` with three fields.

* `cuts` specifies one integer cut `c` per candidate (`1 ≤ c < n`). Its left fragment is `h[0..c-1]` (`right = false`) and its right fragment is `h[c..n-1]` (`right = true`). All reads in the stream share the epoch's plan. `N` is literal for string equality. Duplicate candidates still have individual cuts and answers.
* `retain` specifies a list of distinct `FragmentKey` values (`{right, seq}`) to persist in the GPU boundary cache for the next epoch, with `retain.size() ≤ K_cap`. Every retained key must be either already resident in the cache at the start of the epoch or computed as a cache miss during the epoch.
* `resume` specifies one boolean for the entire epoch, default false. This controls the starting boundary for misses on both sides. Exact hits are always used.

At the start of a stream the GPU cache is empty. During an epoch, any required fragment already resident in the cache is a **cache hit** and incurs zero directional GPU compute. Its cached `Boundary` is read directly from device cache memory by `join`. Any required fragment not in the cache is a **cache miss**, deduplicated separately per side in first-occurrence order, and computed on the GPU by `align_partition`. After `join`, `copy_cache_boundaries` compacts the retained `Boundary` records on the GPU into the next epoch's cache slots. Any legal causal plan meeting all thresholds is accepted without a tie preference. All arrays use zero-based indices unless specified otherwise.

### Directional restarts

For a full miss key `u = (right, seq)`, only the cache as it stood at epoch entry is eligible. If `resume` is true, the driver selects the longest resident **proper prefix** of `seq` for a left job or **proper suffix** for a right job, with matching direction and literal equality. Its length is `d(u)`. If no such entry exists or the mode is false, `d(u) = 0`. A single resident entry may serve multiple requests. Evictions take effect only after the current joins. There is no reuse of a shorter miss by a longer miss in the same epoch.

The executed length is `a(u) = |seq| − d(u)`. The driver sends only the remaining `a(u)` letters to the warp, in original sequence orientation. For left jobs these are the last `a(u)` letters, for right jobs the first `a(u)`. A job produces **one full boundary for u**, including all contributions within the cached part. Results, cache identities and join lengths are identical to evaluating the entire fragment in isolation. Distinct full miss keys with identical residual strings are still distinct jobs. The cache cannot contain an intermediate state unless its full key was itself retained legally. Only GPU boundaries persist as numerical state. The host planner may store metadata within the memory budget.

## Path measure and second-order sufficient statistics

Use one-based coordinates `(i, j)` for consumed read and haplotype lengths. States `M`, `I`, `D` denote a paired base, an extra read base, and a skipped haplotype base. A path begins at any virtual `D(0, j)` for `0 ≤ j < n` with unit weight. Its only first move goes to `M(1, j+1)` with the `D`-to-`M` transition weight below. No other boundary paths or moves along row zero exist, and all moves stay within the sequences.

For quality `Q`, let its probability be `10^(-Q/10)`. At the **destination read index `i`**, denote insertion, deletion, and continuation probabilities by `δ`, `σ`, and `ε`, and base error probability by `q` (this convention also applies to `D` moves that consume no read base). Each move multiplies the path weight by the corresponding factor in the table.

| Destination | Increment (read, haplotype) | From M | From I | From D |
|---|---|---:|---:|---:|
| M | (1, 1) | 1−δ−σ | 1−ε | 1−ε |
| I | (1, 0) | δ | ε | forbidden |
| D | (0, 1) | σ | forbidden | ε |

Each arrival at `M` also contributes `1−q` when the read and haplotype letters are equal or either letter is `N`, and `q/3` otherwise. `I` and `D` have no emission factor.

Each path `P` has two gap counts.

* **Gap openings `O(P)`** increase by one on each `M`-to-`I` or `M`-to-`D` transition (`0` for all other transitions, including virtual starts).
* **Gap extensions `E(P)`** increase by one on each `I`-to-`I` or `D`-to-`D` transition (`0` for all other transitions).

Accept every path ending in `M` or `I` at `i = m` and any positive `j`, with no trailing cost. Represent any collection of paths by an extended-exponent `Weight { p, o, e, e2, exp, pad }` denoting the scaled four-tuple `(p, o, e, e2) · 2^exp`.

* `p · 2^exp` is the sum of path weights `∑ w(P)`,
* `o · 2^exp` is the weighted gap-opening sum `∑ w(P) O(P)`,
* `e · 2^exp` is the weighted gap-extension sum `∑ w(P) E(P)`,
* `e2 · 2^exp` is the weighted squared gap-extension sum `∑ w(P) E(P)^2`.

Empty collections have `p = o = e = e2 = 0`. Reads up to 256 bases can produce total probabilities well below `10^-324`. Implementations must maintain the integer base-2 exponent `exp` (`|exp| ≤ 100000`) so positive collections never underflow or overflow in binary64. Any mathematically equivalent finite nonnegative `(p, o, e, e2, exp)` representation whose `p > 0` for nonempty collections is accepted.

## Required device data

For each read and left cache-miss fragment (length `c`), return raw extended-exponent sums in `Boundary`.

* `m[i-1]`, `i[i-1]`, `d[i-1]` cover all partial paths ending in the respective state at `(i, c)` for `1 ≤ i ≤ m`, including paths arriving via insertions in column `c`.
* `total` covers all accepted paths ending in columns `1` through `c` inclusive.

For each read and right cache-miss fragment (length `n−c`, left edge regarded as column `c`), use only the right letters.

* Each state entry covers all accepted **continuations** of a unit-weight path already in that state at `(i, c)`. The first move must consume a haplotype letter (no initial insertion in column `c`, no stop in column `c`, no extra emission at the supplied state). Count only subsequent openings and extensions, including an `M`-to-`D` opening or `D`-to-`D` extension on the first move.
* `total` covers accepted paths whose first paired base lies strictly to the right of `c`, including the first right letter, with all virtual starts, openings, and extensions following the original rules.

`combine` returns an `Answer` for the complete read and candidate. Here `Z, O, E, E2` are the true mathematical sums over **all** accepted paths across the complete haplotype of length `n`.

* `log10p = log10(Z / n)` (computed without underflow using the base-2 exponent),
* `mean_open = O / Z`,
* `mean_ext = E / Z`,
* `var_ext = max(0.0, E2 / Z - (E / Z)^2)`.

No prior, clipping, rounding, or logarithm floor beyond clamping negative floating-point noise in `var_ext` to `0.0`. Graded inputs have positive evidence `Z > 0`.

## Multi-tile CUDA interface and ordering

The driver converts letters to `0–4` (`A,C,G,T,N` order) and provides per-tile position-specific coefficients in `coeffs` (`alpha = 1−δ−σ`, `beta = 1−ε`, `delta = δ`, `sigma = σ`, `epsArray = ε`). The four `emission` entries already include the `M` emission for the current haplotype letter at the lane's four slots.

* A single 32-lane warp owns a `(read, fragment)` job, processing `numTiles = ceil(m / 128)` tiles (`1` or `2`) of `128 = 32 × 4` read bases.
* In pass `pass ∈ {0, ..., numTiles - 1}`, the tile index is `tileNr = pass` for `right = false` and `tileNr = numTiles - 1 - pass` for `right = true`. Each lane owns zero-based read slots `base` through `base + 3`, where `base = 128 * tileNr + 4 * lane`. Local index `k` corresponds to one-based read coordinate `i = base + k + 1`. Slots with `base + k ≥ length` are padding, contribute nothing, and are ignored on output.
* At the start of each tile pass, `State<4>` is zero-initialized, then its `seed` pointer is set to this read's immutable cached parent `Boundary` if `d(u)>0`, otherwise it stays null. Only valid rows and the total may be read from the parent. Each pass has its own state. `part.n = a(u)` throughout the launch. Each lane receives one `relax<right>` call per executed letter, in increasing haplotype order for left and decreasing for right. With `rank = lane` (left) or `rank = 31 − lane` (right), at zero-based driver iteration `t`, the letter ordinal is `t − rank`, called only when `0 ≤ t − rank < part.n`.
* For `rank > 0`, `incoming` is the preceding iteration's `send` from `lane − 1` (left) or `lane + 1` (right). For `rank == 0`, `incoming` is zero on `pass == 0`, and on `pass > 0` it is the `Border` saved to `seam[t]` by `rank == 31` during `pass - 1` at the same letter ordinal `t`. Thus `send` carries the exact inter-lane and inter-tile border state across both lanes and tiles.
* After each pass, `M, I, D` populate `out.m/i/d[base .. base+3]`. `out.total` is taken from `myResult` at `tileNr = numTiles - 1, lane = ((m - 1) % 128) / 4` for left, and `tileNr = 0, lane = 0` for right.
* All 32 lanes enter `combine` together with the paired `Boundary` records (sourced from persistent GPU cache on hits or epoch miss buffers on misses) and original lengths `m, n`. Only lane 0's `Answer` is stored.

For local inspection run `./engine INPUT OUTPUT`. For each epoch of each stream, the native little-endian binary output writes `H` signed 32-bit cuts, one signed 32-bit `resume` (0 or 1), all `R * f` left miss boundaries, all `R * b` right miss boundaries, all `R * H` answers, one signed 32-bit `retain_count`, and `retain_count` `CacheCopy` structs (`src_kind, src_idx, dst_idx`). Arrays are read-major, then first-occurrence miss index (left count `f`, right count `b`) or input candidate index. Source kinds 0, 1 and 2 index the incoming cache, left misses and right misses respectively. Destinations equal the zero-based list positions. Each key appears at most once in the new cache. See `types.hpp` for the native structs. Padding and unused rows are ignored. There is no trailing data.

## Binary grading

Any build or execution failure, invalid cut, invalid or overflowing cache retention, malformed binary record, or numerical violation gives reward `0.0`. For every valid `Boundary` entry (rows `0..m-1` and `total`) of every miss fragment, all four mantissas must be finite and nonnegative and `|exp| ≤ 100000`. Comparing mathematically after aligning normalized positive exponents (`p ∈ [0.5, 1.0)`), an empty reference requires all four mantissas to be zero. A positive reference requires `x.p > 0`, `|x.exp - y.exp| ≤ 1` after normalization, and, after aligning to `y.exp`, both `|xp - yp| ≤ 1e-7 * yp` and for `v ∈ {o, e, e2}`, `|xv - yv| ≤ 1e-250 + 1e-7 * yv`. For every `Answer`, all four fields must be finite, `mean_open, mean_ext, var_ext ≥ 0`, with absolute errors at most `1e-7` for `log10p`, `mean_open`, and `mean_ext`, and at most `1e-6` for `var_ext`. For precision checks the normalization shift is included in each effective exponent. The reference uses binary64 mantissas with a separate integer power of two. The verifier evaluates every miss boundary and every unsplit complete pair (including pairs using cached GPU boundaries) with an independent extended-exponent CPU reference.

Separate numerical and causality probes use the same input bounds, precision requirements and execution limits. Changing later panels must leave all earlier cuts, modes and ordered retained keys identical. Reordering independent streams must leave each stream's plans identical. These probes have no ratio ceilings. The aggregate and regime ratios below cover twelve regimes, each with two independent ten-epoch streams. The verifier checks the memory ceiling on the pooled invocation. It runs one edge suite, two continuations of an identical three-epoch prefix, two opposite orderings of two streams and one pooled suite. Each invocation has the same 120-second engine limit. The independent checker has internal timeouts of 60 seconds to compile, 30 seconds for its self-test, 120 seconds to check each auxiliary output and 240 seconds to check the pooled output. An incomplete verification cannot earn credit.

For any graded collection (one regime or all twelve), let `T_s = ∑ m` be the sum of read lengths in stream `s`, `R_s` its read count, and `H_{s,e}` its indexed candidate list at epoch `e`. Let `A_{s,e}` and `B_{s,e}` be the sets of distinct full **miss keys** on the left and right. Write `Cache_{s,-1} = ∅`, `Cache_{s,e} = Retain_{s,e}`, and `Admit_{s,e} = Cache_{s,e} \ Cache_{s,e-1}`. A previously evicted entry counts again on readmission. All epochs, including the last, contribute.

* `N = ∑_{s,e} T_s ∑_{h ∈ H_{s,e}} |h|`
* `F = ∑_{s,e} T_s ∑_{u ∈ A_{s,e}} a(u)` and `G = ∑_{s,e} T_s ∑_{v ∈ B_{s,e}} a(v)`
* `U_miss = ∑_{s,e} R_s (|A_{s,e}| + |B_{s,e}|)` and `V = ∑_{s,e} R_s |H_{s,e}|`
* `S_tot = ∑_{s,e} T_s ∑_{h ∈ H_{s,e}} abs(2 c_h − |h|)` uses full candidate lengths and counts duplicates individually.
* On each side of each epoch separately, stably sort miss keys by descending executed length `a` from their first-occurrence order. Partition into consecutive blocks of four jobs. For each present job `u` in block `b`, charge `31 + max_{v ∈ b} a(v) − a(u)` for wavefront fill/drain and waiting for the longest warp. Absent warps cost zero. `W_tot` sums these charges multiplied by `T_s`, across all blocks, sides, epochs and streams. This read-base weighting uses actual lengths, including for partial tiles.
* `C_tot = ∑_{s,e} R_s |Admit_{s,e}|`

Ratios use exact integer cross-products without intermediate rounding. All ceilings are inclusive. Reward is `1.0` only if every source, execution, causality, integrity and numerical check and all 78 ratio checks pass. Any failure gives `0.0`.

| Metric | Ratio | Pooled ceiling | Each regime |
|---|---:|---:|---:|
| Left executed work `L` | `F / N` | `0.0930` | `0.0945` |
| Right executed work `R` | `G / N` | `0.0930` | `0.0945` |
| Miss materialization `M` | `U_miss / (2V)` | `0.3980` | `0.4050` |
| Full cut imbalance `S` | `S_tot / N` | `0.0504` | `0.0512` |
| Wavefront overhead `W` | `W_tot / N` | `0.0930` | `0.0946` |
| Cache admissions `C` | `C_tot / (2V)` | `0.0153` | `0.0156` |

Arbitrary unrelated sequences and the smoke input need not admit those ratios. Smoke checks only compilation and interface framing.
