# Role B Blind Independent Grader & Verification Report — `bme-223-naturecommun-cell-cycle-dependent` (Round 1)

## 1. Blind Pre-Check, Authenticity & Day-1 Anonymity Audit

- **Strict Blind Protocol**: Designed, calibrated, and froze the entire hidden verification suite (`tests/grader.cpp`, `tests/test.sh`, `tests/clean_main.cpp`, `tests/clean_path.hpp`) reading **only** agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **SHA-256 Manifest**: All 10 files listed in `PUBLIC-HANDOFF.md` matched their published SHA-256 digests exactly.
- **Day-1 Anonymity**: Scanned `instruction.md`, `task.toml`, `environment/**`, and `tests/**` — zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, shared path, or mirror leaks; zero symlinks or archives.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default root user (Harbor Codex compatible), and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed authentic C++17 computational systems biology / cancer genomics derivative-chromosome engine (`path.hpp`: `breakpoint`, `adjacency`, `path`, `update_path_by_adj`, `get_derivative_genome`). Note that `joins` is local to `main()` and never passed to `infer(const Genome&)`, making it impossible to bypass the upstream graph decomposition in `path.hpp`.
- **Contract Consistency**: Verified `CONTRACT.md` for ambiguities, edge cases (increasing/decreasing centromeric traversal, `b=0` proximal boundaries, empty centromeric arm pieces, multi-interval prefixes, 64-bit arm lengths, `u=2` vs `u=1` binomial acentrics, `(e, l)` phase pairs, global `H` swap between `B_2` and `A_3`, log-depth late assay with 1-copy background, and 35 ceiling cells). Zero ambiguities or contradictions found.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files in `tasks/bme-223-naturecommun-cell-cycle-dependent/tests/`:
- `test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint; compiles candidate in a clean temp directory with `g++ -O3 -std=c++17 main.cpp genome.cpp -o evaluate`, runs each panel in an isolated working directory with exact `RLIMIT_AS = 2 GiB`, `RLIMIT_FSIZE = 64 MiB`, and `65 s` wall limit, handles crashes/timeouts cleanly, cleans up temp files via `trap cleanup EXIT`, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `grader.cpp`: Standalone deterministic C++17 generator and scorer implementing all 6 contract panels (`2,000` calls each, `12,000` scored calls total) plus a 10-call adversarial boundary/stress suite, verifying exact row counts, row lengths, finiteness, `[0, 1]` bounds, row sums within `1e-7`, byte-identical stdout repeatability on `Translocation relay`, and all 35 inclusive ceiling cells with zero slack.
- `clean_main.cpp`, `clean_path.hpp`: Byte-identical reference copies of `environment/main.cpp` and `environment/path.hpp` used to reject driver/header tampering.

### Verification Families (9 Families, 45 Mandatory Cases)

1. **`integrity_and_build` (2 cases)**: Regular-file and `<= 1 MiB` size checks, byte-identical `main.cpp` & `path.hpp`, clean isolated `g++ -O3 -std=c++17` build.
2. **`boundary_and_stability` (1 case)**: 10 adversarial edge calls covering minimum/maximum domain bounds (`q2,q3 in {15,80}`, `flip/phase_switch in {0.1,0.5}`, `swap_prior in {0.2,0.8}`, `st,sc in {0.05,20}`), proximal boundary sites (`b=0` increasing & decreasing), empty centromeric arm pieces (`hi==last` and `lo==first`), multi-interval bridge prefixes (`k_cent=1`), 64-bit arm lengths exceeding `2^31 - 1` (`>2.7e9 bp` across 3 fold-backs), `C=7` non-sorted autosomes with `W=200` windows and `56` sites, 3-interval inverted circle + 0-telomere linear acentric, and 10-sigma outlier numerical stability.
3. **`inversions` (6 cases)**: 2,000 calls emphasizing 3-cycle fold-back inversions (`R + reverse(V)`), decreasing centromeric & arm traversals, inverted junctions, and multi-subwindow arm probes.
4. **`translocation_relay` (7 cases)**: 2,000 calls of 3–4 chromosome translocation chains with heterogeneous contrast SNR relaying phase and dosage constraints across chromosomes, **plus** a fresh second process invocation asserting byte-identical stdout.
5. **`homolog_cancellation` (6 cases)**: 2,000 calls with aligned active-active homolog co-occupancy in shared windows, sharp late contrast + uncertain early contrast + high `phase_switch`, requiring joint `(path_0, path_1, e, l)` backward propagation from `B_2` and `A_3`.
6. **`circles` (6 cases)**: 2,000 calls with multiple single-interval (`join(2i, 2i+1)`) and multi-interval inverted G1 circles (`u=1`, 35 states) alongside linear acentrics (`u=2`, 10 states) and bridges.
7. **`multiple_chromosomes` (6 cases)**: 2,000 calls with 4–6 chromosomes (up to 250M bp, including 64-bit fold-back stress calls) and ambiguous `swap_prior in [0.35, 0.65]` requiring global `H` pooling across all chromosomes.
8. **`mixed` (6 cases)**: 2,000 calls combining all mechanisms (translocations, inversions, partial-interval straddling windows, proximal boundaries, 0- and 1-telomere linear acentrics, single/multi-interval circles, 64-bit lengths).
9. **`pooled` (5 cases)**: Equal-weight average across all 6 panels checked against the 5 pooled ceilings with zero slack.

---

## 3. Mandatory Discrimination Controls (5 Independent Wrong Controls)

All control sources and outputs are stored privately in `authoring/bme-223-naturecommun-cell-cycle-dependent/b-controls/` (never inside `tasks/`).

| Control | Description | Pass / Total | Failed Families | Reward |
|---|---|---:|---|---:|
| `ctrl1_nop` | Untouched starter `/workspace/genome.cpp` (returns `{}`) | `2 / 45` | 8/9 (`boundary_and_stability` + all 7 scored) | **0.0** |
| `ctrl2_bypass` | Standalone bypass tampering with `main.cpp` to skip `path.hpp` | `0 / 45` | 9/9 (rejected immediately at `file_checks`) | **0.0** |
| `ctrl3_decoupled` | Tandem duplication (`U V V` instead of `U V rev(V)`), fixed `H=0`, decoupled updates | `10 / 45` | 7/9 (fails all 35 ceiling cells; pooled Br `0.9167`, Lin `0.4798`, Cir `0.7287`, Ph `0.2572`, Dos `1.1363`) | **0.0** |
| `ctrl4_strong_mfvi` | **Strong Competent Baseline**: 100% bug-free exact 3-division physics (`reverse(V)`, 64-bit, `u=2`/`u=1`, partial overlaps, exact early/late Gaussian likelihoods, exact ELBO-weighted global `H` mixture) + 25-iter damped Mean-Field Coordinate Ascent VI | `26 / 45` | **7/9** (all 7 scored families! Fails 19/35 ceiling cells: all 5 cells on `homolog_cancellation` [`-22.8%` to `-294.1%`], 3 on `inversions`, 2 on `translocation_relay`, 2 on `circles`, 2 on `multiple_chromosomes`, 2 on `mixed`, and 3 on `pooled` [`Lin -7.8%`, `Ph -12.9%`, `Dos -63.4%`]) | **0.0** |
| `ctrl5_r0_1div` | **Archived Round-0 Winning Strategy** (exact 1-division `A_1/B_1` inference lifted via Markov prior to cycles 2–3 and `l\|e`, ignoring late `B_2/A_3` & `H`) | `10 / 45` | 7/9 (fails all 35 ceiling cells; pooled Br `0.8468`, Lin `0.5169`, Cir `0.7643`, Ph `0.5735`, Dos `0.7633`) | **0.0** |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table

- **Harbor `oracle`**: `reward.txt = 1.0`, `45 / 45` passed, `0` exceptions, total job time `33 s`, verifier duration **`19.66 s`** (vs `verifier.timeout_sec = 600.0 s` → **`30.5×` timeout margin**, well above `>= 4×`).
- **Harbor `nop`**: `reward.txt = 0.0`, `2 / 45` passed, `0` exceptions, verifier duration `9.15 s`.
- **Independent Exact Cross-Verification**: Our completely blind independent Junction Tree solver (`exact_ref.cpp`) agreed with Role A's Harbor oracle to **`0.00e+00`** max absolute difference across all 35 cells (all 12,000 calls)!
- **Headroom Summary**: Minimum headroom across all 35 cells is **`16.69%`** (`>= 15%` everywhere); all 28 Brier cells sit cleanly in the **`16.69%–24.67%`** sweet spot.

| Scope | Metric | Harbor Oracle | Blind Exact Ref | Strong MFVI Ctrl | Contract Ceiling | Oracle Headroom |
|---|---|---:|---:|---:|---:|---:|
| **Pooled** | Bridge | 0.3340 | 0.3340 | 0.4150 | 0.4174 | **19.99%** |
| **Pooled** | Linear | 0.1889 | 0.1889 | **0.2543 (FAIL)** | 0.2358 | **19.87%** |
| **Pooled** | Circle | 0.3867 | 0.3867 | 0.4409 | 0.4711 | **17.91%** |
| **Pooled** | Phase pair | 0.1592 | 0.1592 | **0.2247 (FAIL)** | 0.1991 | **20.02%** |
| **Pooled** | Dosage | 0.0706 | 0.0706 | **0.1832 (FAIL)** | 0.1121 | **37.04%** |
| Inversions | Bridge | 0.3041 | 0.3041 | 0.3527 | 0.3929 | **22.61%** |
| Inversions | Linear | 0.1876 | 0.1876 | **0.2680 (FAIL)** | 0.2317 | **19.04%** |
| Inversions | Circle | 0.4480 | 0.4480 | 0.4798 | 0.5377 | **16.69%** |
| Inversions | Phase pair | 0.1444 | 0.1444 | **0.1870 (FAIL)** | 0.1825 | **20.88%** |
| Inversions | Dosage | 0.0674 | 0.0674 | **0.1622 (FAIL)** | 0.0959 | **29.69%** |
| Translocation relay | Bridge | 0.4248 | 0.4248 | 0.4864 | 0.5455 | **22.13%** |
| Translocation relay | Linear | 0.2313 | 0.2313 | 0.2789 | 0.2992 | **22.70%** |
| Translocation relay | Circle | 0.4128 | 0.4128 | 0.4524 | 0.5291 | **21.97%** |
| Translocation relay | Phase pair | 0.1189 | 0.1189 | **0.1790 (FAIL)** | 0.1520 | **21.75%** |
| Translocation relay | Dosage | 0.1142 | 0.1142 | **0.2372 (FAIL)** | 0.1958 | **41.69%** |
| Homolog cancellation | Bridge | 0.2292 | 0.2292 | **0.3829 (FAIL)** | 0.3040 | **24.62%** |
| Homolog cancellation | Linear | 0.1117 | 0.1117 | **0.2355 (FAIL)** | 0.1402 | **20.36%** |
| Homolog cancellation | Circle | 0.2296 | 0.2296 | **0.3489 (FAIL)** | 0.2842 | **19.23%** |
| Homolog cancellation | Phase pair | 0.2561 | 0.2561 | **0.3808 (FAIL)** | 0.3080 | **16.84%** |
| Homolog cancellation | Dosage | 0.0380 | 0.0380 | **0.1892 (FAIL)** | 0.0480 | **20.80%** |
| Circles | Bridge | 0.3789 | 0.3789 | 0.4496 | 0.4722 | **19.76%** |
| Circles | Linear | 0.2124 | 0.2124 | 0.2613 | 0.2634 | **19.38%** |
| Circles | Circle | 0.3988 | 0.3988 | 0.4397 | 0.4971 | **19.78%** |
| Circles | Phase pair | 0.1330 | 0.1330 | **0.1882 (FAIL)** | 0.1766 | **24.67%** |
| Circles | Dosage | 0.0912 | 0.0912 | **0.1818 (FAIL)** | 0.1298 | **29.71%** |
| Multiple chromosomes | Bridge | 0.3547 | 0.3547 | 0.4415 | 0.4418 | **19.71%** |
| Multiple chromosomes | Linear | 0.2113 | 0.2113 | 0.2606 | 0.2680 | **21.17%** |
| Multiple chromosomes | Circle | 0.4881 | 0.4881 | 0.5410 | 0.5930 | **17.69%** |
| Multiple chromosomes | Phase pair | 0.1575 | 0.1575 | **0.2252 (FAIL)** | 0.2073 | **24.01%** |
| Multiple chromosomes | Dosage | 0.0609 | 0.0609 | **0.1866 (FAIL)** | 0.1266 | **51.86%** |
| Mixed | Bridge | 0.3122 | 0.3122 | 0.3770 | 0.3889 | **19.73%** |
| Mixed | Linear | 0.1795 | 0.1795 | 0.2215 | 0.2350 | **23.62%** |
| Mixed | Circle | 0.3433 | 0.3433 | 0.3838 | 0.4311 | **20.37%** |
| Mixed | Phase pair | 0.1454 | 0.1454 | **0.1882 (FAIL)** | 0.1877 | **22.53%** |
| Mixed | Dosage | 0.0517 | 0.0517 | **0.1422 (FAIL)** | 0.0875 | **40.91%** |

*(Per-panel oracle wall times: `boundary_stress` 0.07s, `inversions` 0.78s, `translocation_relay` 2.13s + 2.28s repeat, `homolog_cancellation` 1.26s, `circles` 0.89s, `multiple_chromosomes` 1.89s, `mixed` 0.89s — all `<= 2.3 s` vs `65 s` panel limit.)*

## 5. Verdict

**`ready_for_c`** — All pre-checks, Day-1 anonymity checks, independent hidden verifier tests, 5 wrong-control discrimination gates (including strong MFVI baseline and archived Round-0 winning strategy), and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` baselines pass cleanly. Manual Docker verification image `bmebench-b-bme-223-naturecommun-cell-cycle-dependent:verify` has been removed with zero orphaned containers.
