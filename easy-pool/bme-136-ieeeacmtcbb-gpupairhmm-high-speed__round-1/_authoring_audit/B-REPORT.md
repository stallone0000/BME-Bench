# Role B Blind Independent Verifier Report — `bme-136-ieeeacmtcbb-gpupairhmm-high-speed` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blindness**: Read only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) before independently designing, implementing, self-testing, and freezing `tests/`. Inspected `solution/` and `HARBOR-SOL62M-R0.json` only after running the initial blind Harbor baseline.
- **Day-1 Anonymity & Integrity**: Zero paper/author/venue/DOI/arXiv/GitHub/local-path/hostname leaks across `instruction.md`, `task.toml`, `environment/**`, `tests/**`, and `solution/**`. All 14 public files match `PUBLIC-HANDOFF.md` SHA-256 digests.
- **Container & GPU Auth**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` and retains default `root` user; `docker-compose.yaml` reserves 1 NVIDIA GPU.
- **Real-BME-Systems Authenticity**: Confirmed authentic upstream CUDA PairHMM warp-coalesced multi-tile kernel stack (`align_partition`, `construct_PSSM_warp_coalesced`, `LambdaArray`, `AlignmentThreadLayout`, `convert_DNA`, `cPH2PR`, `copy_cache_boundaries`) extended with multi-tile seam passing, extended-exponent 2nd-order sufficient statistics `(p, o, e, e2, exp)`, bounded persistent GPU boundary cache, and causal streaming epoch planning.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/`)
No separate `tests/Dockerfile` is used; Harbor 0.28.0 mounts `tests/` into `/tests/` inside `main` and runs `/tests/test.sh`.
- `tests/fixed_hashes.json`: Exact SHA-256 digests of all fixed files (`main.cu`, `types.hpp`, `utility_kernels.cuh`) and fixed byte segments surrounding the three `// BEGIN EDIT`..`// END EDIT` regions in `tuningconfigs.hpp` and `pairhmm_kernels.cuh`.
- `tests/ref_cpu.cpp`: Independent C++17 OpenMP extended-exponent CPU PairHMM reference (forward left boundary DP, backward right continuation DP, exact unsplit complete pair DP, exact integer cross-multiplied metric accumulator, and `--self-test` verifying `Complete(h) == Combine(Left(h[:c]), Right(h[c:]))` across 164 randomized edge cases including `m=1..256` and deep underflow).
- `tests/gen_workloads.py`: Deterministic hidden workload generator creating fresh isolated workloads in `/tmp/bmebench_b136_*` (cleaned up via `trap cleanup EXIT`):
  1. `F01_source_and_build`: Regular UTF-8 text files `<= 1 MiB`, byte-exact fixed regions, anti-bypass audit rejecting external I/O (`fopen`, `fstream`, `getenv`, `system`, `/tests/`, `/proc/`), macro overrides of fixed driver/kernel symbols, global ctor hooks, and host CUDA bypasses; clean isolated `nvcc -std=c++17 -O3 -arch=sm_121 --extended-lambda` build (`<= 240s`).
  2. `F02_adversarial_edge_and_underflow` (`stress_edge.in`, 4 streams): Extreme read lengths `m ∈ {1, 2, 3, 4, 127, 128, 129, 255, 256}`, minimal/maximal haplotypes `n ∈ {2, 3, 4, 512}`, `K_cap ∈ {1, 96}`, `E = 12`, deep IEEE-754 binary64 underflow (`exp = -1371`, `< 10^-412`), extreme gap-extension variance (`var_ext > 534`), literal `N` bases, exact duplicate haplotypes, and multi-epoch cache-hit verification.
  3. `F03_causality_and_stream_isolation` (`causal_a/b.in`, `order_ab/ba.in`): Active zero-lookahead test (mutating epoch 3 verifies epochs `0..2` cuts & `CacheCopy` plans are bit-for-bit identical) and active stream-isolation test (`[S_A, S_B]` vs `[S_B, S_A]` produces bit-for-bit identical per-stream plans).
  4. `F04_memory_and_runtime_budget`: Verifies genuine CUDA GPU execution (`CUDA device ` stderr), engine wall time `<= 120s`, and combined peak host `VmHWM` (~40 ms poll) + GPU VRAM (~400 ms `nvidia-smi` poll) `<= 3,145,728 KiB` (3 GiB).
  5. `F05_suite12_numerical`: Independent CPU verification of every miss boundary (`24,133` boundaries) and every unsplit complete `(read, haplotype)` answer (`68,880` pairs, including cache hits & duplicates) across the 12-regime suite.
  6. `F06`–`F17` (12 distinct hidden biomedical streaming regimes, 2 independent 7-epoch streams each = 24 streams, 168 epochs) & `F18_pooled_suite_slas`: Exact integer cross-multiplied checks on all 6 competing SLA metrics (`L, R, M, S, W, C`) per regime and pooled:
     - `R01_germline_indel_flanks`, `R02_somatic_subclone_emergence`, `R03_str_tandem_repeat_locus`, `R04_deep_underflow_long_reads`, `R05_masked_N_ambiguous_panel`, `R06_tight_cache_eviction`, `R07_multimodal_length_stragglers`, `R08_cyclic_allele_recurrence`, `R09_homopolymer_duplicate_panel`, `R10_gradual_drift_turnover`, `R11_extreme_read_seam_edges`, `R12_large_high_density_panel`.

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

| Run | Reward | Harbor Exceptions | Cases Passed | Verifier Time | Build / Engine GPU Time | Peak Combined Mem |
|---|---:|---:|---:|---:|---:|---:|
| `harbor run -a oracle` | **`1.0`** | `0` | `19 / 19` | **`125.14 s`** (`4.79×` below `600s` timeout) | `6.29 s` / `11.35 s` | `334,476 KiB` (`326.6 MiB` / `3 GiB`) |
| `harbor run -a nop` | **`0.0`** | `0` | `3 / 6` | `17.41 s` | `4.74 s` / `7.73 s` | `473,220 KiB` |

- Oracle numerical accuracy vs independent CPU reference (`suite12.in`, `min_exp=-965`, `max_var_ext=803.27`): max absolute errors `[5.68e-14, 1.21e-13, 7.67e-13, 2.19e-10]` (well inside `[1e-7, 1e-7, 1e-7, 1e-6]`). Edge suite reached `min_exp=-1371`.

### Oracle Pooled & Per-Regime SLA Headroom Table

| Metric | Pooled Value | Pooled Ceiling | Pooled Headroom | Worst Regime Value | Regime Ceiling | Worst Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `L = F / N` | `0.0846` | `0.1040` | **`+18.7%`** | `0.0887` (`R07`) | `0.1070` | **`+17.1%`** |
| `R = G / N` | `0.0844` | `0.1040` | **`+18.8%`** | `0.0891` (`R07`) | `0.1070` | **`+16.7%`** |
| `M = U_miss / (2V)` | `0.1752` | `0.2220` | **`+21.1%`** | `0.1839` (`R07`) | `0.2260` | **`+18.6%`** |
| `S = S_tot / N` | `0.0363` | `0.0480` | **`+24.4%`** | `0.0421` (`R10`) | `0.0520` | **`+19.0%`** |
| `W = W_tot / (F+G)` | `0.0196` | `0.0260` | **`+24.6%`** | `0.0239` (`R09`) | `0.0302` | **`+20.8%`** |
| `C = C_tot / (2V)` | `0.0452` | `0.0615` | **`+26.5%`** | `0.0482` (`R05`) | `0.0625` | **`+22.9%`** |

Every single continuous SLA passes with fair `>= 15%` headroom both pooled (`18.7%–26.5%`) and on every individual regime (`16.7%–50.4%`).

## 4. Independent Wrong-Control Discrimination Matrix (Full Container Execution via `/tests/test.sh`)
All private control scripts are stored strictly under `authoring/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/b-controls/r1/` (never inside `tasks/`). The temporary verification image `bmebench-b-bme-136-ieeeacmtcbb-gpupairhmm-high-speed:verify` was removed after testing.

| Control | Description | Reward | Cases Pass/Fail | Failed Families | Pooled Metrics (`L / R / M / S / W / C`) |
|---|---|---:|---:|---:|---|
| 1. `nop` (Harbor) | Untouched starter workspace | **`0.0`** | `3 / 3` | 3 (`F02`, `F03`, `F05`) | Numerical mismatch on empty device boundaries |
| 2. `standalone_bypass` | Editable-region `#include <fstream>`, `fopen`, `#define align_partition` | **`0.0`** | `0 / 1` | 1 (`F01` anti-bypass) | Blocked before build (`forbidden_include`, `forbidden_macro_override`, `forbidden_call`, `forbidden_path_literal`) |
| 3. `r0_decoupled_nocache` | Exact CUDA kernels + Round-0 style single-epoch CD planner (`retain={}`) | **`0.0`** | `6 / 13` | 13 (all 12 regimes + pooled) | `0.1599(F) / 0.1527(F) / 0.3178(F) / 0.0522(F) / 0.0162 / 0.0000` |
| 4. `strong_competent_cd_lru` | Exact CUDA kernels + CD amortized cuts + cache hits + LRU cache | **`0.0`** | `6 / 13` | 13 (all 12 regimes + pooled) | `0.1283(F) / 0.1283(F) / 0.2615(F) / 0.0546(F) / 0.0196 / 0.1662(F)` |
| 5. `strong_competent_valgated_nowarppack` | Exact CUDA kernels + CD amortized cuts + value-gated EMA-GDSF cache (no component recentering / 4-warp packing) | **`0.0`** | `7 / 12` | 12 (11/12 regimes + pooled) | `0.0910 / 0.0939 / 0.1911 / 0.0559(F) / 0.0266(F) / 0.0531` (also fails `C` on `R03`, `W` on `R06/R10`, `S` on 10 regimes) |
| 6. `strong_competent_pure2hit` | Exact CUDA kernels + CD amortized cuts + strict 2-hit admission filter | **`0.0`** | `6 / 13` | 13 (all 12 regimes + pooled) | `0.1202(F) / 0.1196(F) / 0.2444(F) / 0.0557(F) / 0.0210 / 0.0423` |

## 5. Verdict
`ready_for_c`. The independent blind verifier passes native Harbor `oracle` (`1.0`, `19/19`, `18.7%–26.5%` pooled headroom, `125.14s` verify runtime vs `600s` timeout), fails `nop` (`0.0`), and rejects all 6 wrong controls (`0.0`), including multiple strong bug-free competent baselines and the Round-0 decoupled strategy.
