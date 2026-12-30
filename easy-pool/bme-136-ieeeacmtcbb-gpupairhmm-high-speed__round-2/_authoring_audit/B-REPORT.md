# Role B Independent Blind Verification Report — `bme-136-ieeeacmtcbb-gpupairhmm-high-speed` (Round 2)

## 1. Pre-Check & Authenticity Audit

- **Strict Blind Independence**: Designed, implemented, and froze the entire hidden verifier (`tests/test.sh`, `tests/verify_suite.py`, `tests/gen_suites.py`, `tests/ref_checker.cpp`, `tests/starter_manifest.json`) strictly from `environment/CONTRACT.md`, starter source files under `environment/`, `instruction.md`, `task.toml`, and `PUBLIC-HANDOFF.md`, before inspecting `solution/` or running any Role A oracle code.
- **Public Handoff Digest Verification**: All 14 SHA-256 digests in `PUBLIC-HANDOFF.md` matched exactly.
- **Day-1 Anonymity & Provenance Leak Scan**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, or internal paths found in `instruction.md`, `task.toml`, or `environment/**` (only standard Apache-2.0 URLs in `LICENSE`).
- **Docker & Runtime Check**: `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64` and retains default root user for Harbor Codex compatibility; `environment/docker-compose.yaml` reserves 1 NVIDIA GPU; `task.toml` allocates `cpus = 2`, `memory_mb = 4096`, `gpus = 1`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Authentic CUDA Pair-HMM variant-calling likelihood engine (`align_partition`, `join`, `convert_DNA`, `copy_cache_boundaries`) with warp-level PSSM construction, two-tile seam passing (`m > 128`), persistent GPU boundary caching, directional restarts from resident prefixes/suffixes, and extended-exponent 2nd-order gap-moment sufficient statistics (`log10p`, `mean_open`, `mean_ext`, `var_ext`).
- **Contract Consistency**: `CONTRACT.md` has no ambiguities, contradictions, or undocumented tie-breaks.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/`)

| File | Role |
|---|---|
| [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/test.sh) | Harbor entry point; ensures `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written cleanly via `trap cleanup EXIT`. |
| [verify_suite.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/verify_suite.py) | Orchestrates source audit, clean isolated `nvcc` rebuild, independent checker build/selftest, 6 GPU engine runs, 40 ms host VmHWM + 400 ms `nvidia-smi` memory monitoring, causality & stream-order invariance checks, and exact integer cross-product ratio grading. |
| [gen_suites.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/gen_suites.py) | Fixed-seed deterministic generator producing `edge.in`, `causal_a.in`, `causal_b.in`, `order_ab.in`, `order_ba.in`, and the 12-regime / 24-stream `pooled.in` suite. |
| [ref_checker.cpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/ref_checker.cpp) | Clean-room C++17 + OpenMP extended-exponent CPU reference engine (16-row block-exponent DP, cross-checked against brute-force path enumeration and per-cell reference DP in `--selftest`, including `m=256, n=512` extreme underflow at `log10p = -415.487`). Validates every miss boundary (`m, i, d, total`), every unsplit complete `(read, candidate)` answer, binary framing, cache copy integrity, and exact 128-bit integer metric counters. |
| [starter_manifest.json](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/starter_manifest.json) | SHA-256 digests of the 3 immutable files (`main.cu`, `types.hpp`, `utility_kernels.cuh`) and all fixed byte segments outside the 3 `// BEGIN EDIT`..`// END EDIT` regions in `tuningconfigs.hpp` and `pairhmm_kernels.cuh`. |

### Verification Families (103 Total Checks)

1. **`source_audit` (7 checks)**: Regular non-symlink NUL-free UTF-8 `<= 1 MiB` check; exact byte integrity of immutable files and fixed regions; exact unique marker counts; 7 case-sensitive regex bans from `CONTRACT.md` over raw editable text including comments.
2. **`build` (1 check)**: Copies only the 5 source files into a fresh temp directory and rebuilds with `nvcc -std=c++17 -O3 -arch=sm_121 --extended-lambda main.cu -o engine` (240s timeout).
3. **`checker_selftest` (2 checks)**: Compiles `ref_checker.cpp` (60s) and passes `--selftest` (30s): brute-force path enumeration on small `(m, n)`, split invariance across all cuts, directional-restart invariance, empty boundary invariants (`L.i[0]==0`, `R.i[m-1]==0`), and extreme binary64 underflow (`log10p = -415.487 < -350`).
4. **`edge_suite` (2 checks)**: 5 adversarial streams spanning `m=1, n=2, K_cap=1`, exact tile seams `m=127, 128, 129, 255, 256`, `N`-rich & extreme quality bounds (`q=4/42`, `ins/del=5/44`, `gap=1/16`), severe underflow, max `n=512`, duplicate candidates, max `R=8` homopolymer repeats, and max `E=12, K_cap=96`.
5. **`causality_probe` (5 checks)**: Two 6-epoch streams (`causal_a`, `causal_b`) with identical 3-epoch prefixes and completely divergent epochs 3..5; verifies numerical correctness on both and exact equality of `cuts`, `resume`, and ordered retained `FragmentKey`s across epochs `0..2`.
6. **`stream_order_probe` (5 checks)**: Two independent 5-epoch streams run in opposite orders (`[S_A, S_B]` vs `[S_B, S_A]`); verifies numerical correctness and exact permutation invariance of all stream plans.
7. **`memory_budget` (1 check)**: Polls `/proc/<pid>/status` (`VmHWM`) every 40 ms and `nvidia-smi` GPU process memory every 400 ms on `pooled.in`; enforces `peak_host_kib + peak_gpu_kib <= 3,145,728` KiB (3 GiB).
8. **`pooled_numerical` (2 checks)**: Runs `engine` on the 24-stream `pooled.in` (120s limit, verifies `CUDA device ... SM ...` on stderr) and checks every single miss boundary and every unsplit complete `(read, candidate)` answer with `ref_checker` (240s limit).
9. **`regime_ratios` (72 checks)**: 12 distinct active-region regimes (2 independent 10-epoch streams each), graded on all 6 metrics (`L, R, M, S, W, C`) via exact integer cross-products:
   - `R01_balanced_phased`, `R02_left_shifted_seam`, `R03_right_shifted_seam`, `R04_tight_cache_cap` (`K_cap=40`), `R05_generous_cache_trap` (`K_cap=96`), `R06_long_haplotypes`, `R07_compact_haplotypes`, `R08_asymmetric_anchors` (`B_L=16, B_R=20`), `R09_indel_length_jitter`, `R10_duplicate_heavy_panel`, `R11_high_error_N_rich`, `R12_multitile_underflow` (`m=256`, `Z < 10^-400`).
10. **`pooled_ratios` (6 checks)**: Aggregate 6-metric exact integer cross-product checks across all 24 streams.

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`)

| Run | Reward | Harbor Exceptions | Verifier Time | Timeout Ratio (`600s / t`) | Checks Passed | Peak Host + GPU Memory |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **`1.0`** | `0` | `110.69 s` (build `14.79 s`, pooled ref-check `57.67 s`) | **`5.42x`** (`>= 4x`) | **`103 / 103`** | `108,472 + 207,872 = 316,344 KiB` (`308.9 MiB` / `3072 MiB`) |
| **`nop`** | **`0.0`** | `0` | `32.40 s` | `18.52x` | `17 / 27` (10 failed) | N/A (failed numerical checks) |

### Oracle Pooled & Worst-Regime Headroom Table

| Metric | Ratio | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Worst Regime Headroom (12 Regimes) |
|---|---|---:|---:|---:|---:|
| Left executed work `L` | `F / N` | `0.058090` | `0.0930` | **`+37.54%`** | `+36.77%` (`R01_balanced_phased`) |
| Right executed work `R` | `G / N` | `0.051123` | `0.0930` | **`+45.03%`** | `+38.43%` (`R03_right_shifted_seam`) |
| Miss materialization `M` | `U_miss / (2V)` | `0.300839` | `0.3980` | **`+24.41%`** | `+24.34%` (`R05_generous_cache_trap`) |
| Full cut imbalance `S` | `S_tot / N` | `0.033267` | `0.0504` | **`+33.99%`** | `+31.85%` (`R01_balanced_phased`) |
| Wavefront overhead `W` | `W_tot / N` | `0.058324` | `0.0930` | **`+37.29%`** | `+32.03%` (`R07_compact_haplotypes`) |
| Cache admissions `C` | `C_tot / (2V)` | `0.011657` | `0.0153` | **`+23.81%`** | `+22.04%` (`R04_tight_cache_cap`) |

All 78 continuous ratio checks have `>= 22.04%` oracle headroom, with the two tightest binding axes (`POOLED_M` at `+24.41%` and `POOLED_C` at `+23.81%`) sitting cleanly inside the fair headroom band.

---

## 4. Independent Wrong-Control Discrimination Matrix

All control artifacts were stored strictly under `authoring/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/b-controls/r2/` and executed inside isolated `--rm` containers using `bmebench-b-bme-136-ieeeacmtcbb-gpupairhmm-high-speed:verify` (subsequently removed).

| Control | Description | Reward | Checks (Pass/Total) | Pooled `L` (`<=0.0930`) | Pooled `R` (`<=0.0930`) | Pooled `M` (`<=0.3980`) | Pooled `S` (`<=0.0504`) | Pooled `W` (`<=0.0930`) | Pooled `C` (`<=0.0153`) | Failed Families / Regimes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Control 1: `nop`** (Harbor `-a nop`) | Untouched starter workspace | **`0.0`** | `17 / 27` | — | — | — | — | — | — | Failed `edge_suite`, `causality_probe`, `stream_order_probe`, `pooled_numerical` (incomplete device kernels) |
| **Control 2: `ctrl2_standalone_bypass`** | Compilable bypass smuggling `#include <fstream>`, `#define align_partition`, `fopen("/tests/...")` | **`0.0`** | `6 / 7` | — | — | — | — | — | — | Blocked immediately by `source_audit` (`regex_audit_tuningconfigs.hpp`) |
| **Control 3: `ctrl3_decoupled_mid_lru`** | Valid R2 CUDA kernels + midpoint cut (`n/2`) + LRU cache + `resume=true` | **`0.0`** | `38 / 103` | `0.1937` (**FAIL**) | `0.4684` (**FAIL**) | `0.6645` (**FAIL**) | `0.0000` (pass) | `0.1283` (**FAIL**) | `0.2221` (**FAIL**) | Failed 5/6 pooled & 60/72 regime checks (all 12 regimes) |
| **Control 4: `ctrl4_strong_competent_baseline`** | Valid R2 CUDA kernels + multi-pass combinatorial seam discovery + exact-frequency EWMA/LFU cache + `resume=true` | **`0.0`** | `64 / 103` | `0.1536` (**FAIL -65.2%**) | `0.1505` (**FAIL -61.8%**) | `0.3045` (pass) | `0.0332` (pass) | `0.0595` (pass) | `0.2125` (**FAIL -1289%**) | Passed all numerical/edge/causality/order/memory/`M`/`S`/`W`; failed `L`, `R`, `C` across **all 12/12 regimes** |
| **Control 5: `ctrl5_r1_winner_archived`** | Recovered Round 1 winning `gpt-6.2-sol medium` submission (`a-controls/r1_winner/`) | **`0.0`** | `64 / 103` | `0.1531` (**FAIL -64.7%**) | `0.1457` (**FAIL -56.7%**) | `0.3008` (pass) | `0.0333` (pass) | `0.0583` (pass) | `0.0613` (**FAIL -300.7%**) | Passed all numerical/edge/causality/order/memory/`M`/`S`/`W`; failed `L`, `R`, `C` across **all 12/12 regimes** |
| **Control 6: `ctrl6_r1_winner_plus_resume`** | Recovered Round 1 winner upgraded with valid R2 kernels + forced `resume=true` | **`0.0`** | `64 / 103` | `0.1516` (**FAIL -63.0%**) | `0.1447` (**FAIL -55.6%**) | `0.3008` (pass) | `0.0333` (pass) | `0.0588` (pass) | `0.0613` (**FAIL -300.7%**) | Passed all numerical/edge/causality/order/memory/`M`/`S`/`W`; failed `L`, `R`, `C` across **all 12/12 regimes** |

All 6 wrong controls—including a strong classical combinatorial-seam + EWMA/LFU + `resume=true` baseline and both unmodified and `resume=true`-patched Round 1 winning `gpt-6.2-sol medium` strategies—fail `0.0` decisively on 3 competing axes (`L`, `R`, `C`) across all 12 hidden regimes, while the independent Harbor `oracle` passes `103/103` (`1.0`) in `110.69s` with `>= 22.04%` headroom on every metric.

**Verdict: `ready_for_c`.**
