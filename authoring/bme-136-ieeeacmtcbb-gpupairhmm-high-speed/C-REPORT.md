# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-136-ieeeacmtcbb-gpupairhmm-high-speed` (Round 2)

**Verdict:** `ready_for_luna` | **Score:** `96 / 100` | **Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)

| Check | Status | Evidence |
|---|---|---|
| Publication year | **PASS** | `seed_spec.json` records `pub_year = 2026` (`IEEE/ACM TCBB`, DOI `10.1109/tcbbio.2026.3657252`). |
| Full-text `paper.txt` (`>= 14,000` chars) | **PASS** | `authoring/.../paper.txt` resolves to a readable UTF-8 text file of **42,233 chars** (`42,725` bytes). |
| Valid `paper.pdf` | **PASS** | `authoring/.../paper.pdf` resolves to a valid PDF (`%PDF-1.5`, `3,426,847` bytes). |
| `PROVENANCE.md` section-to-code mapping | **PASS** | Maps concrete paper sections/figures/equations (II.A Fig 1 Eqs 1–3; II.A Eq 4 & III.B; II.B/III.A–B Fig 2; III.A/III.C Fig 3; IV.A–C Eq 5 Fig 4 Tables I–II) to exact pinned upstream files/lines (`pairhmm_kernels.cuh`, `utility_kernels.cuh`, `tuningconfigs.hpp`, `gpuworker.cuh`, `benchmark_peakperformance.cu`) and clearly delineates Round 1 & Round 2 benchmark extensions. |
| `upstream-repo/` pinned `head_sha` | **PASS** | `git rev-parse HEAD` returns `3965d2d3313682532ebb53cceec4876cb4da7b24`, matching `seed_spec.json` exactly. |
| Substantive source-code integration on critical path | **PASS** | `environment/tuningconfigs.hpp`, `environment/pairhmm_kernels.cuh`, and `environment/utility_kernels.cuh` directly integrate upstream `AlignmentThreadLayout`, `PairHMMKernelConfig`, `LambdaArray`, `Coefficients`, `group_reduce_broadcast`, `construct_PSSM_warp_coalesced`, and `convert_DNA` inside the mandatory `nvcc`-compiled CUDA execution pipeline. Role B proved `ctrl2_standalone_bypass == 0.0` (blocked immediately by `source_audit`). |

---

## 2. Day-1 Anonymity & Zero Provenance / PII Leak Audit (PASS)

- **Agent-visible provenance scan** (`instruction.md`, `task.toml`, `environment/**`; no task-root `README.md`): Zero matches for `gpupairhmm`, author names (`Schmidt`, `Kallenborn`, `Wichmann`, `Chacon`, `Hundt`), `asbschmidt`, `TCBB`, `tcbbio`, `3657252`, `2411.11547`, `arXiv`, `bioRxiv`, `DOI`, or `github.com`/`gitlab.com`. The only URLs in `environment/` are the two standard Apache-2.0 license URLs inside `environment/LICENSE`.
- **Full task directory PII / infra / mirror scan** (`tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/**`): Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, `gpus = 1`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Runtime Gate (PASS)

- **Authentic Biomedical Engineering Computation**: Implements a genuine CUDA Pair-HMM variant-calling likelihood & second-order gap-moment engine (`align_partition`, `join`, `convert_DNA`, `copy_cache_boundaries`) compiled cleanly with `nvcc -std=c++17 -O3 -arch=sm_121 --extended-lambda`. Exercises warp-coalesced PSSM construction, two-tile read sweeps (`m <= 256`) with explicit inter-tile device seam exchange, extended-exponent arithmetic preventing binary64 underflow (`log10p = -415.487`), persistent device boundary caching with directional restarts (`d(u) > 0`), and causal multi-epoch active-region panel planning.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64` and retains default root user.
  - `environment/docker-compose.yaml` reserves 1 NVIDIA GPU cleanly.
  - Peak combined host + GPU memory on the full 24-stream pooled suite is `108,472 + 207,872 = 316,344 KiB` (`308.9 MiB`, 10.1% of the `3 GiB` ceiling).
  - 100% offline and deterministic (fixed seeds in `tests/gen_suites.py`; zero network access).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **Anti-Shortcut & No Recipe Leak**: `environment/CONTRACT.md` specifies exact mathematical definitions, CUDA interfaces, binary framing, and grading formulas/ceilings without leaking the planning algorithm (e.g., proactive anchor checkpointing via intentional single-candidate cut sacrifices for future directional restarts, component-based bipartite seam discovery, or dormancy hysteresis). Not a self-fuzzable exact-output puzzle or convex KKT problem.
- **Oracle Integrity**: `solution/solve.sh` invokes `solution/install.py` to populate only the 3 `// BEGIN EDIT`..`// END EDIT` blocks in `pairhmm_kernels.cuh` and `tuningconfigs.hpp` with clean C++17/CUDA code (`state.inc`, `join.inc`, `plan.inc`); zero `/tests/` access, zero bypasses, and exact match to `tests/starter_manifest.json`.
- **Fair Headroom**: Across all 78 continuous ratio checks (6 pooled + 72 per-regime), oracle headroom ranges from **`+22.04%`** (`R04_tight_cache_cap_C`) to **`+45.03%`** (`POOLED_R`), well above the `>= 15%` fairness requirement, with zero flaky host-load microbenchmarks.
- **Strong Baseline & Round-1 Winner Discrimination**: Independently verified from `authoring/.../b-controls/r2/**/results.json`:
  - `nop` (Harbor): **`0.0`** (`17/27`, fails all numerical checks).
  - `ctrl2_standalone_bypass`: **`0.0`** (`6/7`, blocked by `source_audit` regex `[0]`).
  - `ctrl3_decoupled_mid_lru`: **`0.0`** (`38/103`, fails 5/6 pooled & 60/72 regime checks).
  - `ctrl4_strong_competent_baseline` (valid R2 kernels + combinatorial seam discovery + EWMA/LFU + `resume=true`): **`0.0`** (`64/103`, passes all numerical/edge/causality/order/memory/`M`/`S`/`W` checks, fails `L=0.1536`, `R=0.1505`, `C=0.2125` across **all 12/12 regimes**).
  - `ctrl5_r1_winner_archived` (Round 1 winning `gpt-6.2-sol medium` submission): **`0.0`** (`64/103`, fails `L=0.1531`, `R=0.1457`, `C=0.0613` across **all 12/12 regimes**).
  - `ctrl6_r1_winner_plus_resume` (Round 1 winner patched with R2 kernels + `resume=true`): **`0.0`** (`64/103`, fails `L=0.1516`, `R=0.1447`, `C=0.0613` across **all 12/12 regimes**).

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

Both Harbor 0.28.0 verification runs under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` executed **strictly after** the final task file modification (`2026-12-30 12:25:43` for `tests/ref_checker.cpp`), confirming exact currency:

| Job Directory | Timestamp | `reward.txt` | `exception_info` | `results.json` Summary |
|---|---|---:|---|---|
| `bme-136-ieeeacmtcbb-gpupairhmm-high-speed-oracle` | `12:36:43 – 12:38:58` | **`1.0`** | `null` | `103 / 103` passed across all 10 mandatory families (`source_audit`, `build`, `checker_selftest`, `edge_suite`, `causality_probe`, `stream_order_probe`, `pooled_numerical`, `memory_budget`, `regime_ratios`, `pooled_ratios`); build `14.79s`, pooled ref-check `57.67s`, total ~`110.7s` (`5.42x` margin under `600s`). |
| `bme-136-ieeeacmtcbb-gpupairhmm-high-speed-nop` | `12:39:04 – 12:39:58` | **`0.0`** | `null` | `17 / 27` passed (10 failed on incomplete device kernels across edge, causality, stream-order, and pooled checks). |

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Source Audit & Manifest Integrity (`tests/verify_suite.py` + `tests/starter_manifest.json`)**: All 7 case-sensitive regexes in `AUDIT_REGEXES`, the `1 MiB` regular-file/UTF-8/NUL-free rules, and exact fixed-segment SHA-256 verification match `CONTRACT.md` verbatim. Re-verified `starter_manifest.json` hashes directly against current `environment/` files (5/5 exact matches).
2. **Extended-Exponent Tolerance & Pair-HMM Recurrence (`tests/ref_checker.cpp`)**: `check_weight_tol` and `check_answer_tol` implement the exact `CONTRACT.md` rules (`|exp| <= 100000`, `p in [0.5, 1.0)` normalization via `frexp`, `|xn.exp - y.exp| <= 1`, `1e-7` relative on `p`, `1e-250 + 1e-7 * yv` on `o, e, e2`, `1e-7` abs on `log10p/mean_open/mean_ext`, `1e-6` abs on `var_ext`). `brute_dfs` uses destination-read-index probabilities (including `D` moves) and `--selftest` cross-validates both small brute-force cases and extreme binary64 underflow (`m=256, n=512`, `log10p = -415.487`).
3. **Six Metrics, Wavefront Schedule & Exact Integer Cross-Products (`tests/ref_checker.cpp` + `tests/verify_suite.py` + `tests/gen_suites.py`)**: Verified `N, F, G, U_miss, V, S_tot, W_tot, C_tot` (including exact `wavefront_charge` 4-warp descending `a(u)` grouping, `Admit = Cache_e \ Cache_{e-1}` readmission counting, and exact integer cross-products against all 6 pooled ceilings `0.0930, 0.0930, 0.3980, 0.0504, 0.0930, 0.0153` and 6 regime ceilings `0.0945, 0.0945, 0.4050, 0.0512, 0.0946, 0.0156`). Verified all generated suites in `gen_suites.py` strictly respect `CONTRACT.md` sequence/quality/capacity bounds.

---

## Final Decision

All hard gates pass with zero defects. Approving **`ready_for_luna`** with score **`96 / 100`**.
