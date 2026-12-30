# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-136-ieeeacmtcbb-gpupairhmm-high-speed` (Round 1)

**Verdict**: `ready_for_luna`  
**Score**: `97 / 100`  
**Defects**: `0`

---

## 1. Full-Text 2025–2026 Paper + Official Repo Grounding Check — **PASS**
- **Seed metadata** ([seed_spec.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/seed_spec.json)): `pub_year = 2026`, venue `IEEE/ACM TCBB`, DOI `10.1109/tcbbio.2026.3657252`, official repo `https://github.com/asbschmidt/gpupairhmm`, pinned `head_sha = 3965d2d3313682532ebb53cceec4876cb4da7b24`.
- **Local paper artifacts**:
  - `paper.pdf` exists and resolves cleanly (`PDF document, version 1.5`, 3.3 MiB).
  - `paper.txt` exists and resolves cleanly (`42,725` bytes, `>= 14,000` chars), containing the full text of *gpuPairHMM: High-speed Pair-HMM Forward Algorithm for DNA Variant Calling on GPUs*.
- **Upstream repository & provenance**:
  - `upstream-repo/` exists with exact `git rev-parse HEAD == 3965d2d3313682532ebb53cceec4876cb4da7b24` and clean working tree.
  - [PROVENANCE.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/PROVENANCE.md) maps concrete paper sections, figures, and equations (`II.A Fig 1 Eqs 1–3`, `II.A Eq 4 / III.B`, `II.B / III.A–B Fig 2`, `III.A / III.C Fig 3`, `IV.A–C Eq 5 Fig 4 Tables I–II`) directly to verified line ranges in `upstream-repo/{pairhmm_kernels.cuh, utility_kernels.cuh, tuningconfigs.hpp, gpuworker.cuh, benchmark_peakperformance.cu}`.
- **Critical-path source integration**:
  - Upstream CUDA components (`convert_DNA`, `LambdaArray`, `Coefficients`, `construct_PSSM_warp_coalesced`, `group_reduce_broadcast`, `AlignmentThreadLayout`, `PairHMMKernelConfig`, `cPH2PR`) are directly compiled and executed on the GPU in [main.cu](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/environment/main.cu), [pairhmm_kernels.cuh](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/environment/pairhmm_kernels.cuh), [utility_kernels.cuh](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/environment/utility_kernels.cuh), and [tuningconfigs.hpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/environment/tuningconfigs.hpp).
  - All fixed files and surrounding fixed byte segments match [fixed_hashes.json](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/fixed_hashes.json) bit-for-bit; `standalone_bypass` is blocked before compilation (`reward = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — **PASS**
- Exhaustive case-insensitive regex scan across all files under [tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed) (including `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`) for paper title, authors (`Schmidt`, `Kallenborn`, `Wichmann`, `Chacon`, `Hundt`), venue (`TCBB`, `tcbbio`), DOI (`10.1109`), arXiv/bioRxiv ID (`2411.11547`), GitHub/GitLab URLs (`asbschmidt`, `gpupairhmm`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and task ID (`bme-136`) returned **zero matches**.
- No `README.md` exists at the task root.
- [task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/task.toml) has `author_name = "BME-Bench"`, `gpus = 1`, and no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — **PASS**
- **Domain authenticity**: Executes authentic GPU-accelerated DNA variant-calling Pair-HMM multi-tile wavefront alignment on NVIDIA CUDA (`nvcc -std=c++17 -O3 -arch=sm_121 --extended-lambda`), extending the upstream kernel with:
  1. True 1-tile and 2-tile (`1 ≤ m ≤ 256`) forward and reversed-tile backward sweeps with explicit inter-tile device seam exchange (`Border* seam`);
  2. Extended-exponent second-order sufficient statistics (`Weight { p, o, e, e2, exp }`) preventing IEEE-754 underflow past `2^-1371` (`< 10^-412`) and recovering `{log10p, mean_open, mean_ext, var_ext}`;
  3. Causal multi-epoch active-region streaming with a physically allocated bounded GPU boundary cache (`copy_cache_boundaries`, `|Cache| ≤ K_cap`) and 4-warp miss scheduling.
- **Container & resource compliance**:
  - [Dockerfile](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/environment/Dockerfile) uses authorized `bmebench-base-compbio-gpu:arm64` and retains the default `root` user.
  - [docker-compose.yaml](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/environment/docker-compose.yaml) reserves 1 NVIDIA GPU cleanly.
  - Execution is 100% offline and deterministic. Observed oracle peak combined host + GPU memory is `334,476 KiB` (`326.6 MiB`), `9.4×` below the `3,145,728 KiB` (`3 GiB`) budget.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit — **PASS**
- **Anti-shortcut & no recipe leakage**: [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/environment/CONTRACT.md) clearly specifies the mathematical model, extended-exponent semantics, multi-tile CUDA seam interface, causality rules, exact integer SLA definitions, and thresholds without leaking planner algorithms or hidden suite structure.
- **Fairness & headroom**: Every graded rule, tolerance (`1e-7` / `1e-6`), memory measurement formula, and inclusive ceiling matches `CONTRACT.md` exactly. All six SLA ratios are deterministic exact integer cross-multiplications (zero host-load microbenchmarks). Oracle headroom is `18.66%–26.54%` pooled and `16.71%–22.93%` on the worst individual regime (`>= 15%` everywhere).
- **Oracle cleanliness**: [solve.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/solution/solve.sh) and `solution/{install.py, state.inc, join.inc, plan.inc}` only populate the three editable regions with clean CUDA/C++17 implementations and make zero references to `/tests/` or verifier internals.
- **Wrong-control discrimination** (independently verified against JSON receipts in `authoring/.../b-controls/r1/out_*/logs/results.json` and Role B's [B-REPORT.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/B-REPORT.md)):
  - `nop` (Harbor): `reward = 0.0` (`3/6` pass; fails `F02`, `F03`, `F05`).
  - `standalone_bypass`: `reward = 0.0` (`0/1` pass; blocked at `F01`).
  - `r0_decoupled_nocache` (Round 0 single-epoch strategy): `reward = 0.0` (`6/19` pass; fails all 12 regimes + pooled = 13 families).
  - `strong_competent_cd_lru`: `reward = 0.0` (`6/19` pass; fails 13 families).
  - `strong_competent_pure2hit`: `reward = 0.0` (`6/19` pass; fails 13 families).
  - `strong_competent_valgated_nowarppack`: `reward = 0.0` (`7/19` pass; fails 12 families).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run) — **PASS**
Timestamps confirm both Harbor 0.28.0 verification jobs ran after the final task/test edits (`2026-12-30 08:20:24`):

| Receipt | Trial Dir | Finished (Local) | `reward.txt` | `exception_info` | `results.json` | Key Runtime / Memory |
|---|---|---|---:|---|---|---|
| Oracle | `bme-136-ieeeacmtcbb-gpupairhmm-h__mvwyYUn` | `08:23:24` | **`1.0`** | `null` | `19/19` pass (`F01`–`F18`) | Engine `11.35s` / `120s`, Peak `334,476 KiB` / `3 GiB` |
| Nop | `bme-136-ieeeacmtcbb-gpupairhmm-h__T2WtFya` | `08:24:02` | **`0.0`** | `null` | `3/6` pass (`F02/F03/F05` fail) | Expected failure on starter stubs |

Oracle numerical verification in Harbor covered `24,133` miss boundaries and `68,880` unsplit complete answers on `suite12` (max answer errors `[5.68e-14, 1.21e-13, 7.67e-13, 2.19e-10]`, `min_exp = -965`, `max_var_ext = 803.27`) plus `304` boundaries and `1,030` answers on `stress_edge` (`min_exp = -1371`, `max_var_ext = 534.82`).

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) — **PASS**
1. **Right-fragment continuation boundary at terminal row `i = m - 1`** ([ref_cpu.cpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/ref_cpu.cpp#L225-L275)): Confirmed that from row `m`, moving right to `D(m, c+1)` can never reach an accepted `M` or `I` state (`D→I` forbidden, `D→M` out of bounds), so `out.{m,i,d}[m-1] = 0` matches `CONTRACT.md` and `solution/state.inc`, and passes `--self-test` exact split-vs-unsplit identity across `m ∈ {1..256}`.
2. **Destination-read-index transition probabilities** ([ref_cpu.cpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/ref_cpu.cpp#L166-L275)): Confirmed `D`-state moves use destination read index `i` (`rd.sigma[i]`, `rd.eps[i]`) and virtual starts `D(0, j) → M(1, j+1)` use `rd.beta[0] * emit_prob(rd, 0, hch)` consistently in both `compute_left` and `compute_right`.
3. **Exact integer SLA cross-multiplication & admission churn accounting** ([verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/verify.py#L204-L240), [ref_cpu.cpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/ref_cpu.cpp#L569-L699)): Confirmed `POOLED_CEIL_BPS` (`1040, 1040, 2220, 480, 260, 615`) and `REGIME_CEIL_BPS` (`1070, 1070, 2260, 520, 302, 625`) match `CONTRACT.md` inclusively via `num * 10000 <= den * ceil`, `warp_idle_bases` matches descending 4-warp block idle semantics, and `admit_cnt` counts strictly `src_kind ∈ {1, 2}` (newly computed misses retained into cache = `Retain \ PrevCache`).
4. **Anti-bypass regex fairness** ([verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/tests/verify.py#L36-L44)): Confirmed `FORBIDDEN_PATTERNS` blocks I/O, macro overrides of fixed symbols, global ctor hooks, host CUDA memory overrides, and verifier path literals without creating false positives for legitimate standard-library/CUDA code inside the editable regions.
