# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-210-nature-an-icelandic-pangenome-refe`

**Verdict**: **APPROVED (`ready_for_luna`)**  
**Score**: **97 / 100**  
**Real Defects**: **0**

---

## 1. Strict 2025–2026 Full-Text Paper + Official Repo Grounding (PASS)
- **Publication Metadata (`seed_spec.json` & `PROVENANCE.md`)**:
  - Title: *An Icelandic pangenome reference* (Nature, `pub_year = 2026`, DOI `10.1038/s41586-026-10924-7`).
  - `authoring/bme-210-nature-an-icelandic-pangenome-refe/paper.txt`: **EXISTS**, `75,677` bytes (`>= 14,000` chars). Spot-checked line locators cited in `PROVENANCE.md` (`1631–1658` Pangenome reference, `1666–1689` Weaver indexing, `1938–1944` Code availability) — all match verbatim.
  - `authoring/bme-210-nature-an-icelandic-pangenome-refe/paper.pdf`: **EXISTS**, valid PDF v1.4 (`17` pages).
- **Official Upstream Repository Grounding**:
  - `authoring/bme-210-nature-an-icelandic-pangenome-refe/upstream-repo/` (`https://github.com/decodegenetics/weaver`, MIT License): **EXISTS**, verified exact git `HEAD == 37bf07b5675af4b469924e23b11cc2018967fb9b`.
  - **Substantive Critical-Path Integration**: 9 C++ source/header files (`sketch.cpp`, `sketch.hpp`, `sketch_cache.cpp`, `sketch_cache.hpp`, `sketch_value.hpp`, `sequence_utils.cpp`, `sequence_utils.hpp`, `alignment_utils.cpp`, `alignment_utils.hpp`) are vendored from `upstream-repo/src/` into `environment/src/` (namespace neutrally renamed `weaver` -> `panel`, debug/I/O deps trimmed while preserving core minimizer hashing, reverse-complement, Phred, and log-sum primitives).
  - Fixed `environment/src/driver.cpp` invokes `sketch()`, `push_last_sketch()`, `sketch_value_*()`, `get_reverse_complement()`, and `log_sum()` on every fragment and path, and `grade_driver.py` enforces byte-for-byte SHA-256 immutability of all 10 fixed files plus immutable upstream prefixes through `#include "kernel.hpp"\n` in both editable files (`sequence_utils.cpp` and `alignment_utils.cpp`).
  - Role B verified `standalone_bypass == 0.0` (`16/60` passed; fails `anti_bypass_sequence_sensitivity` and all 42 accuracy SLAs).

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- **Zero Symlinks**: `find tasks/bme-210-nature-an-icelandic-pangenome-refe -type l` returned empty.
- **Zero Provenance / Environment / Mirror Leaks**: Case-insensitive recursive regex scan across the entire `tasks/bme-210-nature-an-icelandic-pangenome-refe/` tree covering all 17 author surnames, paper title/region (`iceland`), venue (`nature`), DOI (`10.1038`, `s41586`), upstream tool/org names (`weaver`, `decodegenetics`, `emblask`), URLs (`http://`, `https://`, `github.com`, `gitlab.com`, `arxiv`, `biorxiv`, `opinvisindi`), task ID (`bme-210`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`) returned **0 matches**.
- **`environment/LICENSE`**: Generic MIT license text with no upstream author/organization attribution.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no `[verifier.environment]`**.

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **`environment/Dockerfile`**: Uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets deterministic thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), runs 100% offline on CPU (`gpus = 0`, no `docker-compose.yaml` required).
- **Resource & Runtime Discipline**: Verifier enforces `ulimit -v 2764800` (`2700 MiB <= 3 GiB`), `ulimit -f 393216` (`192 MiB`), `150 s` per-invocation timeout, and `580 s` total internal elapsed limit (`oracle` completes full 36,000-family hidden suite in `44.14 s`).
- **Authentic Biomedical Engineering Computation**: Genuine C++17 computational genomics task extending real pangenome minimizer-sketching/sequence/alignment code to solve paired-end Phred-weighted indel + truncated-normal insert-span alignment coupled with finite-reservoir single-cell serial capture depletion, pulse carryover HMMs, and diploid Mendelian trio inheritance across homologous paralogous loci. Not a stdin/stdout toy puzzle and not a generic ML wrapper.

## 4. Anti-Shortcut, Fairness & Oracle Integrity Audit (PASS)
- **Non-Triviality & Anti-Shortcut**: Exact Bayesian inference over 36,000 hidden trios across 6 distinct regimes (`L=2..4`, `H=2..5`, varying paralog homology, phased length variants, high indels `0.14–0.20`, capture skew, deep `D=8` depletion, and carryover cascades). Neither self-fuzzable nor self-certifiable convex KKT. `CONTRACT.md` specifies the generative/observation model cleanly without leaking closed-form implementation recipes.
- **Oracle Integrity (`solution/solve.sh`, `ends.inc`, `infer.inc`)**: Verified `solution/` contains only clean C++17 implementations of `extend()` and `resolve()` spliced after `#include "kernel.hpp"` with zero references to `/tests/`, zero external I/O, and zero cheating.
- **Discrimination Controls (Verified Directly in `b-controls/r2_calib/res_*.json`)**:
  - `nop` (Harbor native): `3/60`, `reward = 0.0`
  - `standalone_bypass`: `16/60`, `reward = 0.0`
  - `no_mendel`: `39/60`, `reward = 0.0`
  - `no_depletion`: `34/60`, `reward = 0.0`
  - `no_carryover`: `12/60`, `reward = 0.0`
  - `no_indel_span`: `37/60`, `reward = 0.0`
  - `competent_meanfield` (competent heuristic with exact `extend` + Mendelian + carryover + sequential mean-field depletion): `54/60` (fails physical inventory on 6/6 hidden regimes), `reward = 0.0`
  - `r1_winner` (archived Round 1 winning strategy): `15/60`, `reward = 0.0`

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)
Inspected actual Role B Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **`bme-210-nature-an-icelandic-pangenome-refe-oracle`** (`bme-210-nature-an-icelandic-pang__b96GYCT`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `60/60` passed (`0` failed), `elapsed_sec = 44.14` (`13.6x` under `600 s` timeout), all 10 verification families executed, **minimum oracle headroom across all 42 continuous SLAs = `+18.12%`** (well above the `>= 15%` fairness bar).
- **`bme-210-nature-an-icelandic-pangenome-refe-nop`** (`bme-210-nature-an-icelandic-pang__GRWVuPc`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `3/60` passed (`57` failed), `elapsed_sec = 4.361`.

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **SHA-256 Manifest & Immutable Prefix Verification**: Independently hashed all 10 `FIXED_FILES` and both `EDITABLE_FILES` (starter hashes and exact prefix lengths ending at `#include "kernel.hpp"\n`) in `environment/src/` against `tests/grade_driver.py` — **100% exact match**.
2. **Physical Inventory & Locked Links (`tests/verifier_helper.cpp:685-720` vs `CONTRACT.md`)**: Verified `F_j` accumulates `origin[pm.begin][c]` strictly over the first fragment of qualifying pulses (`is_first_in_train || collision == 0.0`), `C_j` sums member copy pairs `(0,1)`, `(2,3)`, `(0,2)`, checks `F_j - C_j <= 1e-6` (or `|F_j - C_j| <= 1e-6` when `qual_pulses == D`), skips inventory checks on unscored stress probes (`check_inventory = 0`), and enforces `<= 1e-6` locked-link equality across train-start, zero-collision, and zero-switch-prob pairs (including multi-train pulse `D+1` ignoring `collision=1.0` in Stress Case 3). Exact 1:1 agreement with `CONTRACT.md`.
3. **Generative Read Model & Scoring Formulas (`tests/verifier_helper.cpp:100-124, 575-610, 722-765` & `grade_driver.py:55-68` vs `CONTRACT.md`)**: Verified exact continuous-normal bin rounding `normal_bin_prob` on `[2m+2, plen]`, uniform `k_ins in [1, m-2]` and `d_del in [1, m-1]` in each mate's original sequencing direction (with post-indel substitution noise at `10^(-Q/10)`), exact Exhaustion/Junction observation filters, exact Brier/NLL/Transmission/Dosage formulas, and all 42 numerical thresholds in `LIMITS` matching `CONTRACT.md` to every digit.

---

## Final Decision
All hard-reject gates, anonymity checks, authenticity checks, fairness spot-checks, Harbor 0.28.0 receipts, and discrimination controls pass with **0 defects**. Approved for Luna (`ready_for_luna`, score `97`).
