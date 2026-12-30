# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-210-nature-an-icelandic-pangenome-refe`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only ARM64 C++17)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict 2025–2026 Paper & Official Upstream Repo Grounding

- **`seed_spec.json`**: Verified `pub_year = 2026`, *Nature* (`10.1038/s41586-026-10924-7`), *"An Icelandic pangenome reference"*, official repository `https://github.com/decodegenetics/weaver`, pinned `head_sha = 37bf07b5675af4b469924e23b11cc2018967fb9b`.
- **Full-Text Paper Assets**:
  - `authoring/.../paper.pdf`: Exists on disk (9.5 MiB, valid PDF v1.4, 17 pages).
  - `authoring/.../paper.txt`: Exists on disk (**75,677 bytes**, well above the 14,000-char minimum).
- **`PROVENANCE.md`**: Maps specific Methods sections, Figures (Fig. 3a–d, Fig. 4a–c, Extended Data Fig. 2), and Equations (Eq. 1–2) to concrete upstream `src/` files (`sketch.cpp`, `sketch_cache.cpp`, `sketch_value.hpp`, `sequence_utils.cpp`, `alignment_utils.cpp`, etc.), and explicitly documents the vendored subset and Round 1 synthetic extensions.
- **Official Upstream Repository Integration**:
  - `authoring/.../upstream-repo/` exists with exact verified `git rev-parse HEAD == 37bf07b5675af4b469924e23b11cc2018967fb9b` and `origin = https://github.com/decodegenetics/weaver`.
  - Nine upstream source/header files (`sketch.{hpp,cpp}`, `sketch_cache.{hpp,cpp}`, `sketch_value.hpp`, `sequence_utils.{hpp,cpp}`, `alignment_utils.{hpp,cpp}`) are substantively vendored in `environment/src/` under neutral namespace `panel` and executed directly on the critical path by `driver.cpp` (minimizer sketching, anchor voting, reverse-complement orientation, and `log_sum` normalization feeding `panel::extend` and `panel::resolve`).
  - `tests/grade.py` enforces exact SHA-256 hashes on all 10 fixed files (verified matching `environment/src/` byte-for-byte) and exact prefix hashes through `#include "kernel.hpp"` on both editable files (`sequence_utils.cpp`, `alignment_utils.cpp`). Bypass controls (`ctrl2_standalone_bypass`, `ctrl2b_prefix_tamper_antibypass`) both score `0.0`.

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Zero Provenance Leaks**: Comprehensive case-insensitive regex scans across `instruction.md`, `task.toml`, and `environment/**` (all source/header files, `CONTRACT.md`, `Dockerfile`, `Makefile`, `smoke.py`, `smoke.txt`, `LICENSE`) found **0** occurrences of paper title, authors, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, or upstream tool names (`weaver`, `decode`, `iceland`, `emblask`, etc.). `environment/LICENSE` contains generic MIT permission text with no named copyright holder.
- **Zero Host/User/Mirror Leaks**: Scanning the entire `tasks/bme-210-nature-an-icelandic-pangenome-refe/` tree returned **0** matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Authentic Biomedical Engineering Computation**: Genuine C++17 computational genomics & statistical genetics pipeline combining pangenome minimizer anchoring (`sketch.cpp`, `driver.cpp`), gapped/Phred quality-aware paired-end sequence alignment marginalizing 1-bp instrument indels, truncated-normal span, and path-length normalization (`panel::extend`), with barcoded capture-efficiency, ordered two-template doublet-collision HMM, and joint multi-locus diploid Mendelian trio inference (`panel::resolve`).
- **Dockerfile & Runtime**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), runs 100% offline deterministically on CPU, and stays within `RLIMIT_AS = 2700 MiB` (`<= 3 GiB`).
- **Oracle Integrity**: `solution/solve.sh` only appends `ends.inc` and `infer.inc` below `#include "kernel.hpp"` in the two editable files; neither touches `/tests/` or performs any external I/O.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **No Shortcut / No Recipe Leak**: Coupled two-stage probabilistic sequence + HMM + Mendelian pedigree inference (not a small self-fuzzable puzzle or self-certifiable convex KKT problem). `CONTRACT.md` defines the generative model, interfaces, invariants, and 42 ceilings cleanly without leaking algorithmic recipes.
- **100% Fairness & Headroom**: Every tested requirement, generative law, invariant tolerance (`1e-6`), determinism/isolation tolerance (`1e-12`), and all 42 inclusive ceilings (`LIMITS` in `tests/grade.py`) match `environment/CONTRACT.md` verbatim. Oracle achieves `+15.35%` to `+29.75%` headroom across all 42/42 continuous cells (`>= 15%` everywhere). An independent blind reference also passes `66/66` (`reward = 1.0`).
- **Discrimination Controls (Cross-Checked Against `b-controls/results/*.json`)**:
  - `nop` (Harbor native): **0.0** (`11/13`, fails unchanged editable files)
  - `ctrl2_standalone_bypass`: **0.0** (`24/66`, fails 6/6 regimes)
  - `ctrl2b_prefix_tamper_antibypass`: **0.0** (`12/13`, fails prefix SHA-256)
  - `ctrl3_decoupled_naive`: **0.0** (`24/66`, fails 6/6 regimes)
  - `ctrl4_strong_no_indel_span` *(strong baseline)*: **0.0** (`43/66`, fails 6/6 regimes + pooled)
  - `ctrl5_strong_no_doublet_hmm` *(strong baseline)*: **0.0** (`24/66`, fails 6/6 regimes + pooled)
  - `ctrl6_strong_meanfield` *(strong baseline)*: **0.0** (`63/66`, fails `regime_5`)
  - `ctrl7_r0_winner` *(Round 0 winning solver)*: **0.0** (`17/66`, fails stress + 6/6 regimes)
  - `ctrl8_a_strong` *(strong well-mixed doublet baseline)*: **0.0** (`60/66`, fails 5/6 regimes + pooled on `mixed`)

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Verified directly under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (and confirmed zero files under `tasks/bme-210-nature-an-icelandic-pangenome-refe/` were modified after the oracle run; identical `task_checksum = 3ee1fce9f6203bba1cba114f3f370552a5ab8925395e71af615f1252368068fc`):

| Run | Trial ID | `reward.txt` | `exception_info` | `reward_valid` | `verifier/results.json` | Verifier Runtime |
|---|---|---:|---|---|---|---|
| **`oracle`** | `bme-210-nature-an-icelandic-pang__2wLPFxq` | `1.0` | `null` | `true` | **66/66 pass** (all 11 families, 21,600 scored families + 7 stress + 3 probes) | **20.885 s** (28.7× below 600 s timeout) |
| **`nop`** | `bme-210-nature-an-icelandic-pang__pCuD9tw` | `0.0` | `null` | `true` | **11/13 pass** (2 editable-unchanged failures) | **0.002 s** |

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)

1. **Locked-Link Invariant (`verifier_core.cpp`)**: Whenever `collision == 0.0 || sw[t - 1] == 0.0`, `locked_prev[frag_idx] = 1` is recorded during both regime generation and the 7 stress families (197 stress locks + 34,429 regime locks), and `cmd_score_or_validate` enforces `|row[j] - prev_row[j]| <= 1e-6` across every column. Matches `CONTRACT.md` verbatim.
2. **Mixed Metric & NLL Definition (`verifier_core.cpp`)**: `eligible_mixed[frag_idx]` is set iff the partition has at least two distinct true columns (`has_two_cols`) and fragment `t` has an adjacent switch probability `<= 0.01` (`(t > 0 && sw[t-1] <= 0.01) || (t + 1 < count && sw[t] <= 0.01)`), counted once with `-log(max(1e-6, row[tj]))`. Matches `CONTRACT.md` verbatim.
3. **Span Truncation, 1-bp Instrument Indels & All 42 Ceilings (`verifier_core.cpp` + `grade.py`)**: `sample_span` integrates the exact normal density on `[s - 0.5, s + 0.5]` normalized over `[2m + 2, P]`; `emit_end` applies insertion at `1..m-2` (uniform base, `m-1` template bases) or deletion at `1..m-1` (`m+1` template bases) with probability `gap/2` each, followed by per-base Phred substitutions `10^(-Q/10)` (`Q in [5, 41]`); all 42 `LIMITS` entries in `grade.py` were verified programmatically to match the `CONTRACT.md` table identically.

---

## Conclusion

Zero defects found across provenance grounding, anonymity, container hygiene, real-BME-systems authenticity, fairness, baseline discrimination (including Round 0 winner and 4 strong baselines), and Harbor 0.28.0 receipts. Approved as **`ready_for_luna`** (score **96/100**).
