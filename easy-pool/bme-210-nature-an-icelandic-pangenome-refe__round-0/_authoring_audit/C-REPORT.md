# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-210-nature-an-icelandic-pangenome-refe`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only ARM64 C++17 execution)
- **Audit Decision**: **`ready_for_luna`**
- **Quality Score**: **`96 / 100`**
- **Real Defects**: `0`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Result | Verified Evidence |
|---|---|---|
| Publication Year (`2025` or `2026`) | **PASS** | `seed_spec.json` & `paper.txt`: `pub_year = 2026`, *Nature*, DOI `10.1038/s41586-026-10924-7` (Accepted 16 July 2026) |
| Full-Text `paper.txt` (`>= 14,000` chars) | **PASS** | `authoring/.../paper.txt` exists (symlink to prefetched full text), **75,677 chars** (74 KB) |
| Valid `paper.pdf` | **PASS** | `authoring/.../paper.pdf` exists (symlink), valid `PDF document, version 1.4, 17 page(s)`, **9.5 MB** |
| `PROVENANCE.md` Paper-to-Repo Mapping | **PASS** | Explicitly maps Methods 1631–1721, Fig. 3a–d, Eq. 1–2, Fig. 4a–c, and Extended Data Fig. 2 to concrete upstream `src/` files (`sketch.cpp`, `sketch_cache.cpp`, `sketch_value.hpp`, `sequence_utils.cpp`, `alignment_utils.cpp`, `sr_alignment.cpp`, `sr_sam.cpp`, `haplotype_stats.cpp`) |
| `upstream-repo/` & Exact `head_sha` | **PASS** | `authoring/.../upstream-repo` exists; `git rev-parse HEAD` == `37bf07b5675af4b469924e23b11cc2018967fb9b` (matches `seed_spec.json` and `PROVENANCE.md`) |
| Substantive Critical-Path Integration | **PASS** | Diff against `upstream-repo/src/sketch.cpp` confirms direct vendoring of `weaver` C++17 minimizer-sketching, sequence-complement, and log-space/Phred kernels (`sketch.{hpp,cpp}`, `sketch_cache.{hpp,cpp}`, `sketch_value.hpp`, `sequence_utils.{hpp,cpp}`, `alignment_utils.{hpp,cpp}`) with only namespace renaming (`weaver` → `panel`) and debug-log stripping. `driver.cpp` invokes `panel::sketch`, `panel::push_last_sketch`, `panel::sketch_value_*`, `panel::get_reverse_complement`, and `panel::log_sum` on every family and fragment; `solution/ends.inc` invokes `panel::phred_to_prob`. Fixed-file & prefix SHA-256 checks enforce `standalone_bypass == 0.0` and `window_bypass == 0.0`. |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-visible & task-root leak scan** (`tasks/bme-210-nature-an-icelandic-pangenome-refe/**`): Case-insensitive grep across all 27 files in `tasks/bme-210-nature-an-icelandic-pangenome-refe/` for paper title, authors (`holley`, `eggertsson`, `halldorsson`, `stefansson`), venue (`nature`), geography/tool identifiers (`iceland`, `icelandic`, `weaver`, `emblask`, `decodegenetics`), DOIs (`10.1038`, `s41586`), repository/preprint URLs (`github.com`, `gitlab.com`, `opinvisindi`, `arxiv`, `biorxiv`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`) returned **0 leaks**.
- **`environment/LICENSE`**: Generic MIT permission text with no upstream author/organization attribution leak.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no `[verifier.environment]`** section.
- **Clean file hygiene**: Confirmed all 27 files under `tasks/` are clean ASCII/UTF-8 text sources/scripts with zero stray binaries, archives, or temporary artifacts.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit (PASS)

- **Authentic Computational Biology / Statistical Genomics Workload**: The task embeds two coupled core problems of pangenome short-read mapping in duplicated genomic loci directly inside the upstream C++17 minimizer mapper:
  1. `panel::extend` (`src/sequence_utils.cpp`): Quality-aware gapped paired-end sequence likelihood incorporating single-end instrument indels (insertions/deletions with exact position priors), Phred-scaled base substitution probabilities (`10^(-Q/10)`), shifted/boundary-truncated minimizer windows, and truncated-normal fragment span + start-count likelihoods.
  2. `panel::resolve` (`src/alignment_utils.cpp`): Joint multi-locus diploid Mendelian trio posterior inference across `L in [2,4]` paralogous loci and `H in [2,6]` phased haplotypes (up to `256^4` naive joint states for `4x4`), computing calibrated fragment origin posteriors and marginal transmitted/untransmitted haplotype copy posteriors.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
  - Runs 100% offline, CPU-only (`CUDA_VISIBLE_DEVICES=""`), deterministically (`max_diff = 0.000e+00`), and well within `<= 3 GiB` RAM (`RLIMIT_AS = 2700 MiB`, `RLIMIT_FSIZE = 96 MiB`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **No Algorithmic Recipe Leak**: `instruction.md` and `environment/CONTRACT.md` specify the generative model, coordinate conventions, function signatures, probability invariants, metric formulas, and exact passing thresholds completely and unambiguously without revealing the oracle's prefix/suffix `O(m)` gapped-likelihood DP or its factored parental-transmission contraction.
- **100% Fairness & Headroom**:
  - Every tested invariant (finite `[0,1]`, `1e-6` row/block sum tolerance, determinism, zero cross-family leakage, legal parameter bounds, compile/runtime/memory limits) and all 5 metrics (`Location`, `Path`, `Minor path`, `Transmission`, `Dosage`) plus all 3 limit tiers (`Pooled`, `Standard`, `Extreme`) match `CONTRACT.md` exactly.
  - **Oracle headroom**: `+27.80%` to `+39.29%` on pooled metrics (`Location +39.29%`, `Path +33.46%`, `Minor +33.75%`, `Transmission +27.80%`, `Dosage +33.38%`), and `+22.96%` to `+59.91%` across all 12 hidden regimes — well above the `>= 15%` fairness requirement.
  - **Independent Blind Reference**: Passed `18/18` (`reward = 1.0`) with `+16.0%` to `+36.2%` pooled headroom.
- **Strong Non-Trivial Baseline Discrimination (`B-REPORT.md`)**:
  - `nop` (`0.0`), `standalone_bypass` (`0.0`), `window_bypass` (`0.0`, fails 13/18), and `decoupled_static` (`0.0`, fails 13/18) all fail cleanly.
  - Three genuinely strong, bug-free classical baselines independently fail `0.0` across `>= 3` hidden families:
    - `strong_em_decoupled` (exact gapped Stage 1 + 20-iter soft-EM decoupled single-locus trio Stage 2): `0.0`, fails **13/18** (12 regimes + pooled).
    - `strong_ungapped` (strong ungapped Phred + exact insert Stage 1 + full joint multi-locus Gibbs Stage 2): `0.0`, fails **3/18** (`regime_03`, `regime_11`, `pooled_sla`).
    - `strong_map_trio` (exact gapped Stage 1 + joint multi-locus coordinate-ascent MAP trio Stage 2): `0.0`, fails **13/18** (12 regimes + pooled).
- **Oracle Integrity (`solution/solve.sh`, `solution/ends.inc`, `solution/infer.inc`)**: Clean, self-contained C++17 implementations of `panel::extend` and `panel::resolve`; zero `/tests/` references, zero cheating, zero hardcoded outputs.

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts (PASS)

Inspected Role B's native Harbor 0.28.0 artifacts directly (no redundant `harbor run` needed):

- **Timestamp & Checksum Consistency**: Latest file mtime in `tasks/bme-210-nature-an-icelandic-pangenome-refe/` is `2026-12-30 17:21:47 +08:00` (`tests/gen_suite.cpp`); both Harbor runs started after that (`09:31:22Z` and `09:31:51Z`, i.e., `17:31:22` and `17:31:51 +08:00`) with identical `task_checksum = cda2d55331cf67d82e35d7ae4a801bca1b3412b7c9df0280d0b56b2a155f8236`.
- **Oracle Receipt** (`synth/b-verify-jobs/bme-210-nature-an-icelandic-pangenome-refe-oracle/bme-210-nature-an-icelandic-pang__Zr6PYGc/`):
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `rewards.reward: 1.0`
  - `verifier/results.json`: `18/18` cases passed in **`10.849s`** (55.3× headroom inside the 600s timeout), covering `source_integrity_and_anti_bypass`, `contract_determinism_and_isolation` (`max_diff = 0.000e+00`), `boundary_and_stability_suite` (8 extreme legal boundary families / 457 rows), all 12 hidden regimes (`5,400` families, `484,536` fragments, `88,026` minor-path observations), and `pooled_sla`.
- **Nop Receipt** (`synth/b-verify-jobs/bme-210-nature-an-icelandic-pangenome-refe-nop/bme-210-nature-an-icelandic-pang__25gBDUW/`):
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `rewards.reward: 0.0`
  - `verifier/results.json`: `0/17` cases passed (`0.001s`), failing cleanly on unmodified editable files (`alignment_utils.cpp`, `sequence_utils.cpp`).

---

## 6. Ground-Truth Spot-Checks (`tests/` vs. `environment/CONTRACT.md`)

1. **Generative Model Fidelity (`tests/gen_suite.cpp` vs. `CONTRACT.md`)**:
   - Verified `sample_span` uses IEEE half-to-even rounding (`std::nearbyint`) conditioned on `[2*m+2, plen]` inclusive with exact discrete Gaussian bin fallback for extreme tails.
   - Verified `emit_end` implements independent per-end indel rate `gap`, 50/50 insertion at output index `1..m-2` (consuming `m-1` template bases) vs. deletion at template offset `1..m-1` (consuming `m+1` template bases), followed by independent base substitutions with probability `10^(-Q/10)` uniformly among the 3 other bases.
   - Verified Read 2 template extraction `revcomp(seq.substr(right_end - m - 1, m + 1))` aligns index 0 to the complement of the last included base (`right_end - 1`) running leftward, matching `CONTRACT.md` and `driver.cpp` reverse-complementation.
   - Verified all 12 regimes and all 8 boundary families stay strictly within the legal parameter bounds of `CONTRACT.md`.
2. **Metric & Invariant Formulas (`tests/grade_regime.cpp` & `tests/verify.py` vs. `CONTRACT.md`)**:
   - Verified `Location` (`1 - 2*q_b + sum_l q_l^2`), `Path` (`-ln(max(1e-6, p_j))`), `Minor path` (`freqs[col] < 0.145`), `Transmission` (`||e_r||_2^2` for `r in {0,2}`), and `Dosage` (`||e_r + e_s||_2^2` for `(0,1),(2,3),(0,2)`) match `CONTRACT.md` identically.
   - Verified subnormal-safe `std::strtod` parsing (`std::isfinite(v) && 0 <= v <= 1`), `1e-6` sum tolerances per origin row and per locus H-block, and exact match of all 3 threshold tables (`LIMITS_POOLED`, `LIMITS_STD`, `LIMITS_EXT`) and regime tier sets (`EXTREME_IDS = {2, 5, 7, 10}`).
3. **Source Integrity Digests (`tests/verify.py` vs. `environment/src/`)**:
   - Independently recomputed SHA-256 hashes of all 10 fixed files, starter digests of both editable files, and exact prefix byte lengths/digests (`alignment_utils.cpp` prefix len `2993`, `sequence_utils.cpp` prefix len `2141`): **100% byte-for-byte match**.

---

## 7. Verdict

All mandatory gates (full-text 2026 paper + pinned upstream repo grounding, critical-path C++ integration, zero anonymity/provenance leaks, real-BME-systems authenticity, fairness & headroom, non-trivial strong baseline discrimination, verified native Harbor 0.28.0 `oracle=1.0` & `nop=0.0` receipts, and ground-truth spot-checks) pass with **zero defects**. Approved as **`ready_for_luna`** with score **96/100**.
