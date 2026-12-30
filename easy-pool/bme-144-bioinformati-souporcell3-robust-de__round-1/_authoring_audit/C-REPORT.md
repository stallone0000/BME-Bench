# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1 Repair)

**Task ID:** `bme-144-bioinformati-souporcell3-robust-de` (`T05_CSB`, `compbio-gpu`, `linux/arm64`)
**Verdict:** **`ready_for_luna`**
**Audit Score:** **`96 / 100`**
**Real Defects:** **`0`**

---

## 1. Iron Law: Strict 2025–2026 Full-Text Paper & Official Repo Verification

- **Publication Year & Full Text:** PASS.
  - `authoring/bme-144-bioinformati-souporcell3-robust-de/seed_spec.json`: `pub_year = 2026` (*Bioinformatics*, DOI `10.1093/bioinformatics/btag117`; bioRxiv full text posted 14 July 2025).
  - `paper.txt`: exists on disk (symlink to immutable prefetch), **19,581 bytes** (`>= 14,000` chars).
  - `paper.pdf`: exists on disk, valid **PDF document, version 1.4, 8 page(s)**.
- **Official Upstream Repository & Substantive Integration:** PASS.
  - `upstream-repo/` exists on disk with exact `git rev-parse HEAD` = `97fbf4de5d2308a8eae0adf3e976ab7d8c8e52b6`, matching both `seed_spec.json` and `PROVENANCE.md`.
  - `PROVENANCE.md` maps concrete paper sections and figures (§1, §2 Fig. 1A–F, §3 Fig. 1G–I, §4) directly to upstream source lines (`souporcell/src/main.rs:60–188,280–396,409–432,443–465,476–498,544–705`, `souporcell.py:34–135`, `troublet/src/main.rs:30–150`, `consensus.py:23–142,295ff`) and clearly delineates benchmark-specific Round 1 extensions.
  - Verified directly against `upstream-repo/souporcell/src/main.rs`: `environment/engine.rs` preserves the exact upstream Rust K-Harmonic Means / deterministic-annealing projection functions (`calculate_q_for_current_cell`, `update_final_with_lock`, `binomial_loss_with_min_index`, `log_sum_exp`, `normalize_in_log_with_temp`, `reset_sums_denoms`, `update_centers_average`, `CellData`). The verifier freshly compiles `tests/trusted_engine.rs` (`rustc --edition=2021 -O`), asserts byte-for-byte parity with `/usr/local/bin/project`, and executes every discovery submission through the compiled operator. Standalone bypass (`r1b_ctrl2_bypass`) fails with **`reward = 0.0`** (33/86).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Zero Provenance / Identity / Mirror Leaks:** PASS.
  - Recursive case-insensitive grep across the entire `tasks/bme-144-bioinformati-souporcell3-robust-de/` directory (all agent-visible files, `solution/`, and `tests/`) returned **ZERO matches** for:
    - Paper title, authors (`Weerakoon`, `Behboudi`, `Heaton`), repo/tool names (`souporcell`, `wheaton5`, `troublet`), venue/DOIs/IDs (`Bioinformatics`, `btag117`, `664218`, `10.1093`, `10.1101`, `biorxiv`, `arxiv`, `github`, `gitlab`).
    - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/LICENSE` keeps the MIT text with copyright holder redacted per policy.
  - `task.toml` specifies `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `gpus = 0`, and has no `[verifier.environment]`.
  - Zero symlinks, archives, or Python bytecode caches (`__pycache__`, `*.pyc`) exist anywhere under `tasks/bme-144-bioinformati-souporcell3-robust-de/`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation:** PASS.
  - Genuine pooled single-cell RNA-seq donor demultiplexing and rolling genotyping pipeline: sparse biallelic REF/ALT counts processed through the compiled Rust deterministic-annealing K-Harmonic Means operator (`engine.rs` -> `/usr/local/bin/project`), followed by four strictly online half-overlapping targeted readout panels incorporating diploid Mendelian pedigrees, two-state opposing allele-specific expression (`het[j]` vs `1 - het[j]`), transcriptional burst read coincidence, ambient RNA background with readout shift (`rho + 0.04`), unequal doublet shares (`minor`, `1 - minor`), and irreversible Markov singlet-mass transfer (`bridge.transfer`).
- **Container, Determinism & Resource Hygiene:** PASS.
  - `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, installs `rustc`, compiles `engine.rs` into `/usr/local/bin/project`, and sets single-threaded BLAS/OpenMP variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`).
  - Runs 100% offline, CPU-only, and deterministically (enforced by repeated isolated-process probes with `|first - second| <= 1e-6 * (1 + |second|)`).
  - Peak combined memory (`441.36 MiB` = `206.76 MiB` verifier + `234.60 MiB` max isolated worker) is well within `<= 3072 MiB` (`6.96×` headroom).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Gate

- **Non-Triviality & Anti-Leakage:** PASS.
  - Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem. Solvers must perform coupled statistical inference across unknown diploid genotypes, latent opposing-ASE cell states, burst read coincidence, severe abundance skew, Mendelian relatedness, and online error propagation across four panels.
  - `environment/CONTRACT.md` specifies the exact physical/statistical observation model, compiled projection operator, transfer equation, validity/determinism/resource limits, and scoring caps without leaking solver algorithms (no recipe for spectral overclustering + Bayes-factor merging, doublet-sink replacement, leave-one-out cavity subtraction, asymmetric-pair major-donor evidence updates, or class-prevalence calibration).
- **100% Specification Fairness & Headroom:** PASS.
  - Verified programmatically via AST/regex against `environment/CONTRACT.md`: all **35/35** regime and pooled SLA caps plus both discovery floors (`min_recall >= 0.80`, `ARI >= 0.83`) in `tests/hidden_suite.py` match `CONTRACT.md` exactly.
  - All 18 `ExperimentSpec` configurations stay strictly within the documented `CONTRACT.md` ranges (`K=18–24`, `L=1056–1216`, `N=1620–2260`, `M=720–900`, `rho=0.065–0.150`, `rate=0.10–0.22`, `burst=0.30–0.65`, `minor=0.19–0.24`, `prior=0.23–0.35`).
  - Oracle headroom across all 35 continuous SLA cells is **`+18.44%` to `+23.30%`** (exceeding the `>= 15%` fair-headroom floor on every single cell), and an independent unseen fresh-seed replay (`BASE_SEED = 246813579`) also passes **86/86 (`reward = 1.0`)** with **`+17.68%` to `+25.37%`** headroom.
  - Timing budget is completely non-flaky (`verifier.timeout_sec = 720.0s`, overall budget `600.0s` vs `105.76s` oracle -> `5.67×` / `6.81×` headroom; no speed bonus).
- **Wrong-Control & Round-0 Winner Discrimination:** PASS.
  - Directly verified `b-controls/out_r1b_*/results.json`:
    - `r1b_ctrl1_nop`: **40/86**, `reward = 0.0` (fails all 6 regimes + Pooled).
    - `r1b_ctrl2_bypass` (standalone bypass): **33/86**, `reward = 0.0` (fails all 6 regimes + Pooled).
    - `r1b_ctrl3_decoupled` (naive EM): **43/86**, `reward = 0.0` (fails all 6 regimes + Pooled).
    - `r1b_ctrl4_strong_competent` (strong EM): **68/86**, `reward = 0.0` (fails all 6 regimes + Pooled).
    - `r1b_ctrl5_r0_winner` (Round-0 `gpt-6.2-sol medium` winner): **70/86**, `reward = 0.0` (fails all 6 regimes + Pooled).
    - `r1b_ctrl6_strong_l1fixed` (strong EM + exact burst/ASE/doublet + Bayesian Lane-1 anchor): **68/86**, `reward = 0.0` (fails all 6 regimes + Pooled).
- **Oracle Cleanliness:** PASS. `solution/solve.sh` only copies `/solution/{cluster,consensus}.py` into `/workspace`. Neither module touches `/tests/`, reads hidden state, or writes outside scratch.

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts

Inspected Role B's actual Harbor 0.28.0 job artifacts without redundant re-execution:

- **Oracle receipt:** `synth/b-verify-jobs/bme-144-bioinformati-souporcell3-robust-de-oracle/bme-144-bioinformati-souporcell3__RcMcpLC/`
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`, executed `2026-12-30T04:20:06Z`–`04:22:19Z` (`12:20`–`12:22 +08`), strictly after all task file modification times (`<= 12:14:26 +08`).
  - `verifier/results.json`: **`86/86` passed (`0` failed)** across all 10 families (`integrity`: 5/5, `probes`: 7/7, `Skew`: 11/11, `Sibships`: 11/11, `Coincidence`: 11/11, `Expression`: 11/11, `Background`: 11/11, `Compound`: 11/11, `Pooled`: 5/5, `resources`: 3/3); `elapsed_sec = 105.761s`, `combined_peak_rss_mib = 441.36 MiB`.
- **Nop receipt:** `synth/b-verify-jobs/bme-144-bioinformati-souporcell3-robust-de-nop/bme-144-bioinformati-souporcell3__ptAYXpu/`
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`.
  - `verifier/results.json`: **`40/86` passed (`46` failed)** across all 6 regimes and Pooled; `elapsed_sec = 35.806s`, `combined_peak_rss_mib = 422.59 MiB`.

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)

1. **SHA-256 & Binary Parity Integrity (`verify.py`, `trusted_bridge.py`, `trusted_engine.rs`):**
   - Verified `sha256sum`: `environment/bridge.py == tests/trusted_bridge.py` (`5ab93440c2401b3f40d6fd8ca0daa8f4fe99e31fdd9aed74c83dfd40e87a7734`) and `environment/engine.rs == tests/trusted_engine.rs` (`c6743c6ac4aa4cef2bfc93859daf2bf801a5472546cb5824c50697f4b60c0654`), matching `EXPECTED_BRIDGE_SHA256` and `EXPECTED_ENGINE_SHA256` in `verify.py`.
2. **Unordered Pair Column Indexing & Lane Metrics (`verify.py:pair_column_index`, `compute_lane_errors`):**
   - Verified algebraically and exhaustively for `k in (2, 6, 16, 20, 24)` that `(lo * (2*k - lo - 1)) // 2 + (hi - lo - 1)` matches the ascending `(a, b), a < b` pair layout specified in `CONTRACT.md` for both `(a, b)` and `(b, a)`.
   - Confirmed permutation `perm = linear_sum_assignment(-C)[1]` maps `dosage[perm, :]`, singlet columns `perm[true_singlet_donor]`, and pair endpoints `(perm[a], perm[b])` consistently across all four lanes, and all 5 error formulas (`Dosage`, `Singlet`, `Escape`, `Doublet` with `1e-12` floor, `Pair` with `argmax` over pair columns ignoring singlets) match `CONTRACT.md` verbatim.
3. **Readout Observation Law, Burst Coincidence & Strict Online Isolation (`hidden_suite.py`, `isolated_worker.py`):**
   - Confirmed `ExperimentSession.generate_lane` enforces strictly sequential online generation (`lane_num == self._committed_lane + 1`), applies `b_read = rho + 0.04`, `0.009 + 0.982 * ((1 - b_read) * x + b_read * ambient)`, independent 2-state heterozygote expression (`het` vs `1 - het`), equal-probability `(minor, 1 - minor)` doublet orientation, and burst repeat reads `(rng.random < p_obs) * d` with probability `burst` when `d > 0`.
   - Confirmed `isolated_worker.py` executes each call in a fresh `python3 -I` subprocess with `RLIMIT_FSIZE = 64 MiB` and `/workspace` and `/tests` stripped from `sys.path`.

---

## 7. Final Decision

All mandatory Iron Law, anonymity, authenticity, fairness, anti-shortcut, baseline discrimination, and native Harbor 0.28.0 receipt checks pass with **0 defects** and **96/100** overall quality score. Task is approved **`ready_for_luna`**.
