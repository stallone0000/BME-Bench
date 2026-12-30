# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-144-bioinformati-souporcell3-robust-de` (Round 2)

**Verdict**: `ready_for_luna`
**Audit Score**: **97 / 100**
**Defects**: None (`0` real defects)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (Iron Law)

| Check | Requirement | Observed | Status |
|---|---|---|---|
| Publication year | `pub_year in (2025, 2026)` | `2026` (`Bioinformatics`, doi `10.1093/bioinformatics/btag117`; bioRxiv posted 2025-07-14) | PASS |
| Full-text paper (`paper.txt`) | Exists on disk, `>= 14,000` chars | `19,581` bytes at `authoring/.../paper.txt` | PASS |
| Original PDF (`paper.pdf`) | Exists on disk, valid PDF | Valid PDF 1.4, 8 pages (`Title: Souporcell3: Robust Demultiplexing for High-Donor Single-Cell RNA-seq Datasets`) | PASS |
| Upstream repo (`upstream-repo/`) | Exists with exact `head_sha` | `git rev-parse HEAD == 97fbf4de5d2308a8eae0adf3e976ab7d8c8e52b6` (matches `seed_spec.json`) | PASS |
| Provenance crosswalk (`PROVENANCE.md`) | Maps Paper Sections/Figures/Equations to Upstream Repo Files | Maps §1–§4 & Fig. 1A–I to `souporcell/src/main.rs` (lines 60–188, 280–397, 409–484, 601–705), `souporcell.py`, `souporcell_pipeline.py`, `troublet/src/main.rs`, and `consensus.py`, explicitly separating upstream operators from Round 1/2 synthetic extensions | PASS |
| Substantive source integration on critical path | Upstream code executed on critical path; bypass fails `0.0` | All 8 core Rust operators (`calculate_q_for_current_cell`, `update_final_with_lock`, `binomial_loss_with_min_index`, `log_sum_exp`, `normalize_in_log_with_temp`, `reset_sums_denoms`, `update_centers_average`, `struct CellData`) extracted verbatim from `upstream-repo/souporcell/src/main.rs` into `environment/engine.rs`, compiled to `/usr/local/bin/project`, verified by SHA-256 + fresh `rustc` byte-parity; `ctrl2a_standalone_bypass` (`16/65`) and `ctrl2b_tamper_engine` (`6/65`) both fail with `reward = 0.0` | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

Checked every file under `tasks/bme-144-bioinformati-souporcell3-robust-de/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):

- **Zero paper/author/repo leaks**: Regex audit across the entire task directory returned **0 matches** for paper title, author names (`Minindu`, `Weerakoon`, `Hai Vu`, `Reza`, `Behboudi`, `Haynes`, `Heaton`), tool/repo names (`souporcell`, `troublet`, `wheaton5`), venue/preprint (`Bioinformatics`, `bioRxiv`, `arXiv`), DOIs (`10.1093`, `10.1101`, `btag117`, `664218`), or URLs (`http://`, `https://`, `github`, `gitlab`).
- **Zero local/infra/mirror leaks**: **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), shared paths (`/data/shared`), or prohibited mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **License hygiene**: `environment/LICENSE` retains the MIT license text while blinding the upstream copyright holder (unredacted notice kept privately in `authoring/.../UPSTREAM-LICENSE`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 1080.0`, no `[verifier.environment]` block.
- **Public SHA-256 integrity**: All 10 public file digests match `PUBLIC-HANDOFF.md` bit-for-bit, and `bridge.py` / `engine.rs` match `EXPECTED_SHA256` in `tests/verifier.py`. No symlinks or extraneous files exist in `tasks/`.

---

## 3. Real-BME-Systems Authenticity Audit

- **Authentic computational biology & bioinformatics execution**: Combines the compiled upstream Rust single-cell biallelic genotype demultiplexing engine (log-binomial likelihood, deterministic temperature annealing, K-harmonic-means `q` posterior weighting, locked cluster preservation, float32 count projection) with a closed-loop 4-lane rolling split-library RNA capture assay featuring:
  - Unequal donor occupancy and Mendelian pedigrees (parent-child and full sibships sharing 50% alleles IBD),
  - Allelic bursting (correlated repeat draws vs. independent draws), ambient RNA contamination (`rho` / `rho + 0.04`), and sequencing error (`0.009 + 0.982 * ...`),
  - Unobserved opposing heterozygous allelic expression states (`het` vs `1 - het`),
  - Partial-barcode 5-droplet unlinked split libraries with reversed `minor` / `1 - minor` doublet enrichment,
  - Irreversible closed-loop active-target transfer (`bridge.retain` / `bridge.transfer`) based on outgoing dosage variance (`floor(2W/3)` retained loci).
- **Container & resource compliance**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` and `PYTHONDONTWRITEBYTECODE=1`, and compiles `engine.rs` with `rustc --edition=2021 -O`.
  - Runs 100% offline and deterministically on CPU (`oracle` peak combined RSS `395.07 MiB <= 3072 MiB`, wall time `124.44s <= 960s`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Audit

- **Non-triviality & non-leakage**: `CONTRACT.md` precisely specifies the generative observation law, API, compiled projection operator, transfer/retain rule, and scoring formulas without leaking closed-form solver recipes (such as spectral overclustering with diploid Bayes-factor merge gating, orphan-clique repair, cavity-excluded EM, or 120-permutation 5×5 cross-library marginalization with doublet-count log-odds conditioning).
- **100% Fairness & Headroom**: Every scoring formula, tie-break rule, array constraint, and SLA cap is explicitly specified in `instruction.md` + `environment/CONTRACT.md`. Across all 25 continuous SLAs (4 regimes × 5 axes + Pooled × 5 axes), oracle headroom ranges from **`15.90%`** (`skew_cap_pair`) to **`32.62%`** (`compound_cap_escape`), satisfying `>= 15%` headroom on every single cell (pooled binding axes `22.13%–26.92%`).
- **Oracle purity**: `solution/solve.sh` only copies `/solution/{cluster,consensus}.py` into `/workspace`. Both modules are pure deterministic NumPy/SciPy algorithms with no `/tests` access, no hidden state, and no shortcuts.
- **Wrong-control discrimination**: Verified Role B's 8 private control receipts under `authoring/.../b-controls/r2/results/` plus Harbor `nop`:
  - `nop`: `0.0` (`21/65`, fails all 4 regimes + Pooled)
  - `ctrl2a_standalone_bypass`: `0.0` (`16/65`, fails all 4 regimes + Pooled)
  - `ctrl2b_tamper_engine`: `0.0` (`6/65`, fails `integrity_and_parity` + all downstream)
  - `ctrl3_decoupled_nomatch`: `0.0` (`45/65`, fails all 4 regimes + Pooled)
  - `ctrl4a_strong_exactmatch_nobh`: `0.0` (`45/65`, fails all 4 regimes + Pooled)
  - `ctrl4b_strong_hungarian_exactbh`: `0.0` (`61/65`, fails 4 families: Skew, Sibships, Coincidence, Pooled Doublet)
  - `ctrl4c_strong_naive_disc`: `0.0` (`21/65`, fails all 4 regimes + Pooled)
  - `ctrl5_r1_winner` (archived Round 1 `gpt-6.2-sol medium` winner): `0.0` (`45/65`, fails all 4 regimes + Pooled)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected Role B's native Harbor 0.28.0 artifacts directly; all task file modification timestamps precede both Harbor runs (`tests/verifier.py` last modified `14:59:00`, oracle finished `15:01:28`, nop finished `15:15:43`).

| Run | Job / Trial | `exception_info` | `verifier/reward.txt` | `results.json` Pass / Total | Verifier Elapsed | Combined Peak RSS | Min Disc Recall / ARI |
|---|---|---|---:|---:|---:|---:|---|
| **`oracle`** | `bme-144-bioinformati-souporcell3-robust-de-oracle` / `...__gLwfP2T` | `null` | `1.0` | `65 / 65` (all 7 families pass) | `124.442 s` | `395.07 MiB` | `0.9839` / `0.9976` |
| **`nop`** | `bme-144-bioinformati-souporcell3-robust-de-nop` / `...__frGDZgG` | `null` | `0.0` | `21 / 65` (`44` failures across 5 families) | `22.391 s` | `365.28 MiB` | `0.0000` / `0.0000` |

---

## 6. Ground-Truth Spot-Check (`tests/verifier.py` vs `environment/CONTRACT.md`)

1. **Pair column indexing & permutation mapping** (`verifier.py:834-843`): Verified `pair_cols = k + lo * (2 * k - lo - 1) // 2 + (hi - lo - 1)` matches upper-triangular `(a < b)` ascending ordering after mapping truth donors through `linear_sum_assignment(-C)` and sorting; `pred_pair_col = k + np.argmax(prob[dbl_mask, k:], axis=1)` ignores singlets and breaks ties by first maximum, matching `CONTRACT.md` verbatim.
2. **Discovery contingency table, recall & ARI** (`verifier.py:802-822`): Verified int64 `C` excludes discovery doublets, uses `scipy.optimize.linear_sum_assignment(-C)`, enforces `min_recall >= 0.80` and exact `B(n) = n(n-1)//2` ARI formula `>= 0.83` on every experiment.
3. **Adaptive retention & singlet transfer** (`verifier.py:187-209`, `731-754`, `1091-1097`): Verified `trusted_retain` matches `bridge.retain` (`np.var(..., axis=0)` ddof=0, stable descending sort, `keep_n = (2 * w) // 3`, zeroing discarded columns in both inherited stats and next-lane left-block reads), and verified all generator parameter ranges (`K`, `L`, `N`, `M`, `rho`, `rate`, `burst`, `minor`, `prior`, min 26 singlets/donor, min 12 covered loci/block) strictly lie within the ranges documented in `CONTRACT.md`.
4. **Compiled Rust projection operator** (`engine.rs:1-174` vs `CONTRACT.md`): Verified 3-pass annealing schedule (`t = 0, 1, 2`), exact `q_h = -50 z* + 27 z_h - 2D` transform, float32 precision, lock preservation, and pseudocount removal (`a - 1`, `d - 2`).

---

## 7. Final Recommendation

All hard-reject gates pass with zero defects. Approve immediately as **`ready_for_luna`** (score **97 / 100**).
