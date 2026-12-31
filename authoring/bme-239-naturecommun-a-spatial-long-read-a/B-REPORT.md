# BME-Bench v1.0 — Role B Blind Independent Verifier Report

- **Task ID**: `bme-239-naturecommun-a-spatial-long-read-a`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (offline CPU verification, 2 CPUs, 4096 MiB container RAM, 2688 MiB worker `RLIMIT_AS`)
- **Verdict**: **`ready_for_c`** (Harbor `oracle = 1.0`, `nop = 0.0`, `118/118` checks pass, `8/8` wrong controls fail `0.0`, binding headroom `16.11%–23.43%` across all five continuous axes)

---

## 1. Strict Blind Pre-Check & Authenticity Audit

Prior to inspecting `solution/` or prior authoring reports, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited:

- **Day-1 Anonymity & Zero Provenance Leaks**: **PASS.** Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Standard GPL v2 institutional copyright notices remain in `LICENSE`/`GPL2.txt`. Zero symlinks.
- **Docker Base Image & Hygiene**: **PASS.** `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64`, preserves default `root` user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: **PASS.** Grounded directly in the upstream spatial long-read split-barcode detection (`anchors.py`: `KmerIndexer`, `Bio.Align.PairwiseAligner`, `find_polyt_start`, `BarcodeDetector`) and splice-aware UMI deduplication/representative selection (`families.py`: `ReadAssignment`, `UMIFilter._process_duplicates`, `pipeline.py`: 4-batch online `Stream`).
- **`CONTRACT.md` Consistency**: **PASS.** All five loss definitions, exact binary64 accumulation rules, representative ranking tie-breaks `(num_exons, span, -read_id)`, cassette layout, quality score distributions (`9–23` match, `5–15` insertion, `5–16` substitution, `15` insert), fragment-start geometry (`25–210` bp upstream of latent exclusive 3' end inside terminal exon), and all 110 continuous limits (25 primary + 60 prep-condition + 25 combined) are unambiguous and internally consistent.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Designed independently from `CONTRACT.md` and `environment/*.py`:

- **`tests/test.sh`**: Executable Harbor entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, crash-safe fallback writing `reward.txt` and `results.json`).
- **`tests/fixed_modules/{anchors.py,families.py,pipeline.py}`**: Byte-identical pristine copies of upstream modules so `/workspace` tampering cannot subvert verification.
- **`tests/worker.py`**: Persistent isolated Python (`python3 -I`) worker subprocess with `RLIMIT_AS = 2688 MiB`, clean read-only module directory (`0555` dir, `0444` `.py`, `0555` `.so`) first on `sys.path`, dedicated binary pipe FDs for lockstep online RPC (`init_stream`, `push_batch`, `shutdown`) so candidate stdout/stderr cannot interfere, strict import-order snapshots of `anchors`/`families` BEFORE importing `pipeline`/`caller`/`umi_filtering` (catching import-time and runtime monkeypatching), inheritance verification, input immutability checks, and exact built-in Python type checks (`type(tag) is str`, `type(umi) is str`, `type(rep_id) is int`).
- **`tests/generator.py` & `tests/verify.py`**: Deterministic SHA-256-seeded hidden workload generator and exact unrounded binary64 scorer organized into **7 hidden families (118 mandatory checks)**:
  1. **`structural_invariants` (8 checks)**: single-read minimal (`short_reads={}`, `fragment_starts=None`); close tags (1-bp left diff + shared 6-bp right segment) with mixed fwd/RC orientation and empty batch `[]`; arbitrary negative/noncontiguous gene IDs (`-42, -7, 1000003`) with missing genes; 128-tag max whitelist across 4 batches; fully corrupted 240-bp random windows; cross-panel determinism & non-interference in the same interpreter; anti-bypass & input immutability; causal zero-lookahead batch-0 invariance across diverging subsequent batches.
  2. **`primary_wash` (5 checks across 19 panels)**: progressive prefix clipping across batches 0–3 up to full 29-bp primer+left-BC loss with dense shared-right-segment collision groups (`62%` shared right, `36%` 1-bp left neighbors).
  3. **`primary_burst` (5 checks across 19 panels)**: elevated substitution and indel cassette error with exposed-end (`1.6×`) and 30-T homopolymer (`1.8×`) error concentration and per-read burstiness.
  4. **`primary_crowd` (5 checks across 19 panels)**: skewed spot/gene expression (`skew_alpha=0.45`), enriched 1-bp UMI neighbors (`24%`), nearby alternative 3' ends in shared terminal exons, reduced short-read capture (`82%`), and elevated within-gene recombinant burden.
  5. **`primary_reload` (5 checks across 19 panels)**: abrupt batch-1 degradation (heavy clipping up to 29 bp, high error, 27% recombinant surge) and abrupt batch-3 clean recovery under a `2.6×` unmatched short-read decoy pool.
  6. **`primary_pooled` (5 checks)**: exact binary64 pooled means across the four primary regimes in table order.
  7. **`robustness_prep_conditions` (85 checks across 76 additional panels)**: 19 additional panels per regime cycling 3 library preparation conditions (`cond 0`: `1.45×` wider fragment-start dispersion + higher outlier rate; `cond 1`: reduced short-read capture + elevated short-read 1-bp UMI errors; `cond 2`: sharper expression skew + denser 1-bp UMI crowding + higher PCR UMI error), checking all `12 × 5 = 60` prep-condition limits (`1.6×` combined regime limit), all `4 × 5 = 20` combined regime limits, and all `5` combined pooled limits.

---

## 3. Discrimination Control Matrix (8 Independent Wrong Controls)

All controls were evaluated against the frozen `tests/` suite inside Docker (`--rm --cpus=2` with all four thread variables set to `2`) or native Harbor 0.28.0. All **8/8** wrong controls scored **`0.0`**, failing across all scored families (or immediately on anti-tamper):

| Candidate | Category | Reward | Checks Passed | Verify Time | Combined Pooled Spatial (`<=0.0253`) | Combined Pooled Family (`<=0.0651`) | Combined Pooled Phantom (`<=0.0499`) | Combined Pooled Lost Rep (`<=0.0893`) | Combined Pooled Escape (`<=0.1906`) | Failing Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`nop`** (Harbor) | Untouched starter | **0.0** | 52/118 | 35.4s (51s Harbor) | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | All 6 scored families |
| **`ctrl2_bypass`** | Role B monkeypatch bypass | **0.0** | 0/1 | 0.2s | — | — | — | — | — | `execution` (anti-tamper caught `find_barcode_umi` override at import) |
| **`ctrl3_naive`** | Role B decoupled heuristic | **0.0** | 20/118 | 38.9s | 0.0424 | 0.3498 | 0.9635 | 0.3878 | 1.0000 | All 6 scored families |
| **`ctrl4_strong_baseline`** | Role B indel-aware DP + SR + UMI collapse + within-family filter | **0.0** | 11/118 | 75.9s | 0.1323 | 0.2388 | 0.3618 | 0.2568 | 0.3713 | All 6 scored families |
| **`a_decoupled_or_static`** | Stateless per-batch solver | **0.0** | 58/118 | 44.7s | 0.0358 | 0.1445 | 0.0399 | 0.1803 | 0.2776 | All 6 scored families |
| **`a_strong_competent_baseline`** | Native C++ aligner + splice + fragment evidence + history | **0.0** | 67/118 | 52.3s | 0.0130 | **0.1179** | 0.0256 | **0.1697** | **0.3223** | All 6 scored families (Family, Lost rep, Escape) |
| **`a_r0_winner`** | Archived Round 0 winner | **0.0** | 30/118 | 64.7s | 0.0068 | **0.2027** | **0.2439** | **0.3239** | **1.0000** | All 7 families (incl. structural_invariants) |
| **`a_r1_winner`** | Archived Round 1 winner | **0.0** | 39/118 | 94.7s | **0.0313** | **0.0725** | **0.4672** | **0.2212** | **0.7974** | All 6 scored families |
| **`oracle`** (Harbor) | Reference `solution/` | **1.0** | **118/118** | **37.9s** (57s Harbor) | **0.0173** | **0.0499** | **0.0360** | **0.0722** | **0.1536** | **None (0 failures)** |

---

## 4. Native Harbor 0.28.0 Double Baseline & Headroom Audit

- **Harbor `oracle`**: `reward.txt == 1.0`, `0` exceptions, `oracle_verify_sec = 37.923s` (`57s` total Harbor wall time). Outer `verifier.timeout_sec = 600.0s` provides **15.8×** runtime margin (`>= 4×` required).
- **Harbor `nop`**: `reward.txt == 0.0`, `0` exceptions, `verify_sec = 35.354s` (`51s` total Harbor wall time).
- **Post-Repair Verification of `solution/`**: Confirmed Role A resolved both prior Round 2 defects: `umi_filtering.py` now uses pairwise-compatible clustering capped at UMI edit distance `<= 2` with catalog/quality neighbor guards, and `fit_offset()` estimates empirical within-gene fragment-start spread via per-key median + scaled MAD (`1.4826 * mad`) rather than hardcoding `sigma = 8.3`.

### Binding Oracle Headroom Across All 110 Continuous Checks

Every continuous axis lands cleanly inside the `15%–24%` binding headroom sweet spot:

| Loss Axis | Tightest Check | Oracle Loss | `CONTRACT.md` Limit | Binding Headroom |
|---|---|---:|---:|---:|
| **Spatial** | `combined_crowd_spatial` | `0.023306` | `0.030309` | **+23.11%** |
| **Family** | `combined_pooled_family` | `0.049901` | `0.065064` | **+23.31%** |
| **Phantom** | `combined_burst_phantom` | `0.040949` | `0.053481` | **+23.43%** |
| **Lost representative** | `combined_crowd_lost_rep` | `0.110103` | `0.131243` | **+16.11%** |
| **Escape** | `combined_pooled_escape` | `0.153612` | `0.190587` | **+19.40%** |

### Combined & Primary Oracle Summary Table

| Scope | Spatial (Lim) | Family (Lim) | Phantom (Lim) | Lost Rep (Lim) | Escape (Lim) |
|---|---:|---:|---:|---:|---:|
| **Primary `wash`** | 0.011635 (0.041292) | 0.033203 (0.050731) | 0.017598 (0.153890) | 0.051300 (0.111781) | 0.120053 (0.242333) |
| **Primary `burst`** | 0.015920 (0.049437) | 0.050288 (0.080865) | 0.044547 (0.186274) | 0.062907 (0.129025) | 0.142329 (0.270502) |
| **Primary `crowd`** | 0.024103 (0.056416) | 0.073963 (0.098453) | 0.042277 (0.246057) | 0.115831 (0.175956) | 0.208828 (0.364335) |
| **Primary `reload`** | 0.014073 (0.054879) | 0.036976 (0.071918) | 0.026236 (0.197225) | 0.056111 (0.137014) | 0.128410 (0.293798) |
| **Primary `pooled`** | 0.016433 (0.049825) | 0.048608 (0.074474) | 0.032664 (0.193221) | 0.071537 (0.136578) | 0.149905 (0.288795) |
| **Combined `wash`** | 0.012858 (0.022211) | 0.033792 (0.049863) | 0.021351 (0.030554) | 0.049559 (0.069998) | 0.118236 (0.154519) |
| **Combined `burst`** | 0.016158 (0.025051) | 0.048223 (0.064112) | 0.040949 (0.053481) | 0.063145 (0.085910) | 0.136257 (0.182569) |
| **Combined `crowd`** | 0.023306 (0.030309) | 0.075202 (0.098437) | 0.046793 (0.067676) | 0.110103 (0.131243) | 0.217247 (0.288435) |
| **Combined `reload`** | 0.016884 (0.027607) | 0.042386 (0.066193) | 0.034754 (0.063099) | 0.066030 (0.093804) | 0.142709 (0.194836) |
| **Combined `pooled`** | 0.017302 (0.025273) | 0.049901 (0.065064) | 0.035962 (0.049892) | 0.072209 (0.089308) | 0.153612 (0.190587) |

---

## 5. Docker & Environment Cleanup

- Removed temporary manual verification image `bmebench-b-bme-239-naturecommun-a-spatial-long-read-a:verify` (`docker rmi -f`).
- Verified zero orphaned containers running or exited from the verification image.
- Private Role B controls remain isolated under `authoring/bme-239-naturecommun-a-spatial-long-read-a/b-controls/roleb_v1/` and are not present under `tasks/`.
