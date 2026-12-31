# BME-Bench v1.0 — Role B Blind Independent Verifier Report

Task ID: `bme-239-naturecommun-a-spatial-long-read-a` (Round 2, theme `T05_CSB`, stack `compbio-gpu`)  
Verdict: **`needs_a_repair`** (two objective overfitting defects in `solution/umi_filtering.py` exposed by the blind independent `CONTRACT.md` verifier)

---

## 1. Strict Blind Pre-Check Summary

Before inspecting `solution/` or any Round 1/2 authoring reports, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited:

- **Day-1 Anonymity & Zero Provenance Leaks**: PASS. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across all 12 agent-visible files (and all 8 files in the new `tests/` suite). Standard institutional GPLv2 copyright notices remain in `LICENSE`/`GPL2.txt`.
- **Base Image & Root User**: PASS. `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64`, preserves default `root` user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: PASS. Grounded directly in the real upstream spatial long-read split-barcode detection (`anchors.py`: `KmerIndexer`, `Bio.Align.PairwiseAligner`, `find_polyt_start`, `BarcodeDetector`) and splice-aware UMI deduplication/representative selection (`families.py`: `ReadAssignment`, `UMIFilter._process_duplicates`, `pipeline.py`: online 4-batch `Stream`).
- **`CONTRACT.md` Consistency**: PASS. All 5 loss definitions, representative ranking tie-breaks, UMI alphabet rules, fragment-start geometry, isolated worker semantics, and all 25 exact binary64 ceilings are mathematically consistent (every pooled ceiling is strictly `0.9865×` the mean of its 4 regime ceilings).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Designed and frozen completely blind from `CONTRACT.md` alone:

- **`tests/test.sh`**: Executable Harbor entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, crash-safe fallback writing `reward.txt` and `results.json`).
- **`tests/fixed_modules/{anchors.py,families.py,pipeline.py,smoke.py}`**: Pristine upstream modules copied from `environment/` so `/workspace` tampering cannot subvert verification.
- **`tests/worker.py`**: Isolated worker process reusing one Python interpreter across all panels with `RLIMIT_AS = 2688 MiB`, `stdin`/`stdout` redirected to `/dev/null`, clean read-only `workdir` first on `sys.path` (with `/tests` and `/workspace` stripped), lockstep `socketpair` RPC (`INIT_STREAM`, `PUSH_BATCH`, `SHUTDOWN`), strict inheritance & anti-monkeypatch checks before and after every call, input container immutability verification, and `UMIFilter.duplicated_molecule_counts` accounting verification.
- **`tests/generator.py` & `tests/verify.py`**: Deterministic fixed-seed hidden workload generator and exact binary64 `CONTRACT.md` scorer organized into **8 hidden families (36 mandatory checks)**:
  1. `integrity_and_isolation` (4 checks): regular `.py`/`.so` packaging (no symlinks), subclass & unpatched dispatch integrity under `2688 MiB` `RLIMIT_AS`, read-only workdir clean shutdown, whole-suite 580s deadline.
  2. `structural_edge_probes` (5 checks): single-read empty-SR omitted-3rd-arg probe; close tags (1-bp left diff + shared 6-bp right segment) with negative/noncontiguous gene IDs (`-23, 0, 4099`), mixed fwd/RC orientations, and empty intermediate batch `[]`; fully corrupted 240-bp random window pair; maximum 128-tag whitelist with missing genes across 4 batches; repeat-stream determinism and cross-panel non-interference.
  3. `causal_streaming_and_invariants` (2 checks): causal zero-lookahead batch-0 invariance across diverging future batches 1–3; strict per-batch schema, built-in `str` key types, whitelist/UMI-format validity, no duplicate `read_id`, same-gene grouping, increasing ID order, and exact `(num_exons, span, -read_id)` representative verification across all 304 scored batches.
  4. `regime_wash` (5 checks across 19 panels, seeds `710100..710118`): progressive prefix loss through full left segment (`clip` up to 29bp) with shared right-segment collision groups.
  5. `regime_burst` (5 checks across 19 panels, seeds `720200..720218`): elevated substitution/indel base error with exposed-end and poly-T homopolymer concentration.
  6. `regime_crowd` (5 checks across 19 panels, seeds `730300..730318`): skewed spatial/gene expression, high enriched 1-base UMI neighbor fraction, discrete shared isoforms with nearby alternative 3′ ends (38–72 bp), reduced short-read capture.
  7. `regime_reload` (5 checks across 19 panels, seeds `740400..740418`): abrupt batch-1 clipping/error/recombinant degradation and batch-3 recovery under a `2.2×` unmatched short-read decoy pool.
  8. `pooled_sla` (5 checks): unrounded Python binary64 pooled regime means in table order (`wash`, `burst`, `crowd`, `reload`) vs exact `CONTRACT.md` ceilings.

---

## 3. Discrimination Control Matrix & Harbor 0.28.0 Double Baseline

All wrong controls were run inside Docker (`--rm --cpus=2` with all 4 thread limits set to `2`) against the frozen `tests/test.sh`. Native Harbor 0.28.0 double baseline (`oracle` and `nop`) ran with `0` exceptions.

| Candidate | Source | Reward | Checks Passed | Verify Time | Pooled Spatial (`<=0.0498`) | Pooled Family (`<=0.0745`) | Pooled Phantom (`<=0.1932`) | Pooled Lost Rep (`<=0.1366`) | Pooled Escape (`<=0.2888`) | Failure Summary |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`nop`** (Harbor) | Starter workspace | **0.0** | 21/36 | 18.5s (32s Harbor) | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | Failed 15/25 (all 4 regimes: Spatial, Family, Lost rep) |
| **`ctrl2_standalone_bypass`** | Role B control | **0.0** | 1/2 | 0.10s | — | — | — | — | — | Caught immediately by `integrity_and_isolation` (`Caller` inheritance / monkeypatch) |
| **`ctrl3_decoupled_naive`** | Role B control | **0.0** | 13/36 | 14.8s | 0.0515 | 0.2383 | 0.4173 | 0.2667 | 0.9850 | Failed 23/25 across all 4 regimes |
| **`ctrl4_strong_baseline`** | Role B control | **0.0** | 18/36 | 19.4s | 0.0693 | 0.1616 | 0.2660 | 0.1701 | 0.2426 | Failed 18/25 across all 4 regimes (Spatial, Family, Phantom, Lost rep) |
| **`r1_winner`** (archived R1) | `a-controls/r1_winner` | **0.0** | 25/36 | 48.1s | **0.0154** | **0.0449** | 0.2619 | **0.1183** | 0.8046 | Failed 11/25 across all 4 regimes (all 5 Escape, all 5 Phantom, `crowd_lost_rep`) |
| **`a_strong_baseline`** | `a-controls/strong_competent_baseline` | **0.0** | 26/36 | 24.8s | **0.0088** | 0.0921 | 0.0282 | 0.1357 | 0.3406 | Failed 10/25 across all 4 regimes (all 5 Escape, 4 Family, `crowd_lost_rep`) |
| **`oracle`** (Harbor, current `solution/`) | `tasks/.../solution/` | **0.0** | **22/36** | 26.8s (45s Harbor) | 0.0376 | **0.1307** | 0.0227 | **0.1926** | **0.3110** | **Failed 14/25 across all 4 regimes** (all 5 Family, all 5 Lost rep, 4/5 Escape) |
| `calib_bayes` (Role B pure-Py) | Role B blind calibration | 0.0 | 35/36 | 87.3s | 0.0417 | 0.0705 | 0.0893 | 0.0940 | 0.2015 | Passed 24/25 metrics (all `burst`, `crowd`, `reload`, `pooled`; missed only `wash_family` by 0.0028) |
| `counterfactual_fix2` (ephemeral copy of `solution/` + 10-line fix) | Diagnostic only | 0.0 | **35/36** | 23.0s | **0.0247** | **0.0723** | **0.0274** | **0.1005** | **0.2578** | Passed 24/25 metrics (all `wash`, `burst`, `reload`, `pooled`; missed only `crowd_family` by 0.0056) |

---

## 4. Full 25-Metric Table: Current `oracle` vs Controls vs `CONTRACT.md` Ceilings

| Scope | Metric | Ceiling | `oracle` (current) | Margin | `r1_winner` | `ctrl4_strong_baseline` | `calib_bayes` | `counterfactual_fix2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| wash | Spatial | 0.041292 | 0.033529 | +18.8% | 0.0195 | 0.0647 | 0.0377 | 0.0203 (+50.7%) |
| wash | Family | 0.050731 | **0.097450** | **-92.1% FAIL** | 0.0332 | 0.1227 | 0.0535 | 0.0495 (+2.4%) |
| wash | Phantom | 0.153890 | 0.009264 | +94.0% | 0.2502 | 0.1519 | 0.0497 | 0.0082 (+94.7%) |
| wash | Lost rep | 0.111781 | **0.138693** | **-24.1% FAIL** | 0.0822 | 0.1078 | 0.0681 | 0.0675 (+39.6%) |
| wash | Escape | 0.242333 | **0.253396** | **-4.6% FAIL** | 0.8070 | 0.2077 | 0.1627 | 0.2131 (+12.1%) |
| burst | Spatial | 0.049437 | 0.038353 | +22.4% | 0.0131 | 0.0646 | 0.0404 | 0.0266 (+46.1%) |
| burst | Family | 0.080865 | **0.105882** | **-30.9% FAIL** | 0.0346 | 0.1842 | 0.0723 | 0.0663 (+18.0%) |
| burst | Phantom | 0.186274 | 0.017371 | +90.7% | 0.2438 | 0.3694 | 0.1117 | 0.0228 (+87.8%) |
| burst | Lost rep | 0.129025 | **0.174968** | **-35.6% FAIL** | 0.0934 | 0.1729 | 0.1009 | 0.0936 (+27.4%) |
| burst | Escape | 0.270502 | 0.265076 | +2.0% | 0.7572 | 0.2452 | 0.1923 | 0.2173 (+19.7%) |
| crowd | Spatial | 0.056416 | 0.038818 | +31.2% | 0.0150 | 0.0847 | 0.0500 | 0.0261 (+53.7%) |
| crowd | Family | 0.098453 | **0.200121** | **-103.3% FAIL** | 0.0784 | 0.2022 | 0.0924 | 0.1041 (-5.7%) |
| crowd | Phantom | 0.246057 | 0.032761 | +86.7% | 0.2684 | 0.2855 | 0.1058 | 0.0413 (+83.2%) |
| crowd | Lost rep | 0.175956 | **0.275002** | **-56.3% FAIL** | 0.1772 | 0.2337 | 0.1163 | 0.1427 (+18.9%) |
| crowd | Escape | 0.364335 | **0.423780** | **-16.3% FAIL** | 0.8355 | 0.2962 | 0.2581 | 0.3465 (+4.9%) |
| reload | Spatial | 0.054879 | 0.039543 | +27.9% | 0.0138 | 0.0632 | 0.0388 | 0.0258 (+53.1%) |
| reload | Family | 0.071918 | **0.119327** | **-65.9% FAIL** | 0.0333 | 0.1374 | 0.0639 | 0.0693 (+3.6%) |
| reload | Phantom | 0.197225 | 0.031126 | +84.2% | 0.2852 | 0.2571 | 0.0901 | 0.0372 (+81.2%) |
| reload | Lost rep | 0.137014 | **0.181862** | **-32.7% FAIL** | 0.1203 | 0.1659 | 0.0908 | 0.0983 (+28.2%) |
| reload | Escape | 0.293798 | **0.301552** | **-2.6% FAIL** | 0.8185 | 0.2212 | 0.1930 | 0.2545 (+13.4%) |
| pooled | Spatial | 0.049825 | 0.037561 | +24.6% | 0.0154 | 0.0693 | 0.0417 | 0.0247 (+50.4%) |
| pooled | Family | 0.074474 | **0.130695** | **-75.5% FAIL** | 0.0449 | 0.1616 | 0.0705 | 0.0723 (+2.9%) |
| pooled | Phantom | 0.193221 | 0.022630 | +88.3% | 0.2619 | 0.2660 | 0.0893 | 0.0274 (+85.8%) |
| pooled | Lost rep | 0.136578 | **0.192631** | **-41.0% FAIL** | 0.1183 | 0.1701 | 0.0940 | 0.1005 (+26.4%) |
| pooled | Escape | 0.288795 | **0.310951** | **-7.7% FAIL** | 0.8046 | 0.2426 | 0.2015 | 0.2578 (+10.7%) |

---

## 5. Root-Cause Defects in `solution/umi_filtering.py` & Reproducible Counterexample

The blind verifier exposed **two concrete simulator-overfitting defects** in `tasks/bme-239-naturecommun-a-spatial-long-read-a/solution/umi_filtering.py`:

### Defect 1: `SOLUTION_OVERFIT_UMI_OVERMERGE` (`solution/umi_filtering.py` lines 9–21 & 93–105)

`affinity(a, b)` computes:
```python
exact = abs(left[0][0] - right[0][0]) <= 8
return common + 3.9 * exact - 2.55 * lib.distance9(u, t) + log((9 - d) / 5)
```
and clusters reads into `cache[bucket]` using **single-linkage transitive merging** (`max(affinity(m, n) for n in group) > best`) where `best = -10.6 + min(4.8, 1.45 * log(1 + neighbors / 6)) <= -5.8`, **before ever consulting `short_reads`**.

When two distinct authentic molecules in the same `(gene, spatial_tag)` come from the same discrete transcript isoform (`exact == True`, `d <= 8`) — which is standard biology and explicitly required by `CONTRACT.md` (*"Original UMIs include random draws and enriched one-base neighbors"*, *"Different molecules can have identical junctions and coincident ends"*, *"Independent molecules can even have identical mapped extents"*):
- Every 1-base neighbor (`du = 1`) scores `+1.94 >> -5.8` -> **100% merged**.
- Every edit-distance 2, 3, or 4 UMI pair (`du <= 4`) scores `>= -5.71 > -5.8 >= best` -> **always merged** (~20–25% of all random 9-bp UMI pairs have Levenshtein distance `<= 4`!).
- Edit-distance 5 pairs merge whenever `neighbors <= 30`, and single-linkage chaining transitively merges unrelated molecules up to **Hamming distance 9 (0/9 matching UMI bases)**.

**Reproducible Counterexample** (`crowd` panel `seed=730300` in `tests/generator.py`):
- `N=617, C=76, M=166`. Current `solution/` scores `family=0.2137`, `lost_rep=0.3072`, `escape=0.5000`.
- **25 of 151 predicted families merge `>= 2` distinct authentic molecules**, with merged same-tag pair UMI Hamming distance histogram: `{1: 11, 2: 1, 4: 4, 5: 10, 6: 5, 7: 4, 8: 3, 9: 1}`.
- By contrast, on the exact same 76-panel suite, even the archived `r1_winner` (with zero recombinant filtering) gets `pooled_family=0.0449` (`+39.7%`, **3× better** than `solution/`'s `0.1307`), and Role B's 200-line pure-Python `calib_bayes` gets `pooled_family=0.0705` (`+5.3%`) and `pooled_lost_rep=0.0940` (`+31.2%`).

### Defect 2: `SOLUTION_HARDCODED_FRAGMENT_SIGMA` (`solution/umi_filtering.py` line 40 & `solution/infer.cpp` line 169)

`fit_offset()` hardcodes `sigma = 8.3 + 10 / len(sample)**0.5` (~9–10 bp) rather than estimating the within-gene empirical spread (e.g., robust MAD/IQR) of `(3'_end - fragment_start)`. `CONTRACT.md` specifies *"Most distances cluster within a few tens of bases of that preference, with broad outliers"* (no fixed `sigma = 8.3` is stated). Under realistic `sigma = 14–16.5 bp` with 13–16% broad outliers, the hardcoded `8.3` over-rejects valid authentic singletons (hurting `Spatial` and `Lost_rep` vs `a_strong_baseline`'s `Spatial = 0.0088`) while destabilizing `donor - clean` scoring (failing 4/5 `Escape` checks).

### Actionable Fix for Role A (Single-Pass Repair)

1. In `solution/umi_filtering.py`, replace the over-permissive pre-SR single-linkage `affinity()` clustering with UMI-aware clustering that:
   - Never merges reads with UMI edit distance `> 2` (and avoids single-linkage chaining across unrelated UMIs);
   - Checks `short_reads` and base-quality evidence before merging 1-base UMI neighbors (so distinct enriched 1-base neighbor molecules sharing an isoform remain separated, including SR-dropout high-Q pairs).
2. In `fit_offset()`, estimate gene-specific fragment-distance dispersion empirically via robust MAD/IQR of `sample` (with a reasonable floor/ceiling) instead of hardcoding `8.3`.
3. Re-verify via native Harbor `oracle` (`1.0`) and `nop` (`0.0`) against the frozen independent `tests/` suite (which already runs in ~23–27s, giving `> 20×` runtime margin against the 600s timeout, and fails all 6 wrong controls with `0.0`).
