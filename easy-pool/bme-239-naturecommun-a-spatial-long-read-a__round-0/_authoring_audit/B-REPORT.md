# Role B Blind Independent Verifier Report (`bme-239-naturecommun-a-spatial-long-read-a`)

## 1. Pre-Check & Blind Independence Audit
- **Strict Blindness**: Designed, calibrated (against an independent blind reference solver built purely from `CONTRACT.md`), and froze the entire hidden verifier under `tasks/bme-239-naturecommun-a-spatial-long-read-a/tests/` BEFORE running or inspecting `tasks/bme-239-naturecommun-a-spatial-long-read-a/solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`; zero paper title/author/venue/DOI/arXiv/GitHub URL leaks and zero local usernames, hostnames, internal paths, or mirror URLs found.
- **Container & Base Image Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch caps, and requires zero internet access (`allow_internet = false`).
- **Real-BME-Systems Authenticity**: Verified authentic split-tag spatial long-read transcriptomics codebase (`anchors.BarcodeDetector` with `Bio.Align` + k-mer indexing, `families.UMIFilter` with isoform exon/span representative ranking, and `pipeline.process` orchestration). `CONTRACT.md` is unambiguous, mathematically self-consistent, and free of undocumented traps.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
- **Entrypoint**: `tests/test.sh` (`chmod +x`), `trap cleanup EXIT`, sets 2-thread caps, runs `tests/grade.py`, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of checks pass, else `0.0`) even on candidate crash/OOM/timeout.
- **Clean Read-Only Isolation (`tests/grade.py` + `tests/worker.py`)**:
  - Copies only regular (non-symlink) top-level `.py` and `.so` files from `/workspace` into an ephemeral temp directory, excluding reserved `anchors.py`, `families.py`, `pipeline.py`, `worker.py`, `smoke.py`.
  - Supplies immutable original `anchors.py`, `families.py`, and `pipeline.py` from `tests/fixed_modules/`, marks the staging directory read-only (`a-w` while preserving execute bit on `.so` libraries), and runs a single persistent isolated Python worker (`python3 -I`) with `RLIMIT_AS = 2688 MiB`, dedicated pipe FDs (immune to stdout/stderr noise), and a `580.0s` whole-suite deadline.
  - **Anti-Bypass Enforcement**: Snapshots `BarcodeDetector.find_barcode_umi`, `UMIFilter._process_duplicates`, and base `__init__` before importing candidate modules; verifies subclassing, zero overriding/monkey-patching at init and after every panel, and retained base initialization.
- **Suite A — Structural Invariants, Boundary & Determinism (7 cases)**:
  1. `stage_workspace` (regular files, no symlinks, required hooks present)
  2. `anti_bypass_and_init` (inheritance, zero monkey-patching, base init retained)
  3. `edge_minimal_1x1x1` (`W=1, G=1, N=1`)
  4. `edge_hamming1_pair` (`W=2` Hamming-1 pair, `G=1`, arbitrary gene ID `999`)
  5. `edge_arbitrary_gene_ids` (non-contiguous & negative gene IDs `-5, 1000003, 0`)
  6. `edge_max_whitelist_128` (`W=128, G=4`)
  7. `edge_determinism` (canonical identical output across repeated invocations in persistent worker)
- **Suite B — 12 Adversarial Regimes × 3 Independent Panels = 36 Hidden Panels + 5 Aggregate Checks (17 cases, 65 quantitative SLA comparisons)**:
  All 36 panels strictly follow `CONTRACT.md`'s exact sequence structure (`Primer[21] + B_L[8] + Linker[18] + B_R[6] + UMI[9, last 2 in ACG] + Tail[30T] + Insert`), exact uniform quality distributions (`Correct: 9..23`, `Sub: 5..16`, `Ins: 5..15`, `Insert: 15`), uniform random valid UMIs, non-overlapping 120+120 bp windows, and 2–3 exon blocks in `[0, 4096]` with ±4 bp jitter, shortening/exon loss, coincidental endpoints, and lower reporting limit:
  1. `01_baseline_balanced`: Balanced spots/genes (`W=64, G=8`), moderate substitution/indel/truncation.
  2. `02_dense_hamming1_spots`: Dense Hamming-1 neighborhoods in both `B_L` and `B_R` (`W=96`) + read-level error heterogeneity.
  3. `03_heavy_left_truncation`: 42% truncated reads heavily losing `B_L` (`cut=26..29`) across shared-`B_R` barcode groups (`W=64`).
  4. `04_high_indel_tag_region`: Elevated insertion/deletion stress (`p_ins=0.013, p_del=0.012`) + read heterogeneity across anchors, tags, and UMI.
  5. `05_exposed_end_error_burst`: 3.2× error burst on the first 16 exposed bases after truncation + Hamming-1 tags.
  6. `06_shallow_depth_singletons`: Low amplification depth (22% singletons, 36% depth-2) testing quality-aware UMI repair and consensus.
  7. `07_deep_crowded_gene_umi`: Skewed gene expression (`G=6`, dominant gene crowding) inducing natural random UMI neighbors within gene/spot, separated by exons.
  8. `08_severe_insert_shortening`: 40% shortened reads (50% losing an outer exon from 3→2 exons) + 30% coincidental endpoints + shared-`B_R` tags.
  9. `09_reverse_strand_anchor_noise`: 85% reverse-complemented reads + elevated anchor noise (`1.6×`) stressing linker/primer fallbacks.
  10. `10_unbalanced_spot_abundance`: Max whitelist (`W=128`), Zipf-skewed hot/cold spots with Hamming-1 neighbors around hot spots.
  11. `11_polyt_homopolymer_stress`: 4× homopolymer error/indel stress in the 30T poly-T tail breaking naive `find_polyt_start`.
  12. `12_combined_scale_adversarial`: Combined multi-stress large panel (`W=128, G=16`, ~3000 reads/panel) combining truncation, H-1/shared-`B_R` tags, exposed bursts, indels, tail noise, and exon shortening.

Total tracked verifier cases: **24** (7 structural/boundary/determinism + 12 regime-level multi-metric gates + 5 aggregate SLA gates; 65 underlying numeric threshold comparisons across 36 hidden panels).

## 3. Wrong-Control & Independent Calibration Discrimination Matrix
All controls were executed inside fresh Docker containers against the frozen `/tests/test.sh` (private control scripts kept in `authoring/.../b-controls/`):

| Control / Solver | Reward | Pass/Total | Time (s) | Spatial (≤0.0187) | Identity (≤0.05625) | Family (≤0.0301) | Phantom (≤0.155) | Lost Rep (≤0.133) | Failure Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` (untouched starter) | **0.0** | 8/24 | 31.58 | 1.00000 | 1.00000 | 1.00000 | 0.00000 | 1.00000 | Empty dict abstention; fails 12/12 regimes & 4/5 aggregates |
| `ctrl2_bypass` (overrides `find_barcode_umi`) | **0.0** | 1/3 | 0.13 | — | — | — | — | — | Immediately rejected by `ANTI_BYPASS` check |
| `ctrl3_naive` (anchors + exact-key grouping) | **0.0** | 7/24 | 30.80 | 0.16461 | 0.38696 | 0.45832 | 1.52464 | 0.39298 | Fails 12/12 regimes & 5/5 aggregates |
| `ctrl4_strong_classical` (linker Bio.Align + full-WL edit + poly-T + UMI-tools directional) | **0.0** | 7/24 | 126.26 | 0.12292 | 0.15628 | 0.17212 | 0.56437 | 0.19124 | Fails 12/12 regimes & 5/5 aggregates |
| `ctrl4b_strong_plus` (+ q-weighted tags + exact-UMI truncation rescue) | **0.0** | 7/24 | 104.78 | 0.05364 | 0.12627 | 0.13472 | 0.45753 | 0.16487 | Fails 12/12 regimes & 5/5 aggregates (1.24×–4.48× over ceilings) |
| `ablation_no_cross_bc_rescue` (near-oracle C Pair-HMM + exons + UMI MSA, no cross-tag rescue) | **0.0** | — | ~38 | 0.10402 | 0.07065 | 0.07271 | 0.24399 | 0.09381 | Fails 4/5 aggregates (24/65 numeric checks) |
| `blind_ref` (Role B independent blind solver + ARM64 `.so`) | **1.0** | 24/24 | 62.37 | 0.00613 | 0.03469 | 0.02401 | 0.11190 | 0.05933 | Passes 24/24 (binding headroom: 20.2% family, 27.8% phantom) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed via native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, `0` exceptions, `24/24` cases passed, verifier runtime `48.36s` (Harbor job total `63s`), **`12.4×` margin** under `verifier.timeout_sec = 600.0` (`>= 4×` required).
- **`nop`**: `reward = 0.0`, `0` exceptions, `8/24` cases passed (fails all 12 regimes & 4/5 aggregates), verifier runtime `40.21s` (Harbor job total `55s`).

### Harbor `oracle` Aggregate & Worst-Regime Headroom Table
| Metric | Aggregate Ceiling | Oracle Aggregate | Aggregate Headroom | Regime Ceiling | Oracle Worst Regime | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Spatial (Top-2 mean) | 0.01870 | 0.00624 | **66.6%** | 0.0206 | 0.0078 (`12_combined`) | **62.1%** |
| Identity | 0.05625 | 0.02031 | **63.9%** | 0.1090 | 0.0425 (`10_unbalanced`) | **61.0%** |
| Family Disagreement | 0.03010 | 0.00901 | **70.1%** | 0.0540 | 0.0309 (`10_unbalanced`) | **42.8%** |
| Phantom Molecules | 0.15500 | 0.04640 | **70.1%** | 0.2670 | 0.0681 (`12_combined`) | **74.5%** |
| Lost Representatives | 0.13300 | 0.04780 | **64.1%** | 0.2400 | 0.0878 (`10_unbalanced`) | **63.4%** |

Every continuous SLA has generous (`>= 42.8%` per-regime, `>= 63.9%` aggregate) oracle headroom while every wrong control — including `ctrl4_strong_classical`, `ctrl4b_strong_plus`, and a near-oracle single-mechanism ablation — decisively fails `0.0`. Temporary verification image `bmebench-b-bme-239-naturecommun-a-spatial-long-read-a:verify` was removed cleanly. **Verdict: `ready_for_c`.**
