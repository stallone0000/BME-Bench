# BME-Bench Role B Blind Independent Verification Report — `bme-175-naturecommun-high-resolution-detec`

**Verdict:** `ready_for_c` (`harbor_oracle_reward = 1.0`, `harbor_nop_reward = 0.0`, `wrong_controls_failed = 5/5`)

---

## 1. Blind Pre-Check (Agent-Visible Bundle Only)

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed. Verified all 8 public files (`instruction.md`, `task.toml`, `environment/{CONTRACT.md,Dockerfile,pipeline.py,preprocessing.py,postprocessing.py,smoke.py}`) against `PUBLIC-HANDOFF.md` SHA-256 hashes (8/8 exact byte matches). Full text scan confirmed zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, tool names, local usernames, hostnames, internal paths, or mirror URLs.
- **Container & Base Image**: Passed. `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets single-threaded BLAS environment variables (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`), and `task.toml` allocates `cpus=2`, `memory_mb=4096`, `storage_mb=8192`, `gpus=0`, `verifier.timeout_sec=600.0`.
- **Real-BME-Systems Authenticity**: Passed. Genuine single-cell allele-specific copy number inference pipeline preserving upstream allelic state-space construction (`pairsum`, `STATES`), table preparation (`prep_input_table`), batched likelihood normalization (`infer_ploidy`), and maximal-run export (`merge_adjacent_bins`). `CONTRACT.md` specifies exact physical/statistical conventions, structural legality, interface probes, and inclusive accuracy limits with zero ambiguity or undocumented tie-breaks.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-175-naturecommun-high-resolution-detec/tests/`)

Frozen strictly from `CONTRACT.md` with **freshly rotated unseen seeds** (`seed = 948271 + regime_idx * 10037 + panel_idx * 1013` and fresh probe seeds `419283`, `528391`, `637492`, `746583`) prior to inspecting `solution/`:

- `tests/test.sh`: Crash-proof Harbor entrypoint (`trap cleanup EXIT`), copies **only** `pipeline.py`, `preprocessing.py`, and `postprocessing.py` into a fresh temporary directory, executes isolated `python3 -I` under `timeout 570` with `CUDA_VISIBLE_DEVICES=""`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/isolated_worker.py`: Single persistent `python3 -I` worker using dedicated private pipe FDs (keeping `stdin`/`stdout` reserved/redirected), zero Landlock/seccomp interference, checks immutable references/bytecode of all supplied functions and `postprocessing.STATES`, enforces clean working directory, and reports peak RSS (`ru_maxrss`).
- `tests/scoring.py` & `tests/verifier_main.py`: Exact `CONTRACT.md` structural validator (exact tiling, maximal runs, altered length `>= 3`, `>= 1` `(1,1)` background bin separation), exact integer `5 * inter >= 3 * union` (`IoU >= 3/5`) event matching, exact breakpoint symmetric difference, and **16 verification families (89 mandatory checks)**:
  - `integrity_and_anti_bypass` (6 checks): exact SHA-256 of `pipeline.py` and `# EDIT BELOW\n` prefixes of `preprocessing.py`/`postprocessing.py`, isolated import & anti-monkey-patch hooks, legal probe A execution, non-degenerate `evidence` tensor (`ptp > 1e-3` on two nonconstant clean panels), **interleaved `evidence(B)` -> `infer_ploidy(ll_A)` anti-side-channel check**, and direct clean synthetic `post.segment` independence & structural legality check.
  - `boundary_and_determinism` (3 checks): pre/post 36-panel exact byte-for-byte determinism & statelessness probe (`C=24, M=256`), plus valid boundary extremes probe (`C=16, M=192`: contiguous all-cell `TOTAL==0` allelic desert, half-chromosome zero-allele cell, explicit `OBS==0` bins, `A=40,B=0`/`A=0,B=40`, 3-bin chromosome-end events `[0,2]`/`[M-3,M-1]`, scrambled negative/positive `group` IDs).
  - `resource_budget` (3 checks): peak RSS `<= 3 GiB`, wall time `<= 570s`, clean run directory and unpatched hooks.
  - `R01`–`R12` (12 distinct adversarial scDNA regimes × 3 panels each = 36 panels, `C=144, M=1280`, 18 lineages × 8 cells; 72 checks = 12 structural + 60 regime metric checks) + `pooled_sla` (5 checks).

### Hidden Regimes (`tests/generator.py`, Fresh Rotated Seeds)
1. `R01_baseline_balanced`: Balanced diploid-majority panel (`base_exp=115`, `sigma=0.16–0.21`, `ado_mean_len=3.5`, mixed focal 3–9 and longer 10–78 bin tracts).
2. `R02_persistent_dropout_storm`: High-rate persistent homolog dropout (`p_ado_enter=0.016`, `ado_mean_len=7.5` bins) mimicking `(1,0)` deletions and `(2,0)` CN-LOH.
3. `R03_strong_locus_wave`: Strong spatially correlated panel-wide locus bias (`tau_loc=0.28, phi=0.94`) + strong library offsets (`tau_lib=0.34`).
4. `R04_cnloh_and_balanced_gain`: Enriched for depth-ambiguous allelic states (`(2,0)`, `(3,0)` vs `(2,1)`, `(2,2)` vs `(3,1)`), negative group IDs.
5. `R05_focal_events_and_boundaries`: Heavy focal events (`focal_prob=0.65`, 3–9 bins) including chromosome-boundary events.
6. `R06_low_coverage_poisson`: Low depth (`base_exp=38`) with pronounced Poisson shot noise and sparse allelic counts.
7. `R07_high_scatter_heterogeneous_qc`: Wide within-panel cell heterogeneity (`sigma=0.13–0.30`, `error=0.008–0.045`, `precision=20–65`).
8. `R08_sparse_het_deserts`: Contiguous germline homozygous deserts (`p_desert=0.24`, mean 10 bins, `TOTAL=0`).
9. `R09_noisy_baf_high_error`: Elevated haplotype assignment error (`0.030–0.055`) and overdispersed BAF (`precision=16–28`).
10. `R10_subclonal_lineage_conflict`: Partial subclones (`3–5` of 8 carriers), discordant overlapping sibling events (`conflict_prob=0.45`), shuffled negative group IDs.
11. `R11_extreme_library_and_load`: Extreme cell library offsets (`tau_lib=0.42`) and elevated altered load.
12. `R12_coupled_adversarial_stress`: Simultaneous persistent dropout (`ado_mean_len=6.0`), locus waves (`tau_loc=0.24`), library offsets (`tau_lib=0.30`), allelic deserts, subclones, and noisy QC.

---

## 3. Independent Wrong-Control Matrix (`authoring/.../b-controls/`)

All **5** independent wrong controls were executed in isolated `--rm --cpus=2 --memory=4g --network=none` Docker containers against the frozen hidden verifier. All **5/5 scored `0.0`**:

| Control | Reward | Pass / Total | Failed Families | Peak RSS | Elapsed | Pooled Metrics (`P`/`F` vs `CONTRACT.md` ceilings) |
|---|---:|---:|---:|---:|---:|---|
| `01_nop` (untouched starter) | **0.0** | 2 / 4 | 2 | — | 0.91s | `NotImplementedError` on `evidence` |
| `02_standalone_bypass` (zero evidence + global table smuggle, legal runs) | **0.0** | 21 / 89 | 14 | 364.1 MiB | 18.00s | Caught by `evidence_tensor_informative`, `stage_isolation_no_side_channel`, `direct_segment_independence`; `priv=0.9398(F)`, `shar=0.9452(F)`, `fdr=0.9978(F)`, `bin=0.7149(F)`, `bp=0.9845(F)` |
| `03_decoupled_naive` (cell-median RDR, no locus polish, no dropout HMM, no lineage pooling) | **0.0** | 32 / 89 | 13 | 453.4 MiB | 23.18s | `priv=0.2374(F)`, `shar=0.2273(F)`, `fdr=0.7901(F)`, `bin=0.1315(F)`, `bp=0.6942(F)` |
| `04_strong_competent_baseline` (4-round median polish for cell+locus, exact 7.5% dropout + Beta-Binomial, 21-state persistent-dropout Viterbi, 2-pass sibling vote heuristic) | **0.0** | 55 / 89 | 12 | 456.1 MiB | 45.34s | Fails all 5 pooled axes: `priv=0.2046(F)`, `shar=0.1404(F)`, `fdr=0.0664(F)`, `bin=0.0535(F)`, `bp=0.2102(F)` |
| `05_strong_gh_fb_baseline` (7-pt Gauss-Hermite exact Poisson-lognormal + diploid-masked polish + exact Beta-Binomial + 21-state forward-backward persistent dropout + 2-pass soft lineage posterior sharing + legal DP decode) | **0.0** | 74 / 89 | 8 | 453.3 MiB | 130.32s | Fails 8 families & 3 pooled axes: `priv=0.1457(P)`, **`shar=0.0917(F)`**, `fdr=0.0462(P)`, **`bin=0.0321(F)`**, **`bp=0.1878(F)`** |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed native Harbor 0.28.0 (`harbor run -e docker -a oracle` and `-a nop`) against the frozen unseen-seed hidden suite:

- **`harbor nop`**: `reward = 0.0`, `0` Harbor exceptions, verifier elapsed `0.77s` (`2/4` checks passed).
- **`harbor oracle`**: **`reward = 1.0`**, `0` Harbor exceptions, **`89/89` checks passed**, verifier elapsed **`53.28s`** (`verifier.timeout_sec = 600s` is **`11.3×`** oracle verify time, exceeding `>= 4×`), peak RSS **`492.58 MiB`** (`16.0%` of the 3 GiB limit).

### Pooled Comparison: Oracle vs Strong Controls vs `CONTRACT.md` Ceilings

| Metric | `CONTRACT.md` Ceiling | Harbor `oracle` | Oracle Headroom | `05_strong_gh_fb_baseline` | `04_strong_competent_baseline` |
|---|---:|---:|---:|---:|---:|
| `private_miss` | `<= 0.1560` | **`0.1254`** (1041/8303) | **`+19.63%`** | `0.1457` (PASS) | `0.2046` (FAIL) |
| `shared_miss` | `<= 0.0294` | **`0.0190`** (245/12903) | **`+35.42%`** | **`0.0917` (FAIL)** | **`0.1404` (FAIL)** |
| `false_discovery` | `<= 0.0480` | **`0.0374`** (773/20693) | **`+22.18%`** | `0.0462` (PASS) | **`0.0664` (FAIL)** |
| `altered_bin_error` | `<= 0.0265` | **`0.0204`** (9698/475633) | **`+23.06%`** | **`0.0321` (FAIL)** | **`0.0535` (FAIL)** |
| `breakpoint_error` | `<= 0.1495` | **`0.1204`** (9819/81547) | **`+19.46%`** | **`0.1878` (FAIL)** | **`0.2102` (FAIL)** |

### Per-Regime Oracle Summary (All 60/60 Regime Metric Checks Passed)

Regime ceilings: `priv <= 0.2380`, `shar <= 0.0820`, `fdr <= 0.0775`, `bin <= 0.0540`, `bp <= 0.2010`.

| Regime | `private_miss` | `shared_miss` | `false_discovery` | `altered_bin_error` | `breakpoint_error` |
|---|---:|---:|---:|---:|---:|
| `R01_baseline_balanced` | `0.1071` (+55.0%) | `0.0112` (+86.4%) | `0.0372` (+52.0%) | `0.0184` (+66.0%) | `0.1068` (+46.8%) |
| `R02_persistent_dropout_storm` | `0.1357` (+43.0%) | `0.0153` (+81.4%) | `0.0366` (+52.7%) | `0.0159` (+70.5%) | `0.1059` (+47.3%) |
| `R03_strong_locus_wave` | `0.1161` (+51.2%) | `0.0153` (+81.4%) | `0.0303` (+61.0%) | `0.0183` (+66.2%) | `0.1186` (+41.0%) |
| `R04_cnloh_and_balanced_gain` | `0.0853` (+64.2%) | `0.0038` (+95.4%) | `0.0239` (+69.1%) | `0.0145` (+73.1%) | `0.0882` (+56.1%) |
| `R05_focal_events_and_boundaries` | `0.1076` (+54.8%) | `0.0032` (+96.1%) | `0.0284` (+63.4%) | `0.0176` (+67.3%) | `0.0760` (+62.2%) |
| `R06_low_coverage_poisson` | `0.1494` (+37.2%) | `0.0040` (+95.2%) | `0.0277` (+64.3%) | `0.0196` (+63.8%) | `0.1410` (+29.9%) |
| `R07_high_scatter_heterogeneous_qc` | `0.1491` (+37.4%) | `0.0155` (+81.1%) | `0.0393` (+49.3%) | `0.0209` (+61.2%) | `0.1537` (+23.6%) |
| `R08_sparse_het_deserts` | `0.1097` (+53.9%) | `0.0640` (+22.0%) | `0.0568` (+26.7%) | `0.0262` (+51.5%) | `0.1306` (+35.0%) |
| `R09_noisy_baf_high_error` | `0.1488` (+37.5%) | `0.0157` (+80.8%) | `0.0366` (+52.8%) | `0.0215` (+60.3%) | `0.1131` (+43.7%) |
| `R10_subclonal_lineage_conflict` | `0.1201` (+49.5%) | `0.0142` (+82.7%) | `0.0418` (+46.0%) | `0.0202` (+62.7%) | `0.1209` (+39.8%) |
| `R11_extreme_library_and_load` | `0.0907` (+61.9%) | `0.0141` (+82.8%) | `0.0311` (+59.8%) | `0.0156` (+71.1%) | `0.1304` (+35.1%) |
| `R12_coupled_adversarial_stress` | `0.2026` (+14.9%) | `0.0610` (+25.6%) | `0.0654` (+15.7%) | `0.0416` (+23.0%) | `0.1635` (+18.6%) |

---

## 5. Post-Verification Oracle Audit & Hygiene

- Post-verification inspection of `solution/preprocessing.py` and `solution/postprocessing.py` confirmed that all Round-1 defects were genuinely fixed via principled empirical-Bayes modeling (diploid-anchored variance-weighted two-way cell/locus estimation with uncertainty propagation, Newton-Laplace Poisson-lognormal integral, exact 57-state run-length × persistent-dropout scaled forward-backward HMM with 3-round panel Baum-Welch fitting, leave-one-out lineage boundary coupling with tract-normalized carrier-odds peer evidence, and unbiased risk-minimizing legal DP decoding) with zero overfitting or side channels.
- Temporary Docker image `bmebench-b-bme-175-naturecommun-high-resolution-detec:verify` was removed (`docker rmi -f`) and `__pycache__` was purged from `tests/`. Task directory is clean and ready for Role C.
