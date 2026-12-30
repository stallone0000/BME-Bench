# Role B Blind Independent Grader & Verification Report

Task ID: `bme-243-naturemethod-opendvp-an-experiment`  
Verdict: **`ready_for_c`** (all pre-checks, 5/5 independent wrong controls, native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` double baseline, unseen-seed generalization audit, and `>= 15%` headroom requirements passed)

---

## 1. Pre-Check Audit (Day-1 Anonymity, Upstream Authenticity, Contract & Digest Integrity)

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed (`0` matches across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` for paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, and mirror URLs). No symlinks or archives exist.
- **Container & Base Image**: Passed. `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64` and retains the default root user required by Harbor Codex. `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Passed. The starter workspace embeds the real upstream spatial proteomics AnnData workflow (`import_matrix.DIANN_to_adata`, `coverage_qc.filter_features_byNaNs`, `recovery.impute_gaussian`, `recovery.floats_to_str`, orchestrated by `pipeline.analyze`) and evaluates in-place extensions at `coverage_qc.calibrate` and `recovery.recover`.
- **Digest & Contract Alignment**: Passed. All 9 SHA-256 digests match `PUBLIC-HANDOFF.md`, both protected prefixes (`coverage_qc.py` 6631 B up to `def calibrate(`, `recovery.py` 5451 B up to `def recover(`) match byte-for-byte, and all 12 unrounded float64 pooled/worst ceilings in `tests/grade.py` match `environment/CONTRACT.md` exactly.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- **`tests/workload.py`**: Generates 12 distinct adversarial clinical/physical spatial proteomics regimes × 3 replicates = **36 independent paired assays** (`n = 216` runs, 36 per `(slide, niche)` group, `720` noncontaminant proteins + 12 `Cont_` contaminants + 6 `NaN`-gene decoy rows + multi-gene `G;GB` labels + duplicate gene symbols + shuffled metadata CSV order + distinct RT endpoints `[0.0, 1.0]` + opaque categorical isolation windows `W0..W9` independent of biology + exact Euclidean tie distances on selected slides):
  1. `baseline_balanced` — randomized acquisition order, balanced cell mixture & programs, exact Euclidean ties
  2. `slide_confounded_batch` — slide-blocked acquisition (`0..107` vs `108..215`) + systematic slide RT/window/recovery shifts
  3. `abrupt_step_regimes` — niche-blocked order + large abrupt mid-batch step changes in recovery/RT/windows
  4. `raster_spatial_drift` — serpentine spatial `(x, y)` raster acquisition order with smooth technical drift + exact ties
  5. `severe_elution_gaps` — frequent wide contiguous RT elution drop-out gaps across 84/216 runs
  6. `heavy_mnar_censoring` — steep intensity-dependent MNAR censoring
  7. `heavy_ion_interference` — elevated strictly positive co-eluting ion interference + co-elution bursts
  8. `strong_window_distortion` — large drifting & slide-varying categorical `W0..W9` offsets + skewed run order
  9. `nonlinear_cell_mixture` — strong linear-scale 3-population cell-type marker ratios + slide composition shift
  10. `asymmetric_recurrence_programs` — asymmetric predominantly positive recurrence induction under slide-blocked acquisition
  11. `focal_local_hotspots` — strong localized co-expressed biological hotspot modules under raster acquisition + exact ties
  12. `compound_adversarial` — simultaneous skewed acquisition, abrupt + smooth RT/window distortion, elution gaps, MNAR, and bursty positive interference
- **`tests/grade.py` & `tests/test.sh`**:
  - Runs as root inside the Harbor main container with `/tests` restricted (`chmod 700 /tests`, restored via `trap cleanup EXIT`), launching candidate code once in an isolated unprivileged CPU worker (`nobody`, `python3 -I`, `OPENBLAS/OMP/MKL/NUMEXPR/TORCH_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`).
  - Verifies exact SHA-256 digests (`pipeline.py`, `import_matrix.py`), protected prefixes (`coverage_qc.py`, `recovery.py`), world-readable permissions, pre-execution code origin (`__name__`, `__module__`, `co_filename`, `co_firstlineno`) + pre/post function identity & bytecode integrity (anti-bypass against both import-time and runtime monkey-patching), determinism & per-assay independence (repeating `r00_rep0` after all 36 assays with `np.random.seed(0)`, max abs diff `<= 1e-10`), wall time `<= 500 s` (including imports and file reads), peak RSS `<= 3 GiB`, all contract output bounds (`|A| <= 8`, `|mean(A, axis=0)| <= 1e-7`, `X in [0, 40]`), and all 12 unrounded float64 pooled/worst SLA ceilings (`56` total checks).

---

## 3. Discrimination Controls Matrix (`authoring/.../b-controls/`)

All 5 independent wrong controls live privately in `authoring/bme-243-naturemethod-opendvp-an-experiment/b-controls/` and were evaluated against the frozen verifier inside `bmebench-b-bme-243-naturemethod-opendvp-an-experiment:verify` (`--rm --cpus=2`, 2-thread caps):

| Control | Reward | Pass / Total | Response (≤0.0705 / 0.0815) | Missing (≤0.1240 / 0.1350) | Interference (≤0.1180 / 0.1275) | Clean (≤0.1065 / 0.1150) | Contrast (≤0.0515 / 0.0655) | Spatial (≤0.1100 / 0.1340) |
|---|---:|---:|---|---|---|---|---|---|
| `control1_nop` (untouched starter) | **0.0** | 44 / 56 | 1.0171 / 1.2402 (FAIL) | 1.7749 / 2.0434 (FAIL) | 2.2510 / 2.3769 (FAIL) | 1.0098 / 1.2261 (FAIL) | 1.2457 / 2.0446 (FAIL) | 0.5134 / 0.5824 (FAIL) |
| `control2_bypass` (monkey-patch `DIANN_to_adata`) | **0.0** | 5 / 6 | Blocked by anti-bypass check (`Dynamic replacement of protected function`) | — | — | — | — | — |
| `control3_naive` (per-run median + niche mean) | **0.0** | 44 / 56 | 0.7481 / 0.9613 (FAIL) | 0.7429 / 0.9050 (FAIL) | 2.1231 / 2.1983 (FAIL) | 0.7518 / 0.9624 (FAIL) | 0.9018 / 1.6139 (FAIL) | 0.4609 / 0.5290 (FAIL) |
| `control4_strong` (Huber RT+W IRLS + log-linear ridge + rank-8 SVD + global EB) | **0.0** | 44 / 56 | 0.0972 / 0.1236 (FAIL) | 0.2893 / 1.0619 (FAIL) | 0.1621 / 0.1871 (FAIL) | 0.1390 / 0.1655 (FAIL) | 0.1579 / 0.4016 (FAIL) | 0.2714 / 0.2796 (FAIL) |
| `control5_spatial_strong` (Huber RT+W IRLS + spatial RBF smoothing + SVD + per-protein EB) | **0.0** | 44 / 56 | 0.0953 / 0.1213 (FAIL) | 0.4466 / 1.1362 (FAIL) | 0.3247 / 0.3392 (FAIL) | 0.2990 / 0.3152 (FAIL) | 0.1737 / 0.4122 (FAIL) | 0.1775 / 0.2190 (FAIL) |

Both competent classical baselines (`control4_strong` and `control5_spatial_strong`) fail **all 12/12** pooled and worst SLA ceilings cleanly, confirming strong discrimination across all competing axes.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

Executed via native `harbor run -e docker` (`-a oracle` and `-a nop`) with `0` Harbor exceptions:

- **Harbor `oracle`**: `reward.txt = 1.0`, `56 / 56` pass, `0` exceptions, total Harbor runtime `38 s`, `verifier_total_sec = 21.799 s` (`verifier.timeout_sec = 600 s` = **27.5×** >= 4×), `worker_sec = 17.85 s` (`<= 500 s`), `peak_rss = 0.2782 GiB` (`<= 3.0 GiB`), `determinism_ok = True`, `bounds_ok = True`.
- **Harbor `nop`**: `reward.txt = 0.0`, `44 / 56` pass (`12 / 12` SLA fail), `0` exceptions, total Harbor runtime `25 s`, `verifier_total_sec = 11.233 s`.
- **Unseen-Seed Generalization Audit** (`seed_offset=77777` on all 36 assays + `smoke.py` on starter & oracle): `reward = 1.0` (`smoke.py` `API OK`), confirming the repaired `solution/solve.sh` generalizes cleanly without seed overfitting.

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst | Worst Regime | Worst Ceiling | Worst Headroom |
|---|---:|---:|---:|---:|---|---:|---:|
| `response` | 0.056970 | 0.0705 | **+19.19%** | 0.067534 | `nonlinear_cell_mixture` | 0.0815 | **+17.14%** |
| `missing` | 0.099398 | 0.1240 | **+19.84%** | 0.106627 | `asymmetric_recurrence_programs` | 0.1350 | **+21.02%** |
| `interference` | 0.094690 | 0.1180 | **+19.75%** | 0.101773 | `nonlinear_cell_mixture` | 0.1275 | **+20.18%** |
| `clean` | 0.084491 | 0.1065 | **+20.67%** | 0.092323 | `nonlinear_cell_mixture` | 0.1150 | **+19.72%** |
| `contrast` | 0.042138 | 0.0515 | **+18.18%** | 0.055650 | `nonlinear_cell_mixture` | 0.0655 | **+15.04%** |
| `spatial` | 0.092664 | 0.1100 | **+15.76%** | 0.113736 | `asymmetric_recurrence_programs` | 0.1340 | **+15.12%** |

All 12 continuous SLA axes sit cleanly in the **+15.04% to +21.02%** fair oracle headroom sweet spot (`>= 15%` and `<= 24%`). Temporary verification image `bmebench-b-bme-243-naturemethod-opendvp-an-experiment:verify` has been removed and no stray containers or files remain.
