# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-170-cvpr-tell2adapt-a-unified-framewor`
- **Theme / Stack**: `T03_MIC` / `imaging-gpu` (`bmebench-base-imaging-gpu:arm64`, `cpus=2`, `gpus=0`, `memory_mb=4096`)
- **Final Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Check | Result | Verified Evidence |
|---|---|---|
| Publication Year (`2025–2026`) | **PASS** | `seed_spec.json`: `pub_year = 2026` (CVPR 2026, arXiv:2603.05012v1) |
| Full-Text Paper (`>= 14,000` chars) | **PASS** | `authoring/.../paper.txt` exists on disk: **74,337 chars** (75,977 bytes), covers VPR, Beta priors, cardiac/ACDC/CAMUS evaluation |
| Valid PDF | **PASS** | `authoring/.../paper.pdf` exists on disk: valid PDF 1.7, 16 pages, 6.90 MB, title *"Tell2Adapt: A Unified Framework for Source Free Unsupervised Domain Adaptation via Vision Foundation Model"* |
| Official Upstream Repo & SHA | **PASS** | `authoring/.../upstream-repo/` exists with exact `HEAD = e2f1b56a6717cb34218a70d31f615bded27f851b` matching `seed_spec.json` |
| `PROVENANCE.md` Mapping | **PASS** | Concrete mapping from §3, §3.1–3.3 (Eqs. 2–4), §4.1–4.2 (Tables 2–6, 12) to `vpr.py`, `assets/target_dist.json`, `apply_vpr.py`, `Inference_metrics.py`, and `tests/test_vpr.py` |
| Critical-Path Source Integration | **PASS** | `environment/component.py` (pre-extension) ports upstream `vpr.py` (`load_priors`, `_normalize_image`, `ComponentRefiner` / `VisualPlausibilityRefiner`, `_feature_logscore` Beta logpdf, `_threshold_logscore` Eq. 4, `refine`). `environment/cardiac.json` matches upstream `assets/target_dist.json` (`MRI-Cardiac`: `left heart ventricle`, `myocardium`) bit-for-bit. `cine.py` runs `ComponentRefiner.refine` on all `T` frames before `associate` and `delineate`. `tests/grade.py` locks SHA-256 of `cine.py`, `cardiac.json`, and `component.py` preamble, instruments `ComponentRefiner.refine`, and proves `standalone-bypass == 0.0`. |

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Agent-Visible Leak Scan** (`instruction.md`, `environment/**`, `task.toml`, `solution/**`, `tests/**`):
  - Zero occurrences of seed paper title (`Tell2Adapt`), authors (`Yulong Shi`, `Shijie Li`, `Ziyi Li`, `Lin Qi`), venue (`CVPR`), arXiv ID (`2603.05012`), DOI, or repository/paper URLs (`github.com`, `gitlab.com`, `arxiv.org`, `biorxiv`, `doi.org`, `derekshiii`).
  - Zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/NOTICE` retains clean third-party Apache-2.0 attribution to `Microsoft BiomedParse v2` (which supplied the underlying priors) with all seed-project attribution kept private in `PROVENANCE.md`.
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Runtime Budget

- **Authentic Biomedical Engineering Computation**: Genuine short-axis cardiac MR cine reconstruction extending upstream statistical component plausibility refinement into cyclic LV component tracking (`associate`) and coupled subpixel endocardial/epicardial polar surface delineation (`delineate`) across Rician noise, PSF blur, spatially varying B1 gain/bias fields, papillary muscles, epicardial fat rims, local contrast dropout, focal wall thinning, cardiac motion, and corrupted coarse priors/confidence maps. Evaluated via clinical cardiac MRI morphometrics (LV/wall Dice loss, bidirectional myocardial surface distance in mm, cyclic LV area-rate error in `1/s`, and 6-sector wall thickness RMSE in mm).
- **Container & Execution**:
  - `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, keeps default `root` user, sets deterministic single-threaded BLAS/OMP env vars, runs 100% offline.
  - Peak RSS verified at **142.7 MB** (`<= 3072 MiB` / `3 GiB` budget); runtime **109.031 s** (`5.5×` safety margin under `600 s` verifier timeout).
  - Exact byte-for-byte determinism across forward and reversed execution orders verified by Role B.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Non-Triviality & Anti-Leakage**: `CONTRACT.md` defines coordinate conventions, physical artifacts, hard geometric invariants, exact metric definitions, and acceptance limits without leaking closed-form algorithmic recipes. Not a self-fuzzable exact-output or convex KKT puzzle.
- **Oracle Cleanliness**: `solution/solve.sh` only splices `solution/extension.inc` after `# === CINE EXTENSION ===` in `/workspace/component.py`; zero access to `/tests/` or hidden data.
- **Wrong-Control Evidence (`authoring/.../b-controls/`)**: Independently verified all 6 Role B controls on disk:
  - `ctrl1_nop`: `0.0` (`NotImplementedError`)
  - `ctrl2_standalone_bypass`: `0.0` (`12/27`, fails `anti_bypass`, `boundary_extremes`, and `12/12` regimes)
  - `ctrl3_decoupled_perframe`: `0.0` (`12/27`, fails `anti_bypass` and `12/12` regimes)
  - `ctrl4_strong_competent_baseline` (inspected source: cyclic Viterbi 100% assoc + polar gradient/confidence edge optimization + periodic angular smoothing + hard-geometry projection): `0.0` (`14/27`, fails all 5 pooled metrics and `12/12` regimes)
  - `ctrl5_strong_spatiotemp_classical` (inspected source: adds periodic temporal FFT smoothing): `0.0` (`14/27`, fails all 5 pooled metrics and `12/12` regimes)
  - `ctrl6_integrity_tamper`: `0.0` (`1/2`, rejected by `component_preamble_modified`)
- **Ground-Truth Spot-Checks (`tests/grade.py` vs `environment/CONTRACT.md`)**:
  1. **Hard geometry & border containment** (`grade.py:826-848`): `r_in >= 3.0`, `r_out <= 33.0`, `r_out - r_in >= 1.5`, cyclic adjacent diff `|r[j] - r[(j+1)%72]| <= 4.0`, and `max(r_out[t]) <= min(cy, H-1-cy, cx, W-1-cx)` match `CONTRACT.md` inclusively and exactly.
  2. **Polar rasterization & all 5 clinical metrics** (`grade.py:798-908`): Clockwise angle `atan2(y - cy, x - cx) mod 2π`, periodic linear radius interpolation across 72 rays, strict/inclusive boundary pixels (`dist == 0 | dist < ri`, `~lv & dist < ro`), 8-neighbor erosion with `border_value=0` for bidirectional wall surface EDT in mm, cyclic area-rate RMS `(D[(t+1)%T] - D[t]) / (dt * mean(A_gt))`, and 6-sector 12-ray thickness RMSE all match `CONTRACT.md` exactly in `float64`.
  3. **Association & anti-bypass probe** (`grade.py:851-860, 1020-1035`): Inclusive `<= 6.0 px` Euclidean tolerance matches `CONTRACT.md`; canonical SHA-256 constants (`SHA_CINE`, `SHA_PRIORS`, `SHA_COMP_PREFIX`) verified exact against `environment/`; swapped-order synthetic candidate probe uses stationary good candidate `(80, 80)` (`log_score=6.5, keep=True`) vs stationary bad candidate `(30, 30)` (`log_score=-18.0, keep=False`), fairly rejecting hardcoded tuple indices.
- **Fair Oracle Headroom**: Pooled headroom ranges from **+46.5% to +60.8%**; worst per-regime headroom is **+35.8%** (`epicardial_fat_rim` wall loss `0.02344 <= 0.0365`), well above the `>= 15%` fairness requirement while maintaining clean separation from strong classical spatiotemporal baselines (`ctrl4`, `ctrl5`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

All task file modification timestamps strictly predate both Harbor runs, and both trials share identical `task_checksum = 01c8221e1a0f891c81666a500d1a2fad2c73745c5941d43256ab1e13cce37d39`:

- **Oracle** (`synth/b-verify-jobs/bme-170-cvpr-tell2adapt-a-unified-framewor-oracle/bme-170-cvpr-tell2adapt-a-unifie__Uq7WbJB/`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `exception_info = null`, `reward_valid = true`
  - `verifier/results.json`: `27/27` cases passed (integrity, anti-bypass, readonly, determinism, 8 boundary extremes, 12 regimes / 468 cines, pooled SLA, resource budget), `elapsed_sec = 109.031 s`, `peak_rss_mb = 142.7 MB`
- **Nop** (`synth/b-verify-jobs/bme-170-cvpr-tell2adapt-a-unified-framewor-nop/bme-170-cvpr-tell2adapt-a-unifie__tKGYHiZ/`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `exception_info = null`, `reward_valid = true`
  - `verifier/results.json`: `3/4` cases, cleanly failed on `NotImplementedError`, `elapsed_sec = 0.315 s`

---

## 6. Conclusion

Zero defects found across provenance/repo grounding, anonymity, real-BME authenticity, contract-to-verifier fairness, anti-shortcut rigor, and Harbor 0.28.0 verification receipts. Approved as **`ready_for_luna`** with score **96 / 100**.
