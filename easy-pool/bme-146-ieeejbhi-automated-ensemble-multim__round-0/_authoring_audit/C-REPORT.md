# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-146-ieeejbhi-automated-ensemble-multim`

**Verdict**: **PASS (`ready_for_luna`)**  
**Audit Score**: **96 / 100**  
**Defects**: **0** (zero real defects; two minor non-blocking observations noted below)

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (PASS)
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2025` (IEEE JBHI, DOI `10.1109/jbhi.2025.3530156`, *"Automated Ensemble Multimodal Machine Learning for Healthcare"*), `repo_url = https://github.com/vanderschaarlab/autoprognosis-multimodal`, `head_sha = 14533018dff0ef12f94dd0117666271f74a25fa5`.
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-146-ieeejbhi-automated-ensemble-multim/paper.pdf`: valid PDF 1.5 (`%PDF-1.5`), **24 pages** (`1,283,176` bytes verified via `pdfinfo`).
  - `authoring/bme-146-ieeejbhi-automated-ensemble-multim/paper.txt`: **`59,132` bytes** (`>= 14,000` chars required), full text of arXiv:2407.18227v1.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping from Paper Sections/Figures/Tables (Methods & Fig. 2, Multimodal data integration & Fig. 3, Fusion Ensembles Table 2/S.3–S.5, Explainability & Fig. 5, Experiments Tables 1/2/S.2) to exact upstream repo modules (`src/models.py`, `src/late_fusion/late_fusion.py`, `src/early_fusion/early_fusion_predict_prob.py`, `src/joint_fusion/joint_fusion_predict_prob.py`, `src/utils/ensemble.py`, `src/interpretability_vision.py`, `PAD-UFES/preprocess.py`).
- **Official Upstream Repo & Critical-Path Integration**:
  - `upstream-repo/` verified at exact `HEAD` `14533018dff0ef12f94dd0117666271f74a25fa5` (24 `.py` files).
  - Substantive upstream code is directly executed on the critical path:
    - `environment/src/models.py` preserves upstream `BaseClassifier`, `Classifier` (`Linear -> 32 -> ReLU -> Dropout(0.5) -> Linear(32, 6)`), and `ImageTabularClassifier` (`OrderedDict([("imaging_model", ...), ("classifier", ...)])` concatenating `[hidden_state, tabular_data]`).
    - `environment/src/panel.py` preserves `late_fusion_predict_prob` and the paper's exact 5-member ensemble architecture (`chart`, `photo`, `early` `[chart, z]`, `joint` `[z_adapted, chart]`, and late-fusion probability average).
    - `environment/src/ensemble.py` adapts `search_weights` / `evaluate` (`np.average(val_preds, weights=weights, axis=0)`).
    - `environment/src/interpretability_vision.py` preserves `IntegratedGradientsWrapperJoint` and `IntegratedGradientsWrapperVision` (`custom_forward` returning `.logits`).
  - Anti-bypass verified: `tests/grade.py` checks exact SHA-256 digests of `src/models.py`, `src/panel.py`, `src/review.py`, validates `/workspace/src/*` import paths, and registers PyTorch forward hooks on `panel.fixed` and `panel.joint`. Role B's `ctrl2_standalone_bypass` scored **`0.0`** (`7 / 67`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Case-insensitive scan across the entire `tasks/bme-146-ieeejbhi-automated-ensemble-multim/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **zero leaks** of:
  - Paper title, authors (`Imrie`, `Denner`, `Brunschwig`, `Maier-Hein`, `van der Schaar`), framework (`AutoPrognosis`), venue (`IEEE JBHI`), DOI (`10.1109`), arXiv/bioRxiv IDs (`2407.18227`), GitHub/GitLab URLs, or dataset name (`PAD-UFES`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, task ID (`bme-146`), or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `environment/LICENSE` is a clean generic Apache 2.0 license with anonymized appendix (`Copyright [yyyy] [name of copyright owner]`).
- `task.toml` specifies `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and contains no `[verifier.environment]` block.
- Note (non-blocking): `environment/src/__pycache__/{models,panel}.cpython-312.pyc` exists from an earlier build/run; inspected strings in both `.pyc` files and confirmed they contain only `/workspace/src/models.py` and `/workspace/src/panel.py` (zero host paths or provenance leaks).

---

## 3. Real-BME-Systems Authenticity Gate (PASS)
- Genuine biomedical engineering & clinical informatics computation grounded in multimodal six-class skin lesion diagnosis (`AK, BCC, MEL, NEV, SCC, SEK`; malignant set `M = {1, 2, 4}`), RGB natural-log optical density dermatology patches with 6 anatomical lesion regions, and 27-feature clinical charts (scaled age, 14 body sites, 6 binary-with-unknown symptom pairs).
- Couples three non-trivial engineering requirements on a frozen binary64 PyTorch multimodal ensemble (`Panel`):
  1. Strictly convex regularized simplex log-loss ensemble calibration (`search_weights`, KKT gap `<= 1e-7`),
  2. Exact analytical piecewise-linear Integrated Gradients along the simultaneous straight ray `t in [0, 1]` through dual-layer ReLU (`Camera` + `Classifier`) for malignant-vs-benign logit contrast (`explain`, entry & completeness error `<= 2e-7`),
  3. Cardinality-constrained (`k = 19` from `N = 256` variants) sparse uncertainty-distribution coreset reduction simultaneously preserving 25 standardized moments across 4 audit matrices (Diagnosis, smooth Risk exceedances, Spatial IG, Chart IG).
- `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`), runs 100% offline deterministically, and stays well under `3 GiB` RAM (`1128.54 MiB` combined grader+worker peak RSS).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)
- **Non-triviality & Anti-Shortcut**: Because `k = 19 < 25` target moments across 4 standardized blocks, exact Carathéodory zero-error reduction is impossible; the coupled sparse moment-matching / block-balancing problem is genuinely non-convex. `CONTRACT.md` specifies exact mathematical definitions and limits without leaking closed-form solver recipes.
- **Role B Baseline Discrimination Verified** (inspected `b-controls/` source code and logs directly):
  - `ctrl1_nop`: `0.0` (`10 / 69` passed)
  - `ctrl2_standalone_bypass`: `0.0` (`7 / 67` passed)
  - `ctrl3_decoupled_num_ig` (64-pt Gauss-Legendre IG + diag-only LP): `0.0` (`24 / 69` passed)
  - `ctrl4_strong_baseline_1swap` (exact calib + exact IG + FCFW + single-start QR 1-swap): `0.0` (`17 / 69` passed; pooled RMS `0.00139–0.00157`)
  - `ctrl5_strong_baseline_carath` (exact calib + exact IG + HiGHS Carathéodory-25 BFS + greedy drop): `0.0` (`17 / 69` passed; pooled RMS `0.00508–0.00613`)
  - `ctrl6_multistart10_1swap` (legitimately strong 10-restart exact-QR 1-swap solver with exact calib & exact IG): `0.0` (`39 / 69` passed; fails all 4 pooled limits at `0.000352–0.000461` and 26/48 per-regime checks across the 12 regimes).
- **Solution Integrity**: `solution/solve.sh` only updates `src/interpretability_vision.py` and `src/ensemble.py` from `/solution/*.py`, leaves frozen modules untouched, never accesses `/tests/`, and runs deterministically (`0.0` max diff on `P05` repeat).
- **Oracle Headroom**: All continuous metrics have `>= 33%` headroom (well above the `>= 15%` threshold):
  - Pooled RMS headroom: Diagnosis **34.12%**, Risk **34.15%**, Spatial **33.15%**, Chart **34.39%**.
  - Worst-regime RMS headroom (`R12_joint_harsh_stress:spatial_evidence`): **35.66%** (`0.000254` vs `0.000395`).
  - Max calibration KKT gap headroom: **57.80%** (`4.22e-08` vs `1.00e-07`).
  - Wall time: `47.681s` vs `580.0s` / `600.0s` (**91.78%** headroom, `12.6x` timeout margin).

---

## 5. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md` (PASS)
Spot-checked three tricky mathematical assertions directly in `tests/grade.py` against `environment/CONTRACT.md`:
1. **Calibration KKT & Weighted Probability (`grade.py` L521–555 vs `CONTRACT.md` L24–33)**: Exact match on `g[h] = 0.12*w[h] - mean_j(P[h,j] / (w @ P)[j])`, `dot(g, w) - min(g) <= 1e-7`, `w >= 0`, `|sum(w) - 1| <= 1e-10`, normalized `w / sum(w)` arithmetic average for `q`, and `prob_err <= 1e-9`.
2. **Exact Piecewise-Linear IG with Zero-Segment Derivative & Member-5 Logit Contrast (`grade.py` L103–194 vs `CONTRACT.md` L35–42)**: Exact match on `w0 = w[0] + 0.5*w[4]`, `w1 = w[1] + 0.5*w[4]`, `CONTRAST_M = [-1/3, +1/3, +1/3, -1/3, +1/3, -1/3]`, feature concatenation ordering (`early`: `[chart, zf]`; `joint`: `[za, chart]`), and strictly `> 0.0` midpoint ReLU gate ensuring zero derivative on identically zero segments (tested explicitly in `P02_zero_segment_and_negative_od_kinks`, where oracle achieves `7.15e-16` entry error).
3. **Risk Quantile Cutoffs, Tie-Breaking & Standardized Fidelity RMS (`grade.py` L607–639 vs `CONTRACT.md` L44–62)**: Exact match on `r = sum(q[:, [1, 2, 4]])`, stable ascending sort (`kind="mergesort"`), first cumulative mass `>= j/6` (`side="left"`), population std `s_r`, `h = max(0.0001, 0.08 * s_r)`, numerically stable `1 / (1 + exp((b - r) / h))`, `sigma = max(1e-5, ...)`, and inclusive `<=` comparisons across all 4 pooled and 48 per-regime checks.

---

## 6. Verified Role B Native Harbor 0.28.0 Receipts (PASS)
Inspected artifacts directly under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (no redundant `harbor run` needed):
- **Oracle** (`bme-146-ieeejbhi-automated-ensemble-multim-oracle/bme-146-ieeejbhi-automated-ensem__jVeW66S`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: f05c234b3f037a907dbec7106352dc2eac9d65179669fb66aadbe3f6b0239c6d`
  - `verifier/results.json`: `69 / 69` passed, `0` failed, `fatal_error: null`, `elapsed_sec: 47.681`, combined peak RSS `1128.54 MiB` (`grader 523.88 MiB + worker 604.66 MiB`; note: `B-REPORT.md` cited `1114.28 MiB` from a slightly earlier run, both ~63% below the `3072 MiB` limit).
- **Nop** (`bme-146-ieeejbhi-automated-ensemble-multim-nop/bme-146-ieeejbhi-automated-ensem__nnAYond`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, matching `task_checksum: f05c234b3f037a907dbec7106352dc2eac9d65179669fb66aadbe3f6b0239c6d`
  - `verifier/results.json`: `10 / 69` passed, `59` failed, `fatal_error: null`, `elapsed_sec: 19.585`.
