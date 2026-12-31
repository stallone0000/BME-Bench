# Role C Independent Quality, Real-BME-Systems Authenticity & Anonymity Audit

- **Task ID**: `bme-279-ieeetbme-pdwearml-leveraging-daily`
- **Theme / Stack**: `T08_BSWS` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Audited Paths**:
  - Task: `/data/shared/benchmarks/bme-bench/tasks/bme-279-ieeetbme-pdwearml-leveraging-daily`
  - Authoring: `/data/shared/benchmarks/bme-bench/authoring/bme-279-ieeetbme-pdwearml-leveraging-daily`
  - Harbor Receipts: `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-279-ieeetbme-pdwearml-leveraging-daily-{oracle,nop}`
- **Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`** (`0` defects)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — PASS
- **`seed_spec.json`**: `pub_year = 2026` (`in {2025, 2026}`), venue `IEEE TBME`, DOI `10.1109/tbme.2025.3648564`, official repository `https://github.com/wang-xulong/pdwearml` at `head_sha = c2971614e9f8d275c1ca7a06900451be3cd19595`.
- **Full-Text Paper Artifacts**:
  - `paper.pdf`: verified valid PDF (`PDF document, version 1.7, 14 page(s)`, `%PDF-1.7` header).
  - `paper.txt`: verified `63,299` bytes / `1,335` lines (`>= 14,000` chars).
- **Provenance Crosswalk (`PROVENANCE.md`)**: Concrete mapping from Paper Sections II A–E, III A–E, IV–VI, Table I, and Figures 1, 3, 4, 5, 6 to upstream source files (`FeatureExtraction.py`, `utils_watch.py`, `pd_utils.py`, `tremor_utils.py`, `activity_combination_loader.py`, `FeatureSelection.py`, `severity_assessment.py`, `ModelTrainerEvaluator.py`).
- **Official Upstream Repo & Critical-Path Integration**:
  - `git -C upstream-repo rev-parse HEAD` confirmed exact `c2971614e9f8d275c1ca7a06900451be3cd19595`.
  - Independent AST verification confirmed **4 exact AST-identical upstream functions** on the critical execution path: `butter_bandpass`, `butter_bandpass_filter`, and `autocorr` in `environment/kernels.py` (from `src/module/feature_extraction/feature_utils/utils_watch.py`) and `merge_horizontal` in `environment/activity_combination_loader.py` (from `src/module/severity_aeeseement/activity_combination_loader.py`).
  - `FeatureExtractWithProcess1` (`kernels.py`) and `featureExtract` (`utils_watch.py`) are directly adapted from upstream `utils_watch.py` and executed on every triplet call.
  - `tests/verify.py` strictly enforces `regular_files_only`, `immutable_harness_hashes` (exact SHA-256 verified against `environment/runner.py` and `environment/kernels.py`), `both_modules_modified`, and `upstream_call_path_and_readonly`. Role B's `ctrl2_standalone_bypass` scored `0.0` (`7 / 33` checks).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS
- Case-insensitive recursive regex scan across all files in `tasks/bme-279-ieeetbme-pdwearml-leveraging-daily/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **ZERO matches** for:
  - Paper title / project name / condition (`PDWearML`, `Parkinson`), all author names (`Xulong`, `Xiyang`, `Zheyuan`, `Mingchang`, `Menghui`, `Zhong Zhao`, `Peng Yue`, `Po Yang`), venue (`IEEE`, `TBME`), DOI (`10.1109`, `3648564`), manuscript host (`whiterose`), arXiv/bioRxiv IDs, and GitHub/GitLab URLs.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- Upstream MIT `environment/LICENSE` retains only the standard upstream copyright notice (`SparkSoft Limited`), with no paper/author/URL metadata.
- `task.toml` confirmed `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T08_BSWS"`, `[verifier] timeout_sec = 600.0`, `[agent] timeout_sec = 3600.0`, `[environment] cpus = 2, memory_mb = 4096, storage_mb = 8192`, and **no `[verifier.environment]`**.

---

## 3. Real-BME-Systems Authenticity Gate — PASS
- **Genuine Biomedical Computation**: Dual-rate (`100 Hz` watch / `200 Hz` research wearable) tri-axial wrist accelerometry signal separation across 3 supervised daily activities (walking, repeated chair rises, repeated drinking), operating on SMV + channel standardization + 3rd-order `0.3–17 Hz` Butterworth filtering, overlapping `1.5 s` window time/correlation/Welch-PSD/autocorrelation extraction, and cross-activity subspace/time-frequency tremor recovery under overlapping voluntary motion, time-varying gravity tilt, task-dependent AM mechanical vibration with overtones, impulsive contacts/damped ringing, bias drift, broadband noise, and `0.001 m/s²` quantization. Neither an offline JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/MKL/Torch variables and `PYTHONDONTWRITEBYTECODE=1`, and executes 100% offline deterministically (`max_abs_diff = 0.0` cross-call and cross-process).
  - Peak combined verifier + runner RSS: **`255.5 MiB`** (`<= 3072 MiB` / 3 GiB limit).
  - Verifier runtime: **`41.85 s`** (`14.3x` headroom under `600 s` verifier timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Gate — PASS
- **No Algorithm Recipe Leak**: `environment/CONTRACT.md` specifies the physical signal model, interface, exact reference operator (`kernels.FeatureExtractWithProcess1`), readout definitions, and acceptance thresholds without leaking any algorithmic recipe (no overtone bandpass frequency range, plane-normal SVD, oblique projection formula, or STFT gating recipe).
- **100% Fairness & Oracle Headroom**:
  - Every metric, window geometry (`L = 3 fs / 2`, 50% overlap, 27 windows), range cap (`||Y||_2 <= 2.0`), and all pooled/per-regime limits in `tests/verify.py` match `CONTRACT.md` verbatim.
  - Audited all **69 continuous SLAs** (5 pooled + 64 per-regime) in the oracle receipt: **minimum headroom is `+17.53%`** (`R16_comb_full_stress: A+0.3Q = 0.04123 <= 0.0500`), strictly satisfying `>= 15%` fair oracle headroom. Next tightest SLAs: `pooled_A` (`+21.94%`), `R05_axis_deviation: A+0.3Q` (`+22.22%`), `R13_comb_vib_wander: A+0.3Q` (`+24.73%`), `R04_close_axis_vibration: A+0.3Q` (`+29.62%`).
- **Wrong-Control & Competent-Baseline Discrimination (`b-controls/`)**: Independently checked all 5 Role B control receipts:
  - `ctrl1_nop`: `reward = 0.0` (`3 / 12`)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`7 / 33`, fails `immutable_harness_hashes`, `both_modules_modified`, `upstream_call_path_and_readonly`, and 16/16 regimes)
  - `ctrl3_decoupled_per_activity`: `reward = 0.0` (`12 / 33`, fails 16/16 regimes)
  - `ctrl4_strong_competent_baseline`: `reward = 0.0` (`12 / 33`, fails 16/16 regimes)
  - `ctrl5_overtone_oblique_baseline`: `reward = 0.0` (`28 / 33`, strong classical overtone-SVD + oblique-nulling + consensus baseline still fails 4 regimes `R04, R13, R15, R16` + `pooled_A = 0.0425 > 0.0317`)
- **Oracle Integrity**: `solution/solve.sh` patches only `/workspace/utils_watch.py` and `/workspace/activity_combination_loader.py` from `solution/separation.py` and `solution/fusion.py`; zero `/tests/` access or cheating.

---

## 5. Verified Harbor 0.28.0 Receipts & Independent Ground-Truth Spot-Checks — PASS
- **Harbor `oracle` Receipt** (`bme-279-ieeetbme-pdwearml-leveraging-daily-oracle/bme-279-ieeetbme-pdwearml-levera__SddgZfB`):
  - Timestamp (`17:21:08`) post-dates latest task file modification (`tests/workloads.py` at `17:16:15`).
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `verifier_result = {'rewards': {'reward': 1.0}}`.
  - `verifier/results.json`: `33 / 33` passed across all 8 families (512 hidden triplets = 41,472 windows), `elapsed_sec = 41.847`, `total_rss_mib = 255.54`.
- **Harbor `nop` Receipt** (`bme-279-ieeetbme-pdwearml-leveraging-daily-nop/bme-279-ieeetbme-pdwearml-levera__4PtdJHa`):
  - Timestamp (`17:21:33`) post-dates all task file modifications.
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `verifier_result = {'rewards': {'reward': 0.0}}`.
  - `verifier/results.json`: `3 / 12` passed, cleanly failing `both_modules_modified`, `upstream_call_path_and_readonly`, `smoke_short_record`, and all pooled SLAs (`elapsed_sec = 3.104`).
- **Independent Ground-Truth Spot-Checks (executed inside `bmebench-base-neuro-signal:arm64` with read-only mounts)**:
  1. `verify.ref_process_record` matches `kernels.FeatureExtractWithProcess1[:, :3]` to exact `0.0` difference at both `fs=100` and `fs=200` Hz, including the zero-variance channel edge case (`divisor = 1`).
  2. `verify.score_triplet_vectorized` matches an independent literal scalar implementation of all 5 `CONTRACT.md` readout formulas (`E`, `Q`, `A`, `C`, `P`, calling `kernels.get_psd_values(X.T, L, fs)`) to `< 1e-13` at both `fs=100` and `fs=200` Hz.
  3. `workloads.generate_triplet` across all 16 regimes strictly satisfies `CONTRACT.md` physical bounds: exact `0.001 m/s²` quantization (`err < 1e-12`), shape `(3, 21*fs, 3)`, and unfiltered tremor envelope `< 1.3 m/s²` (observed max `1.2500 m/s²`).
