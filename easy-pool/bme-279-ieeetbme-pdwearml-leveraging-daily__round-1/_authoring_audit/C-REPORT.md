# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-279-ieeetbme-pdwearml-leveraging-daily` (Round 1)

**Verdict**: `ready_for_luna`  
**Score**: **97 / 100**  
**Defects**: `0`  
**Theme / Stack**: `T08_BSWS` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)
- **Paper & Seed Spec**: `authoring/bme-279-ieeetbme-pdwearml-leveraging-daily/seed_spec.json` confirms `pub_year = 2026`, IEEE TBME (`doi: 10.1109/tbme.2025.3648564`).
  - `paper.pdf`: valid `PDF document, version 1.7, 14 page(s)` (`15,691,340` bytes).
  - `paper.txt`: `63,299` bytes (`>= 14,000` chars).
- **Provenance Crosswalk**: `PROVENANCE.md` explicitly maps Paper Sections II A–E, III A–E, IV–VI, Fig. 1/3/4/5/6, and Table I to upstream repository modules (`src/module/feature_extraction/FeatureExtraction.py`, `feature_utils/utils_watch.py`, `feature_utils/pd_utils.py`, `src/module/severity_aeeseement/activity_combination_loader.py`) and clearly documents Round 1 benchmark extensions (rotating vibration contact direction with regripping, 2nd-harmonic fadeouts, and load-induced tremor frequency drift).
- **Official Upstream Repo & Critical-Path Source Integration**:
  - `upstream-repo/` verified at exact commit `c2971614e9f8d275c1ca7a06900451be3cd19595` (`https://github.com/wang-xulong/pdwearml`).
  - AST verification (`source_check.py`) confirmed **4 AST-identical upstream functions** retained on the critical execution path: `butter_bandpass`, `butter_bandpass_filter`, `autocorr` in `environment/kernels.py` and `merge_horizontal` in `environment/activity_combination_loader.py`.
  - `runner.py` invokes `FeatureExtractWithProcess1` (3×), `utils_watch.featureExtract` (3×), `ActivityCombLoader` (1×), `merge_horizontal` (1×), and `reconstruct` (1×).
  - Standalone-bypass prevention confirmed: Role B's `ctrl2_standalone_bypass` failed with `reward = 0.0` (`11/13` passed, caught by AST anti-comment-bypass enforcement).

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- Comprehensive case-insensitive scan across all files in `tasks/bme-279-ieeetbme-pdwearml-leveraging-daily/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **0 leaks** (`CLEAN_ALL_TASK_DIR`):
  - Zero paper title terms, author names, venue (`IEEE`/`TBME`), DOI, `pdwearml`, clinical diagnosis/label terms (`Parkinson`, `UPDRS`, `Hoehn`, `Yahr`), or GitHub/GitLab/arXiv/bioRxiv/WhiteRose URLs.
  - Zero local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `environment/LICENSE` retains only the clean upstream corporate MIT copyright notice (`SparkSoft Limited`).
- `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T08_BSWS"`, `verifier.timeout_sec = 900.0`, `agent.timeout_sec = 3600.0`, and contains **no** `[verifier.environment]`.
- Zero symlinks exist inside `tasks/bme-279-ieeetbme-pdwearml-leveraging-daily/`, and both `tests/test.sh` and `solution/solve.sh` are executable (`-rwxrwxr-x`).

## 3. Real-BME-Systems Authenticity & Container Hygiene Gate (PASS)
- **Authentic BME Computation**: Dual-rate (`100` Hz watch / `200` Hz research sensor) tri-axial wrist accelerometry signal separation and multi-activity sensor fusion across three supervised daily activities (walking `9`, repeated chair rises `10`, repeated drinking motions `11`). Uses real digital signal processing (bandpass preprocessing, high-band contact-shock rejection, projector covariance tracking of time-varying vibration direction under regripping, cross-activity normal-plane IRLS tremor-axis pooling, oblique nulling projection, and STFT consensus/detuning-adaptive spectral gating) rather than an offline JSONL puzzle or generic black-box ML wrapper.
- **Dockerfile & Runtime Hygiene**:
  - Uses authorized base image `bmebench-base-neuro-signal:arm64`.
  - Keeps default `root` user and pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline, CPU-only, strictly deterministic (`max_abs_diff = 0.000e+00 <= 1e-12` on both same-process and fresh-process replays).
  - Peak combined RSS = **`249.80 MiB`** (`<= 304.0 MiB` contract budget and well within `<= 3 GiB` ceiling).

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)
- **No Algorithm Leakage & 100% Fair Contract**: `environment/CONTRACT.md` completely defines input/output schemas, units (`m/s²`), coordinate frames, exact reference operator, windowing (`L = 1.5 fs`, 50% overlap, 27 windows/activity), readout formulas (`R`, `C`, `P`, `E`, `Q`, `A`), all 25 inclusive thresholds, boundary/stability tests, determinism (`1e-12`), and peak RSS (`304 MiB`) — without leaking any separation recipe.
- **Oracle Cleanliness**: Audited `solution/solve.sh`, `solution/separation.py`, and `solution/fusion.py`; zero `/tests/` access, zero hardcoded seeds/regimes, zero external files or state leakage across subjects.
- **Fair Oracle Headroom**: Across all 25 continuous SLAs on the frozen hidden suite, oracle headroom ranges from **`21.29%`** (`heavy_contact_strong_motion_E`) to **`53.13%`** (`regripping_strong_vib_Q`), exceeding the `>= 15%` requirement on every metric. Runtime margin is **`13.3×`** (`67.81 s` vs `900.0 s` verifier timeout; max single call `0.561 s` vs `30.0 s` limit).
- **Verified Discrimination Matrix (`authoring/.../b-controls/r1/`)**: All 6 independent wrong/competent controls scored **`0.0`** on the frozen Round 1 verifier:
  - `ctrl1_nop`: `0.0` (`7/12` passed)
  - `ctrl2_standalone_bypass`: `0.0` (`11/13` passed, rejected by AST check)
  - `ctrl3_decoupled_static`: `0.0` (`32/57` passed, failed all 25 SLAs across all 4 regimes + pooled)
  - `ctrl4_strong_competent_baseline`: `0.0` (`32/57` passed, failed all 25 SLAs across all 4 regimes + pooled)
  - `ctrl5_r0_winner` (Round 0 winning `gpt-6.2-sol medium` strategy): `0.0` (`32/57` passed, failed all 25 SLAs across all 4 regimes + pooled)
  - `ctrl6_a_strong_baseline`: `0.0` (`50/57` passed, failed 7 SLAs across Regimes 2, 3, 4 + pooled)

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)
- **Harbor `oracle`** (`synth/b-verify-jobs/bme-279-ieeetbme-pdwearml-leveraging-daily-oracle/bme-279-ieeetbme-pdwearml-levera__w8WrhZa/`):
  - `verifier/reward.txt` = `1.0`, `result.json` `reward_valid = true`, `exception_info = null`, `task_checksum = b14186b7612114d3ac199b3087d006f1d90e81b4c12514778b3f73c257b5ef24`.
  - Finished at `2026-12-31 18:43:46 +0800`, strictly after the last modification of all task files (`18:41:55 +0800`).
  - `verifier/results.json`: **`57/57` passed**, 8 families (`integrity_and_integration` 11/11, `boundary_and_stability` 8/8, `determinism_and_statelessness` 8/8, 4 hidden regimes × 6/6 = 24/24 over `1,024` triplets / `82,944` windows, `pooled_and_resource_budget` 6/6), `elapsed_sec = 67.806`, `memory_mib.combined = 249.8 <= 304.0`.
- **Harbor `nop`** (`synth/b-verify-jobs/bme-279-ieeetbme-pdwearml-leveraging-daily-nop/bme-279-ieeetbme-pdwearml-levera__uEo3BvR/`):
  - `verifier/reward.txt` = `0.0`, `result.json` `reward_valid = true`, `exception_info = null`, matching `task_checksum = b14186b7612114d3ac199b3087d006f1d90e81b4c12514778b3f73c257b5ef24`.
  - `verifier/results.json`: `7/12` passed (`elapsed_sec = 1.575`).

## 6. Independent Ground-Truth Spot-Checks (Offline Container Execution)
Executed directly inside `bmebench-base-neuro-signal:arm64` (`--network=none`) against `environment/kernels.py`, `tests/workloads.py`, and `tests/verify.py`:
1. **Reference Operator Equivalence**: `workloads.reference_operator(x, fs)` vs `kernels.FeatureExtractWithProcess1(x, fs)[:, :3]` matched with `max_abs_diff = 0.000e+00` at both `100` Hz and `200` Hz, and exact `0.0` diff on constant (zero-variance) channels.
2. **Low-Intensity / Transition Periodicity `C(X)`**: `verify._compute_C` matched a literal per-axis `kernels.get_autocorr_values` lag-sum loop (`k in [13..30]` at `100` Hz, `k in [26..60]` at `200` Hz) to `4.163e-17` (`100` Hz) and `2.776e-17` (`200` Hz).
3. **Axis-Resolved Welch Spectrum `P(X)`**: `verify._compute_P` matched literal `kernels.get_psd_values(X.T, L, fs)` (`3 <= f <= 8` Hz, `sqrt(density * fs / M)`) to `1.388e-17` (`100` Hz, 8 bins × 3 axes = 24 dims) and `1.041e-17` (`200` Hz, 7 bins × 3 axes = 21 dims).
4. **Thresholds, Quantization & Windowing**: All 25 `verify.LIMITS` values match `CONTRACT.md` verbatim; generated triplets satisfy `0.001 m/s²` quantization (`< 1e-12`), exact `27 × 3 = 81` windows/triplet, `||ref|| <= 2.0 m/s²`, and identity `MetricAccumulator(ref, ref)` returns exact `0.0` for `E/A/C/P` and `Q <= 0.04`.
5. **SHA-256 Anchors**: Live `environment/runner.py`, `kernels.py`, `utils_watch.py`, and `activity_combination_loader.py` hashes match `verify.EXPECTED_SHA256` and `verify.STARTER_SHA256` identically.
