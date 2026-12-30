# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-146-ieeejbhi-automated-ensemble-multim`
- **Theme / Stack**: `T11_BHI` / `neuro-signal`
- **Audit Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Defects**: `0` (zero blocking or real defects)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding Audit (PASS)

| Verification Item | Observed Evidence | Status |
| --- | --- | :---: |
| `seed_spec.json` publication year | `pub_year = 2025` (`IEEE JBHI`, DOI `10.1109/jbhi.2025.3530156`) | PASS |
| Full-text `paper.txt` on disk | Present (`59,132` bytes `>= 14,000` chars) | PASS |
| Valid `paper.pdf` on disk | Present, valid 24-page LaTeX/pdfTeX PDF (`pdfinfo` verified) | PASS |
| `upstream-repo/` exact `head_sha` | Present, `git rev-parse HEAD` = `14533018dff0ef12f94dd0117666271f74a25fa5` (exact match to `seed_spec.json` & `PROVENANCE.md`) | PASS |
| `PROVENANCE.md` mechanism mapping | Concrete mapping of paper sections/figures/tables (Methods Fig. 2, Multimodal integration Fig. 3, Fusion Ensembles Table 2, Uncertainty & Selective Image Acquisition Fig. 1(c)/Fig. 4, Explainability Fig. 1(d)/Fig. 5, Experiments Tables 1/2/S.2) to 13 upstream repo files (`src/models.py`, `src/utils/ensemble.py`, `src/interpretability_vision.py`, `src/late_fusion/late_fusion.py`, `src/early_fusion/early_fusion_predict_prob.py`, `src/joint_fusion/joint_fusion_predict_prob.py`, `PAD-UFES/preprocess.py`, etc.) — all 13 files verified on disk | PASS |
| Substantive upstream code on critical execution path | `environment/src/models.py` directly adapts upstream `BaseClassifier`, `Classifier`, and `ImageTabularClassifier` (32-unit ReLU hidden layers, exact `[hidden_state, tabular_data]` concatenation order, `SimpleNamespace` outputs); `environment/src/panel.py` integrates `late_fusion_predict_prob` and the 5-member ensemble (`chart`, `photo`, `early`, `joint`, `late`); `environment/src/interpretability_vision.py` retains `IntegratedGradientsWrapperJoint` and `IntegratedGradientsWrapperVision`. Role B attaches PyTorch forward hooks to all 5 frozen modules (`fixed`, `chart`, `photo`, `early`, `joint`) and proves `standalone-bypass == 0.0`. | PASS |

---

## 2. Day-1 Anonymity & Environment Hygiene Audit (PASS)

- **Agent-visible provenance scan** (`instruction.md`, `task.toml`, `environment/**`): Case-insensitive grep for paper title, authors (`Imrie`, `Denner`, `Brunschwig`, `Maier-Hein`, `van der Schaar`), venue (`JBHI`), DOI (`3530156`, `10.1109`), arXiv/bioRxiv (`2407.18227`), GitHub/GitLab URLs, and dataset/repo names (`AutoPrognosis`, `PAD-UFES`, `UFES`) returned **zero matches**. (Also zero matches in `tests/` and `solution/`.)
- **Infrastructure & mirror leak scan** (entire `tasks/bme-146-ieeejbhi-automated-ensemble-multim/`): Case-insensitive grep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **zero matches**.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, CPU/memory/timeout limits cleanly specified (`cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`).
- **`environment/LICENSE`**: Generic Apache 2.0 text with unmodified boilerplate appendix (`Copyright [yyyy] [name of copyright owner]`), zero author leak.
- **Public handoff digest check**: All 11 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte, and frozen hashes in `tests/grader.py` match `environment/src/{models,panel,review}.py` byte-for-byte.

---

## 3. Real-BME-Systems Authenticity Audit (PASS)

- **Dockerfile & Offline Determinism**: `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, preserves the default root user required by Harbor, enforces single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1`), and runs 100% offline on CPU.
- **Resource & Runtime Compliance**: Harbor oracle verification completes in `40.183s` (`59s` total job, `14.9x` below `600s` timeout) with combined peak RSS `1939.36 MiB` (`grader 975.30 MiB + worker 964.05 MiB <= 3072 MiB`).
- **Domain Authenticity**: Executes genuine multimodal clinical dermatology inference in PyTorch (`float64`) over six clinical skin lesion classes (`AK, BCC, MEL, NEV, SCC, SEK`, malignant set `M = {1, 2, 4}`), 27-feature clinical charts (scaled age, 14 anatomical sites, 6 tri-state `(false, true)/(0, 0)` symptoms), and `(3, H, W)` natural-log optical density lesion images processed through physically distinct DC-sensitive (`fixed`) and zero-DC center-periphery contrast (`adapted`) cameras. Solves coupled clinical calibration, exact baseline-referenced piecewise-linear multimodal path attribution, capped 5-channel nonlinear central-moment cross-modal uncertainty review (112 moments), and strictly causal multi-day clinic triage under hardware/chart/prevalence drift, multi-day biopsy feedback lag, irreversible imaging capacity, adaptive conformal prediction, and malignant safety barriers.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Anti-Shortcut & No Recipe Leakage**: `CONTRACT.md` specifies exact mathematical definitions, causal invariants, scoring formulas, and inclusive binary64 thresholds without leaking algorithmic recipes (no mention of ILS, active-set QP, Fixed-Share experts, or primal-dual shadow prices). Neither Part 3 (non-convex minimax sparse capped-simplex 112-moment optimization) nor Part 4 (strictly causal online sequential control under hidden non-stationary drift & irreversible budget) is self-fuzzable or self-certifiable.
- **`solution/solve.sh` Integrity**: Cleanly installs `solution/{explain,calibration,design,session}.py` into `/workspace/src/{interpretability_vision,ensemble}.py` without touching frozen files or referencing `/tests/`.
- **Round 1 Escalation & Competent Baseline Failure**:
  - `HARBOR-SOL62M-R0.json` confirms Round 0 passed (`reward: 1.0`).
  - Role B verified `5 / 5` wrong controls fail `0.0`: `nop` (`26/54`), `standalone-bypass` (`28/54`, caught by `no_monkey_patching`), `decoupled-static` (`29/54`), `r0-archived-strategy-adapted` (`38/54`, Round 0 strategy fails 10/10 Part 3 checks and 6/10 Part 4 checks), and `strong-competent-baseline` (`46/54`, bug-free classical baseline with exact Part 1 & 2, linearized 112-dim Frank-Wolfe + capped-simplex QP Part 3, and EWMA Hedge + daily entropy quota + RAPS ACI + static malignant guard Part 4, failing 7/10 Part 3 checks across multiple regimes and Part 4 `weight_regret = 0.0381 > 0.0245`).
- **Oracle Headroom**: Every binding continuous accuracy/efficiency SLA has `>= 16.8%` headroom:
  - Part 3 (all 5 channels): `31.7%–33.9%` pooled headroom, `31.9%–36.1%` worst-regime headroom.
  - Part 4: `gain_retention` `+25.3%` pooled / `+105.4%` worst-regime; `weight_regret` `81.9%`; `set_efficiency` `16.8%` pooled / `22.6%` worst-regime; `mal_miss_rate` `86.8%` pooled / `78.5%` worst-regime; conformal coverage cleanly clears floors (`global 0.9245 >= 0.892`, `post-shift 0.9024 >= 0.892`, `worst-regime post-shift 0.8839 >= 0.845`) right around the nominal `1 - alpha = 0.90` target.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS)

All task file modification timestamps precede the Harbor verification runs (`latest task file: 2026-12-30 10:23:54`, `oracle job: 10:24:31–10:25:30`, `nop job: 10:25:39–10:26:20`).

- **Oracle (`bme-146-ieeejbhi-automated-ensemble-multim-oracle/bme-146-ieeejbhi-automated-ensem__ixV7H92`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json` (job & trial): `exception_info: null`
  - `verifier/results.json`: `54 / 54` passed (`0` failed) across all 8 families (`integrity_anti_bypass` 6/6, `part1_simplex_calibration` 6/6, `part2_exact_path_attribution` 5/5, `part3_capped_uncertainty_review` 11/11, `part4_causal_clinic_shifts` 11/11, `causality_prefix_invariance` 4/4, `edge_stability_determinism` 9/9, `resource_budget_sla` 2/2); `elapsed_sec = 40.183`, `total_rss_mib = 1939.36`.
- **Nop (`bme-146-ieeejbhi-automated-ensemble-multim-nop/bme-146-ieeejbhi-automated-ensem__XPnwoS2`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json` (job & trial): `exception_info: null`
  - `verifier/results.json`: `26 / 54` passed, `28 / 54` failed across Parts 1–4.

---

## 6. Ground-Truth Hidden Assertion Spot-Checks vs `CONTRACT.md` (PASS)

1. **Part 2 Late-Fusion Logit & `ReLU'(0) = 0` Semantics (`tests/reference.py` & `tests/grader.py`)**:
   - Verified `CONTRAST_VEC = [-1/3, +1/3, +1/3, -1/3, +1/3, -1/3]` (`M = {1,2,4}`, `B = {0,3,5}`), late-fusion weights fold cleanly into `ew0 = w[0] + 0.5*w[4]` and `ew1 = w[1] + 0.5*w[4]`, `_relu_active_length` returns `0.0` for identically zero segments (`a <= 0 & b <= 0`), and `grader.py` evaluates `explain_exact` using the candidate's returned `w` ("using `w` as returned"). Exact match to `CONTRACT.md`.
2. **Part 3 Smooth Risk Exceedance & 5-Channel Nonlinear Central Moments (`tests/reference.py`)**:
   - Verified stable tie-broken risk quantiles `b[1..5]`, bandwidth `h = max(1e-4, 0.08 * s_r)`, `expit((r - b)/h)`, standardization floor `max(1e-5, sigma)`, central variances `v @ (Zs^2) - (v @ Zs)^2`, 48 Spatial×Chart and 14 Risk×Evidence central covariances, independent verifier `q_ref`/`attr_ref` usage, and all 10 pooled/regime thresholds match `CONTRACT.md` verbatim.
3. **Part 4 Shift Anchors, Brier Weight Regret & Prefix-Invariance Causality (`tests/reference.py`, `tests/worker.py`, `tests/grader.py`)**:
   - Verified 6 non-overlapping 4-day block optimal weights `w*_b`, RAPS score `cum_prob + 0.02 * rank`, Brier excess over acquired steps (note: line 512 in `tests/reference.py` has a harmless unused local `P_e` explicitly superseded by correctly sliced `P_sub = P_all[e][:, idx, :]` on line 514), post-shift coverage `e >= 10`, pooled malignant miss rate numerator/denominator, `_GuardedStream` strict sequential/lag enforcement, and exact `0.0` prefix-invariance checks on 3 future-mutation probes. Exact match to `CONTRACT.md`.

---

## Summary & Recommendation

Zero real defects found. Strict 2025 full-text paper and official repo grounding, Day-1 anonymity, authentic PyTorch biomedical multimodal execution, verified native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts, strong baseline & Round-0 strategy discrimination, and fair oracle headroom are all confirmed. **Approved as `ready_for_luna` (`96/100`).**
