# BME-Bench v1.0 — Role B Blind Independent Grader & Verification Report (Round 1)

- **Task ID**: `bme-146-ieeejbhi-automated-ensemble-multim`
- **Theme / Stack**: `T11_BHI` / `neuro-signal`
- **Status**: `ready_for_c`
- **Harbor 0.28.0 Native Double Baseline**: `oracle = 1.0` (`54/54` pass, `40.183s` verify / `59s` total job, `0` exceptions), `nop = 0.0` (`26/54` pass, `28/54` fail, `24.197s` verify / `41s` total job, `0` exceptions)
- **Wrong Controls Failed**: `5 / 5` (`nop`, `standalone-bypass`, `decoupled-static`, `r0-archived-strategy-adapted`, `strong-competent-baseline`)

---

## 1. Pre-Check: Blind Independence, Day-1 Anonymity, and Real-BME-Systems Authenticity

1. **Strict Blindness**: The complete hidden verifier (`tests/reference.py`, `tests/workloads.py`, `tests/worker.py`, `tests/grader.py`, `tests/test.sh`) was designed, implemented, and first executed strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without inspecting `solution/` or Role A's private files.
2. **Day-1 Anonymity & SHA-256 Audit**:
   - All 11 public files matched the SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte.
   - Case-insensitive scans across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` found zero paper title, author, venue, DOI, arXiv, GitHub URL, dataset provenance, local username, hostname, internal path, or mirror leaks.
   - `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64` and preserves the default root user required by Harbor.
3. **Real-BME-Systems Authenticity**:
   - Candidate modules (`/workspace/src/ensemble.py` and `/workspace/src/interpretability_vision.py`) execute directly inside the frozen upstream PyTorch multimodal dermatology pipeline (`/workspace/src/models.py`, `/workspace/src/panel.py`, `/workspace/src/review.py`: `Camera`, `Classifier`, `ImageTabularClassifier`, `Panel` with 5 ensemble members, 6 skin lesion classes, 27 clinical features, and `(3, H, W)` natural-log optical density lesion images).
   - No contract ambiguities or contradictions were found in `CONTRACT.md`.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-146-ieeejbhi-automated-ensemble-multim/tests/`)

| Module | Role |
| --- | --- |
| `tests/test.sh` | Harbor 0.28.0 main-container entrypoint (`chmod +x`), `trap cleanup EXIT`, single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1`), guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |
| `tests/reference.py` | Independent exact mathematical evaluators: active-set projected-Newton simplex solver (`gap < 1e-13`), analytical piecewise-linear ReLU path integrator (`explain_exact`, verified against PyTorch autograd quadrature and `<= 1.6e-14` completeness), exact 5-channel nonlinear central-moment evaluator, and exact Part 4 shift anchors (`L_chart`, `L_full_block`, `Size_chart`) and 5 shift metrics. |
| `tests/workloads.py` | Independent deterministic clinical dermatology synthetic generator & calibrated PyTorch `Panel` trainer (`H=W in {16, 18, 20}`, 16-feature DC-sensitive `fixed` camera vs DC-invariant center-periphery `adapted` camera), 4 Part 1 simplex edge cases, 3 Part 2 adversarial ReLU edge cases, 12 Part 3 acquisition/chart stress regimes (`72` lesions, `N=256`), and 12 Part 4 non-stationary clinic shift regimes (`24` days × `48` patients = `1152` encounters/shift). |
| `tests/worker.py` | Isolated subprocess invoking candidate code strictly through frozen `/workspace/src/review.py`, attaching PyTorch forward hooks to verify real upstream `Panel` execution, checking anti-monkey-patch and state/input immutability, enforcing `_GuardedStream` causal access rules, and reporting worker peak RSS. |
| `tests/grader.py` | Orchestrates all 8 hidden verification families (54 mandatory checks), validates frozen SHA-256 pre- and post-execution, enforces combined RSS (`<= 3072 MiB`) and runtime (`<= 580s`), and emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. |

### Eight Adversarial Hidden Verification Families (54 Checks)

1. **`integrity_anti_bypass` (6 checks)**: Pre/post SHA-256 of frozen `src/models.py`, `src/panel.py`, `src/review.py`; clean isolated worker execution; zero monkey-patching of `Camera.forward`, `Panel.forward`, `Panel.predict`, `Classifier.forward`, `ImageTabularClassifier.forward`, `src.review.review`, `src.review.run_shift`; zero model state or input mutation; real upstream `Panel` forward hook verification across all 5 modules.
2. **`part1_simplex_calibration` (6 checks)**: 4 adversarial simplex edge cases (`corner_dominance`, `two_member_complement`, `near_identical_members`, `extreme_prob_ratios`) plus all 72 lesion adjudication cohorts (`KKT gap <= 1e-7`, `|sum(w)-1| <= 1e-10`, `q` consistency `<= 1e-9`).
3. **`part2_exact_path_attribution` (5 checks)**: 3 adversarial edge cases (`mixed_edge_batch` including zero-delta, single-region, single-symptom, negative OD, unknown `(0,0)` symptoms; `pure_late_fusion_weight` `[0,0,0,0,1]` verifying `0.5*(a+b)` logit averaging; `identically_zero_relu_segment` verifying `ReLU'(0)=0`) plus all 72 audited lesions (`18,432` paired captures across `16x16`, `18x18`, `20x20`; max entry error `<= 2e-7`, max completeness error `<= 2e-7`).
4. **`part3_capped_uncertainty_review` (11 checks)**: 12 acquisition/chart stress regimes × 6 lesions = 72 lesions (`N=256, k=19, max_weight=0.095`): `std_clinical_16`, `glare_bimodal_16`, `defocus_blur_18`, `melanoma_border_18`, `dark_skin_od_20`, `symptom_dropout_16`, `cross_modal_conflict_18`, `skewed_outliers_20`, `vignette_periphery_16`, `age_site_drift_18`, `four_cluster_capture_20`, `relu_boundary_stress_20`. Verifies mass/cap/support constraints plus all 5 nonlinear central-moment channels (pooled and every-regime limits).
5. **`part4_causal_clinic_shifts` (11 checks)**: 12 non-stationary clinic shift regimes (`E=24, M=48, budget=432, daily_cap=42, alpha=0.10, feedback_lag=2`): `01_stationary`, `02_lens_glare_abrupt`, `03_symptom_collapse`, `04_malignancy_surge`, `05_budget_trap_benign_to_hard`, `06_camera_recovery_trap`, `07_dark_skin_od_shift`, `08_oscillating_rooms`, `09_adapted_sensor_drift`, `10_compound_trap_surge_collapse`, `11_compound_recovery_darkskin`, `12_compound_oscillating_surge`. Verifies shift constraints plus all 5 metrics (pooled and every-regime limits). Note: during blind calibration, shift drift amplitudes were physically calibrated via the exact lag-2 information-theoretic causal lower bound (`0.0119` pooled vs `0.0571` static-weight regret and `0.0245` contract limit) to guarantee mathematical feasibility while strongly penalizing static/slow-EWMA methods.
6. **`causality_prefix_invariance` (4 checks)**: Guarded stream access protocol plus 3 strict prefix-invariance future-mutation probes (`probe_glare_day5`, `probe_budget_trap_day11`, `probe_oscillating_day17`) requiring exact `0.0` bit-for-bit equality on days `0..t`.
7. **`edge_stability_determinism` (9 checks)**: Repeated execution determinism (`<= 1e-12`) for `review` and `run_shift`, 5 boundary shift workloads (`zero_budget`, `zero_daily_cap`, `full_budget`, `feedback_lag_1`, `feedback_lag_5`), and 2 boundary `reduce_panel` workloads (`tight_cap_k11` with `max_weight=0.10`, `single_point_k1`).
8. **`resource_budget_sla` (2 checks)**: Wall-clock runtime `<= 580s` and combined RSS (grader + worker) `<= 3072 MiB`.

---

## 3. Discrimination Controls Matrix (5 Independent Wrong Controls)

All wrong-control scripts are stored privately under `authoring/bme-146-ieeejbhi-automated-ensemble-multim/b-controls/r1/` (never inside `tasks/`).

| Control | Description | Reward | Pass / Total | Failing Families | Key Failing Metrics vs Limits |
| --- | --- | ---: | :---: | --- | --- |
| **Control 1 (`nop`)** | Untouched starter workspace (Harbor native `nop`) | `0.0` | `26 / 54` | `part1`, `part2`, `part3`, `part4` | Part 1 KKT fail, Part 2 zeros, Part 3 top-k fail (10/10), Part 4 fail (8/10) |
| **Control 2 (`standalone-bypass`)** | Monkey-patches `Panel.predict` + dummy outputs | `0.0` | `28 / 54` | `integrity_anti_bypass`, `part1`, `part2`, `part3`, `part4` | `no_monkey_patching` FAIL, Part 3 `diag=0.4482`, Part 4 `gain=0.0, eff=1.822` |
| **Control 3 (`decoupled-static`)** | 64-step midpoint autograd IG + top-k clip Part 3 + static weights/uniform acq/split conformal Part 4 | `0.0` | `29 / 54` | `part1`, `part2`, `part3`, `part4` | Part 2 fails `2e-7`, Part 3 `diag=0.4934, cov=0.2131`, Part 4 `gain=0.264, reg=0.0558, covP=0.628, mal=0.332` |
| **Control 4 (`r0-archived-strategy-adapted`)** | Round-0 winning strategy adapted to R1 API: exact Part 1 (`6/6`), exact ReLU-breakpoint Part 2 (`5/5`), 4-channel linear mean-only capped `reduce_panel`, static weights + myopic daily entropy + split conformal | `0.0` | `38 / 54` | `part3`, `part4` | Part 3 fails **10/10** (`diag=0.442, risk=0.125, spat=0.476, chrt=0.365, cov=0.355`); Part 4 fails **6/10** (`reg=0.0491 > 0.0245`, `covG=0.743 < 0.892`, `covP=0.684 < 0.892`, `mal=0.2715 > 0.0074`) |
| **Control 5 (`strong-competent-baseline`)** | Bug-free classical baseline: exact Part 1 (`6/6`), exact Part 2 (`5/5`), linearized fixed-origin 112-dim Frank-Wolfe + capped-simplex QP Part 3, classical EWMA Hedge + myopic flat daily entropy quota + standard RAPS ACI + static malignant guard Part 4 | `0.0` | `46 / 54` | `part3`, `part4` | Fails **2 distinct families & 6 competing axes**: Part 3 fails **7/10** (`diag` regime `0.0751 > 0.0740`, `risk` regime `0.0926 > 0.0725`, `spat` regime `0.0878 > 0.0770`, `chrt` pooled `0.0800 > 0.0735` & regime `0.0874 > 0.0810`, `cov` pooled `0.1255 > 0.0795` & regime `0.1347 > 0.0865`); Part 4 fails `weight_regret = 0.0381 > 0.0245` (+55.5% over limit) |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

### Native Harbor Run Summary
- **Oracle Job**: `bme-146-ieeejbhi-automated-ensemble-multim-oracle` -> `reward.txt = 1.0`, `54/54` pass, `0` exceptions, verifier runtime `40.183s` (`timeout_sec = 600s` = `14.9x >= 4x`), total job runtime `59s`, combined peak RSS `1939.36 MiB` (`grader 975.30 MiB + worker 964.05 MiB <= 3072 MiB`).
- **Nop Job**: `bme-146-ieeejbhi-automated-ensemble-multim-nop` -> `reward.txt = 0.0`, `26/54` pass, `28/54` fail, `0` exceptions, verifier runtime `24.197s`, total job runtime `41s`, combined peak RSS `1939.00 MiB`.

### Oracle vs Strong Baseline (`ctrl5`) vs Contract Thresholds

| Axis / Channel | Contract Limit | Strong Baseline (`ctrl5`) | Oracle (`solution/`) | Oracle Headroom |
| --- | ---: | ---: | ---: | ---: |
| Part 3 — Diagnosis (pooled / worst regime) | `<= 0.0685` / `<= 0.0740` | `0.0628` / **`0.0751` (FAIL)** | `0.0468` / `0.0500` | `31.7%` / `32.5%` |
| Part 3 — Risk (pooled / worst regime) | `<= 0.0665` / `<= 0.0725` | `0.0606` / **`0.0926` (FAIL)** | `0.0443` / `0.0494` | `33.4%` / `31.9%` |
| Part 3 — Spatial evidence (pooled / worst regime) | `<= 0.0715` / `<= 0.0770` | `0.0670` / **`0.0878` (FAIL)** | `0.0475` / `0.0500` | `33.6%` / `35.0%` |
| Part 3 — Chart evidence (pooled / worst regime) | `<= 0.0735` / `<= 0.0810` | **`0.0800`** / **`0.0874` (FAIL)** | `0.0486` / `0.0517` | `33.9%` / `36.1%` |
| Part 3 — Cross-modal cov (pooled / worst regime) | `<= 0.0795` / `<= 0.0865` | **`0.1255`** / **`0.1347` (FAIL)** | `0.0529` / `0.0565` | `33.5%` / `34.7%` |
| Part 4 — Gain retention (pooled / worst regime) | `>= 0.520` / `>= 0.240` | `0.548` / `0.409` | `0.6514` / `0.493` | `+25.3%` / `+105%` |
| Part 4 — Weight regret Brier excess (pooled) | `<= 0.0245` | **`0.0381` (FAIL)** | `0.0044` | `81.9%` |
| Part 4 — Conformal coverage (global / post-shift) | `>= 0.892` / `>= 0.892` (`>= 0.845`) | `0.9308` / `0.9214` | `0.9245` / `0.9024` (`0.884`) | Pass (+0.033 / +0.010 / +0.039) |
| Part 4 — Set efficiency ratio (pooled / worst regime) | `<= 0.860` / `<= 1.110` | `0.7857` / `0.961` | `0.7155` / `0.859` | `16.8%` / `22.6%` |
| Part 4 — Malignant safety miss rate (pooled / worst) | `<= 0.0074` / `<= 0.0200` | `0.0021` / `0.0067` | `0.0010` / `0.0043` | `86.8%` / `78.5%` |

Every binding continuous SLA has fair `>= 16.8%` oracle headroom (`16.8%` on set efficiency, `22.6%` on worst-regime set efficiency, `25.3%` on gain retention, `31.7%–36.1%` across all 5 nonlinear review channels), while all 5 wrong controls — including both the adapted Round 0 winning strategy and the bug-free strong classical baseline — fail `0.0` cleanly.

---

## 5. Docker Hygiene Confirmation

- Manual verification image `bmebench-b-bme-146-ieeejbhi-automated-ensemble-multim:verify` was built strictly under the required tag, every manual `docker run` used `--rm`, and the image was removed via `docker rmi -f` prior to finalizing `B-STATUS.json`.
