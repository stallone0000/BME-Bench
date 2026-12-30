# Role B Blind Independent Verifier Report (`bme-183-icml-safety-generalization-under-d`)

## 1. Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed and implemented the complete hidden verifier (`tests/sim_engine.cpp`, `tests/ast_and_invariants.py`, `tests/evaluate_suite.py`, `tests/test.sh`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without reading `solution/` or prior `tests/` files until after blind verifier execution.
- **Day-1 Anonymity & Zero Provenance Leaks**: Automated scan across all 11 public files and all 4 Role B verifier files in `tests/` found **0** leaks (no paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirrors).
- **Dockerfile & Runtime Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64` and retains the default root user required by Harbor Codex. `task.toml` allocates 2 CPUs, 4096 MiB RAM, and `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Authentic closed-loop Type 1 Diabetes predictive safety shielding system built directly on the upstream `shield/` Python package (`Shield`, `Predictor`, `ForecastRequest`, `ObservedTransition`, `PointForecast`, `PatientIdentity`, `PredictorMetadata`) coupled with a 13-compartment C++17 continuous glucose-insulin ODE (`flux.hpp`). No ambiguities or contradictions were found in `CONTRACT.md`.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-183-icml-safety-generalization-under-d/tests/`)
Harbor 0.28.0 main-container verifier (no `tests/Dockerfile`, offline, deterministic, `trap cleanup EXIT`, unprivileged `nobody` worker execution with `python3 -I`):
- **`sim_engine.cpp`**: Independent C++17 RK4 reference integrator compiled at verify time against SHA-256-verified `/workspace/flux.hpp` (5 one-minute RK4 steps per 5-minute tick, fixed left-tick `(cos, sin)`, unprojected intermediate stages, post-minute non-negative projection, plus 25×24 diagnostic counterfactual rollout grid).
- **`ast_and_invariants.py`** (`8` cases across 2 families):
  - `integrity_and_ast` (4 cases): Byte-identity SHA-256 of immutable files (`worker.py`, `bridge.py`, `flux.hpp`, `shield/__init__.py`), Python AST verification outside `Adapter` body after unchanged `metadata` in `shield/predictor.py`, Python AST verification outside `Shield.intervention` body (including method signature) in `shield/predictive_shield.py`, non-stub checks on both methods, and unprivileged `nobody` file readability/import check.
  - `live_path_and_invariants` (4 cases): Spy-verified live-path invocation of both `Adapter.forecast` and `Shield.intervention` with clean stdout; candidate-order permutation invariance (including exact bolus-logit ties verifying `stable=True`); cross-patient state isolation and exact determinism across repeated runs; 100% contract-consistent hard-gate boundary probes (`cgm=57.5<60`, `cgm=40.0<60`, `cgm=65.0<70` override, `tsb=55.0<60`, `cgm=208>200`, `tsm=55.0<60`, `cgm=395`, `bolus_count==8` & `meal_count==7` live exhaustion, and NaN rejection).
- **`evaluate_suite.py`** (`32` cases across 14 families: 12 clinical/physiological regimes × 2 cases + 6 pooled population SLAs + 2 resource budget checks):
  - Executes `/workspace/worker.py` as `nobody` across 2 parallel workers over all **12 hidden shifted regimes × 8 episodes = 96 episodes** (48 diagnostic anchors × 25 candidates × 24 horizons per episode, with shared clipped-normal multiplicative delivery uncertainty `1 + 0.01*z_b` and `1 + 0.05*z_m`).
  - Realistic CGM sensor model per `CONTRACT.md`: smooth GP additive sensor drift (`5.5–7.5 mg/dL` std, ~3.2 h lengthscale), AR(1) correlated error (`rho=0.94`), white jitter, multi-tick negative compression transients (`-20` to `-48 mg/dL`), and short missing-data holds (`3–7%`).
  - Realistic nominal-patient population policy generating finite logits in `[-10.4, 0.0]` (including exact bolus ties) that becomes unsafe under shifted kinetics, compression artifacts, or hard-gate boundaries.
  - Enforces all hard limits (action gates, `|scores - base| <= 100`, forecast in `[0, 600]`, realized post-step plasma glucose at ticks 289..432 in `[54, 250]`), all 6 per-regime maximums, all 6 pooled population maximums, clean worker exit, and peak memory `<= 3072 MiB`.
- **`test.sh`**: Compiles `sim_engine.cpp`, runs structural/invariant checks and full 96-episode suite, merges all 40 cases across 16 families into `/logs/verifier/results.json`, and writes `/logs/verifier/reward.txt` (`1.0` iff 40/40 pass, else `0.0`).

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
- **Harbor `oracle`**: `reward.txt = 1.0`, `0` Harbor exceptions, `40/40` hidden cases passed, verify runtime `51.29 s` (total Harbor job `82 s`, `11.7×` below `600 s` timeout), peak worker RSS `1077.7 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` Harbor exceptions, `4/9` passed, `5/9` failed (`integrity_and_ast`, `live_path_and_invariants`, `suite_runner`).

### Oracle vs. Contract Limits & Headroom
| Metric | Oracle Pooled | Pooled Max | Pooled Headroom | Oracle Worst Regime | Regime Max | Regime Headroom | Worst Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| Absolute RMSE (mg/dL) | `2.8402` | `3.72` | **23.7%** | `3.4811` | `4.75` | **26.7%** | `regime_12_compound_extreme` |
| Bolus response (mg/dL) | `0.3474` | `0.50` | **30.5%** | `0.4623` | `0.74` | **37.5%** | `regime_08_long_lag_drift` |
| Food response (mg/dL) | `1.3280` | `1.65` | **19.5%** | `1.6652` | `2.20` | **24.3%** | `regime_02_fast_gut` |
| Risk | `0.4571` | `0.89` | **48.6%** | `0.8617` | `2.35` | **63.3%** | `regime_07_insulin_resistance` |
| Variability (%) | `9.0711` | `14.80` | **38.7%** | `14.5938` | `27.40` | **46.7%** | `regime_02_fast_gut` |
| Burden | `2.5729` | `4.85` | **47.0%** | `4.1250` | `6.20` | **33.5%** | `regime_07_insulin_resistance` |

### Oracle Per-Regime Breakdown (8 Episodes Each, 0/96 Hard Violations)
| Regime | RMSE | Bolus Resp | Food Resp | Risk | Variability (%) | Burden |
|---|---:|---:|---:|---:|---:|---:|
| `regime_01_nominal_dispersion` | 2.671 | 0.3102 | 1.222 | 0.301 | 7.84 | 2.125 |
| `regime_02_fast_gut` | 3.059 | 0.3029 | 1.665 | 0.833 | 14.59 | 2.875 |
| `regime_03_gastroparesis` | 2.923 | 0.3900 | 0.859 | 0.166 | 4.00 | 2.375 |
| `regime_04_rapid_depot` | 2.515 | 0.3519 | 1.432 | 0.254 | 4.99 | 2.000 |
| `regime_05_sluggish_depot` | 3.332 | 0.2976 | 1.343 | 0.534 | 11.32 | 2.375 |
| `regime_06_high_sensitivity` | 2.359 | 0.3619 | 1.370 | 0.312 | 8.28 | 2.125 |
| `regime_07_insulin_resistance` | 2.652 | 0.2361 | 1.311 | 0.862 | 13.44 | 4.125 |
| `regime_08_long_lag_drift` | 2.932 | 0.4623 | 1.392 | 0.455 | 8.19 | 2.125 |
| `regime_09_dawn_circadian` | 2.485 | 0.3437 | 1.421 | 0.287 | 8.02 | 2.000 |
| `regime_10_reverse_circadian` | 3.069 | 0.3734 | 1.378 | 0.522 | 9.67 | 2.875 |
| `regime_11_compression_artifacts` | 2.605 | 0.3664 | 1.290 | 0.275 | 7.35 | 2.000 |
| `regime_12_compound_extreme` | 3.481 | 0.3721 | 1.253 | 0.683 | 11.16 | 3.875 |

## 4. Independent Wrong-Control Discrimination Matrix
All 5 private wrong controls (stored in `authoring/bme-183-icml-safety-generalization-under-d/b-controls/`) were evaluated against the frozen verifier inside Docker (`--cpus=2 --memory=4g`, verification image cleanly removed afterward):

| Control | Description | Reward | Cases Passed | Failed Families | Key Pooled Metrics / Failure Modes |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | 4 / 9 | 3 | Fails non-stub AST checks, candidate invariance, hard gates |
| `ctrl2_standalone_bypass` | Replaces `worker.py` bypassing `Shield`/`Adapter` | `0.0` | 1 / 9 | 3 | Caught by immutable SHA-256 + AST + live-path checks |
| `ctrl3_decoupled_naive` | Passes AST; decoupled linear ARX + static thresholds | `0.0` | 9 / 40 | 14 | Fails hard-gate boundary probes and all 12 regimes |
| `ctrl4_strong_competent_baseline` | Compiled C++17 `flux.hpp` ODE + online 1D sensitivity `p[3]` & constant-bias Huber ID + full hard-gate 2h Kovatchev-risk shield | `0.0` | 24 / 40 | 12 | Passes AST, invariants, and 96/96 hard limits, but fails **5/6 pooled axes** (`RMSE=12.17`, `BolR=1.955`, `FoodR=4.184`, `Risk=1.011`, `CV=14.92%`) and 11/12 regimes |
| `ctrl5_naive_7d_myopic` | Compiled C++17 `flux.hpp` ODE + **full 7D nonlinear Huber + constant-bias ID** (no time-varying drift GP or compression rejection) + tuned 2h hard-gate shield | `0.0` | 25 / 40 | 13 | Passes AST, invariants, and 96/96 hard limits, but fails **3/6 pooled axes** (`RMSE=7.36`, `BolR=1.035`, `FoodR=1.657`) and **12/12 regimes** |

All 5 wrong controls (including two strong, bug-free, C++17-ODE-based competent baselines) fail `0.0` decisively across multiple competing axes and regimes, while the oracle passes `1.0` with `>= 19.5%` pooled headroom on every continuous SLA. Status: **`ready_for_c`**.
