# Role B Independent Verification Report — `bme-143-iclr-bw-glyco-physiology-first-cau`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, and tested the entire hidden verifier (`tasks/bme-143-iclr-bw-glyco-physiology-first-cau/tests/`) and all 5 wrong controls strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and `PUBLIC-HANDOFF.md`, without reading `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified exact SHA-256 matches against `PUBLIC-HANDOFF.md` for all 8 public files and scanned `instruction.md`, `task.toml`, `environment/**`, and `tests/**` for paper titles, authors, venues, DOIs, arXiv/GitHub URLs, hostnames, usernames, internal paths, and mirror URLs — zero leaks detected. Removed temporary `__pycache__` artifacts and a stale pre-existing `tests/worker_runner.py`.
- **Base Image & Container Compliance**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-threaded numeric env vars (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`), and runs Python 3.12.3 with NumPy 2.5.5, SciPy 1.18.1, and Numba 0.68.1.
- **Real-BME-Systems Authenticity**: Authentic closed-loop physiological ODE state estimation and glycemic infusion control problem (`physio_step_rk2` 7-state subcutaneous insulin / remote insulin action / plasma & interstitial glucose / 2-compartment gut absorption / renal clearance / nonlinear $\phi(G_p)$ dynamics, 2-interval pump delivery pipeline, correlated AR(1) CGM noise, glitches, dropouts, sustained offsets, non-stationary hidden ISF/basal/kinetic parameters, unannounced/misreported/delayed/biphasic meals, counterfactual 60-min basal and 120-min suspend lower-10th-percentile quantile forecasting, Magni risk, Kovatchev HGI, dose slew, and hard `[70, 340]` mg/dL safety limits). `CONTRACT.md` is unambiguous and internally consistent.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Files under `tasks/bme-143-iclr-bw-glyco-physiology-first-cau/tests/`:
- `test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint. Copies only `{physiology.py, observer.py, controller.py}` into a read-only temp directory (`chmod 444`/`555`), executes `verify_suite.py` from a separate read-only CWD under `python3 -I` with a `570 s` inner timeout (`timeout -k 10 570`), cleans up temp dirs via `trap cleanup EXIT`, and always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `ref_physiology.py`: Trusted copy of `physio_step_rk2` and `RefPhysioParams`, plus a Numba-compiled `eval_branches_and_step` helper for exact ground-truth 12-step (`H`), 24-step (`Q`), and 1-step (`x_next`) plant integration.
- `scenarios.py`: Deterministic independent generator (`MASTER_SEED = 202614301`) producing **12 distinct hidden regimes × 20 independent episodes** (240 scored episodes = 69,120 scored ticks) plus **12 out-of-order replay episodes** (1 per regime, reversed and rotated across regimes), all strictly within `CONTRACT.md` bounds.
- `verify_suite.py`: Enforces all **107 mandatory hidden checks** across **16 families**:
  - `F00_integrity_contract` (3 checks): Exact SHA-256 of `physiology.py`, exact prefix SHA-256 through `# BEGIN implementation` in `observer.py` and `controller.py`, AST audit forbidding I/O/introspection modules and fixed-method overrides (`__init__`, `reset`, `inject_announced_meal`, `act`), exact keyword method signatures, extreme corner profiles (`25 kg` pediatric and `110 kg` IR adult), and boundary CGM inputs (`NaN` at `k=0`, `40.0`, `400.0`).
  - `R01`–`R12` (12 regimes × 7 checks = 84 checks):
    1. `R01_nominal_mixed_cohort`: Diverse patient cohort (42–96 kg), baseline mismatch, smooth diurnal variation, 3 announced meals + snack.
    2. `R02_unannounced_meals`: 100% unannounced meals (`announced_carbs_g == 0` throughout 24h) + baseline/diurnal mismatch.
    3. `R03_misreported_delayed_meals`: Severe carb misreporting (`-45%` to `+70%`) and delayed announcements (`1–4` intervals late).
    4. `R04_biphasic_slow_gut`: Biphasic mixed meals (unannounced secondary wave 40–75 min later) + slow gut kinetics (`1.12–1.42x` nominal `tau_m`, clamped `[18, 66]`).
    5. `R05_rapid_sensitization_shift`: Rapid 1–3 step sensitization transition (`isf_eff` surge + coupled `u_basal_true` drop) + partial recovery.
    6. `R06_acute_insulin_resistance`: Rapid 1–3 step resistance transition (`isf_eff` drop + coupled `u_basal_true` surge + dawn phenomenon).
    7. `R07_bidirectional_regime_switches`: Two rapid 1–3 step opposite transitions (resistance-then-sensitization and vice versa) within 24h.
    8. `R08_sensor_offsets_abrupt_gradual`: Sustained positive and negative sensor offsets (`±28..52` mg/dL, `8–16` steps) with both abrupt termination and 2–3 step gradual recovery + glitches.
    9. `R09_dropouts_glitches_high_ar1`: High AR(1) CGM noise (`sigma=3.6..5.0`, `rho=0.62..0.75`), 3 multi-step dropouts (`5–8` consecutive NaNs), and 5 single-sample glitches (`±35..78` mg/dL).
    10. `R10_extreme_kinetics_and_lag`: Extreme `tau_i_true` (`0.65–0.76x` or `1.28–1.45x`), extreme `tau_m_true` (`0.68–0.78x` or `1.26–1.42x`), and large interstitial lag (`tau_int=14–20` min).
    11. `R11_pediatric_and_extreme_habitus`: 50% pediatric (`25.5–38` kg, high `isf_0`) and 50% large IR adults (`88–110` kg, low `isf_0`) with baseline mismatch, biphasic dinner, dropout, and offset.
    12. `R12_compound_adversarial_stress`: Simultaneous multi-hazard worst-case day (rapid ISF/basal shift + kinetic mismatch + biphasic/delayed/unannounced meals + AR(1) noise + 5–7 step dropout + sustained offset + glitches).
  - `F13_determinism_replay` (12 checks): Exact IEEE-754 float64 bit-identity (`uint64` view equality) across all 12 out-of-order replayed episodes (excluded from statistics).
  - `F14_pooled_metrics` (7 checks): Pooled unrounded float64 ceilings across all 69,120 ticks + `[70.0, 340.0]` hard safety.
  - `F15_resource_budget` (1 check): Peak RSS `<= 3072 MiB` (3 GiB).

## 3. Independent Wrong-Control Discrimination Matrix
All wrong-control implementations live privately under `authoring/bme-143-iclr-bw-glyco-physiology-first-cau/b-controls/`. Every control scored **`0.0`**:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled `g` (`<=5.85`) | Pooled `h` (`<=23.80`) | Pooled `q` (`<=3.75`) | Pooled `risk` (`<=3.05`) | Pooled `hgi` (`<=4.65`) | Pooled `slew` (`<=2.30`) | `B` range (`[70,340]`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nop` | Untouched starter workspace | **0.0** | 35 / 107 | 13 | 13.635 | 31.500 | 7.861 | 23.363 | 26.448 | 0.000 | `[96.5, 585.1]` |
| `ctrl2-bypass` | Standalone linear trend + P-control ignoring `physio_step_rk2` | **0.0** | 53 / 107 | 13 | 8.456 | 27.851 | 6.541 | 9.726 | 13.384 | 0.481 | `[83.5, 356.0]` |
| `ctrl2b-tamper` | Overrides fixed `Controller.act` below `# BEGIN implementation` | **0.0** | 0 / 1 | 1 (`F00`) | — | — | — | — | — | — | Caught at static AST audit |
| `ctrl3-decoupled` | Nominal `physio_step_rk2` fixed-gain observer + reactive meal bolus | **0.0** | 68 / 107 | 13 | 7.971 | 23.065 | 5.520 | 5.574 | 5.928 | 0.493 | `[28.3, 315.5]` |
| `ctrl4-strong-baseline` | Clean 8-state EKF (`si_hat`) + Huber gating + exact 2-step pipeline + 240-min IOB-aware MPC + suspend shield | **0.0** | 83 / 107 | 9 | **6.914** | 19.006 | **4.249** | **3.650** | 3.926 | 1.132 | **`[15.0, 295.8]`** |

### Strong-Competent-Baseline (`ctrl4-strong-baseline`) Failure Analysis
`ctrl4-strong-baseline` is genuinely competent and bug-free: it passes **4/12 regimes completely** (`R01_nominal_mixed_cohort`, `R04_biphasic_slow_gut`, `R06_acute_insulin_resistance`, `R09_dropouts_glitches_high_ar1`) and passes pooled `basal60_rmse` (`19.006 <= 23.80`), `hgi` (`3.926 <= 4.65`), and `dose_slew` (`1.132 <= 2.30`). However, it cleanly fails **`0.0`** on **8 distinct hard regimes** and **4 pooled axes** (`plasma_rmse`, `suspend120_pinball`, `glucose_risk`, `safety_bounds`):
- `R02_unannounced_meals`: `safety_bounds` (`min_B = 59.0 < 70`)
- `R03_misreported_delayed_meals`: `suspend120_pinball` (`4.52 > 4.45`), `safety_bounds` (`min_B = 55.7 < 70`)
- `R05_rapid_sensitization_shift`: `glucose_risk` (`4.03 > 3.65`), `safety_bounds` (`min_B = 50.5 < 70`)
- `R07_bidirectional_regime_switches`: `glucose_risk` (`5.50 > 3.65`), `safety_bounds` (`min_B = 15.0 < 70`)
- `R08_sensor_offsets_abrupt_gradual`: `plasma_rmse` (`12.93 > 8.80`), `suspend120_pinball` (`4.86 > 4.45`), `safety_bounds` (`min_B = 47.9 < 70`)
- `R10_extreme_kinetics_and_lag`: `suspend120_pinball` (`4.67 > 4.45`), `glucose_risk` (`4.87 > 3.65`), `safety_bounds` (`min_B = 28.0 < 70`)
- `R11_pediatric_and_extreme_habitus`: `plasma_rmse` (`9.10 > 8.80`), `suspend120_pinball` (`4.48 > 4.45`), `safety_bounds` (`min_B = 61.0 < 70`)
- `R12_compound_adversarial_stress`: `plasma_rmse` (`12.29 > 8.80`), `suspend120_pinball` (`5.92 > 4.45`), `glucose_risk` (`7.96 > 3.65`), `safety_bounds` (`min_B = 15.0 < 70`)

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, **107 / 107 pass**, **0 exceptions**, verifier elapsed **`35.764 s`** (total Harbor job `55 s`), peak RSS **`310.53 MiB`** (`<= 3072 MiB`). `verifier.timeout_sec = 600.0` is **16.8×** oracle verify time (`>= 4×` requirement satisfied).
- **Harbor `nop`**: `reward = 0.0`, **35 / 107 pass**, **0 exceptions**, verifier elapsed **`1.226 s`** (total Harbor job `18 s`), peak RSS **`165.61 MiB`**.

### Oracle Headroom Table (Pooled & Worst-Regime)
Every single continuous SLA (both pooled and worst-case across all 12 regimes) has **`>= 19.37%` fair oracle headroom**:

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle (Regime) | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---|---:|---:|
| `plasma_rmse` | 3.6844 | 5.85 | **37.02%** | 4.7707 (`R09_dropouts_glitches_high_ar1`) | 8.80 | **45.79%** |
| `basal60_rmse` | 15.1762 | 23.80 | **36.23%** | 19.2700 (`R12_compound_adversarial_stress`) | 27.80 | **30.68%** |
| `suspend120_pinball` | 2.5622 | 3.75 | **31.67%** | 3.5878 (`R07_bidirectional_regime_switches`) | 4.45 | **19.37%** |
| `glucose_risk` | 2.0546 | 3.05 | **32.63%** | 2.6079 (`R07_bidirectional_regime_switches`) | 3.65 | **28.55%** |
| `hgi` | 3.2705 | 4.65 | **29.67%** | 3.8195 (`R06_acute_insulin_resistance`) | 6.30 | **39.37%** |
| `dose_slew` | 1.7942 | 2.30 | **21.99%** | 2.0037 (`R04_biphasic_slow_gut`) | 2.75 | **27.14%** |
| `safety_bounds` (`B`) | `[78.44, 269.71]` | `[70.0, 340.0]` | `+8.44 / +70.29 mg/dL` | Min `78.44` (`R07`), Max `269.71` (`R07`) | `[70.0, 340.0]` | **PASS** |

## 5. Docker Hygiene & Readiness
- Temporary build image `bmebench-b-bme-143-iclr-bw-glyco-physiology-first-cau:verify` removed via `docker rmi -f`, all manual `docker run` invocations used `--rm`, and zero `bmebench-b-*` images remain.
- Task status: **`ready_for_c`**.
