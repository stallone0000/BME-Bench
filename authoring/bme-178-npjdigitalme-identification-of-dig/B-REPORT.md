# Role B Blind Independent Verifier Report — `bme-178-npjdigitalme-identification-of-dig`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blindness**: Designed and implemented the entire hidden verifier (`tests/test.sh`, `tests/grade.py`, `tests/cohort.py`, `tests/worker.py`, `tests/reference.hpp`) solely from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) before running Harbor `oracle` or inspecting `solution/`. Preserved the required `tests/LICENSE` notice.
- **Day-1 Anonymity & SHA-256 Integrity**: All 12 agent-visible files match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Docker Base & User**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64` and retains default `root` user required by Harbor.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream cardiovascular DAE model (`dXdTDAE.m` biventricular mechanics + pericardial constraint + systemic/pulmonary Windkessel + four switching valves + atria) compiled via `emit.py` and `bridge.cpp` into `kernel.so`. Requires both a coupled C++ index-1 backward-Euler DAE solver (`runSim.hpp`) and a compiled-model inverse parameter identification solver (`evaluateModel.py`) recovering 11 biophysical parameters from asynchronously gated, mode-drifted, motion-coupled, paired-boxcar-shifted, impulse- and missing-data-corrupted first-beat catheter/imaging recordings to predict a withheld load-shifted second beat.
- **Contract Clarity**: `CONTRACT.md` is unambiguous across all mathematical, discrete-step, measurement-model, resource, and acceptance specifications.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-178-npjdigitalme-identification-of-dig/tests/`)
- `tests/reference.hpp`: Independent C++17 backward-Euler Newton-Raphson + Levenberg-Marquardt + fixed-`prev` `dt`-homotopy DAE solver (`max |R| < 1e-11`, volume drift `< 2e-12 mL`) plus `check_step_residual()` for direct discrete residual auditing of candidate trajectories.
- `tests/cohort.py`: Independent 12-regime × 40-case = 480-case generator (`master_seed = 20260719`) strictly implementing the `CONTRACT.md` measurement model:
  1. `normotensive_baseline`
  2. `systolic_hf` (reduced LV contractility, dilated LV, vasodilator/HR shift)
  3. `diastolic_stiff` (elevated LV passive stiffness, stiff LA/aorta, pressor shift)
  4. `pulm_hypertension` (elevated `R_PA`, reduced `C_PA`, RV hypertrophy, pulmonary vasoconstriction)
  5. `pericardial_constriction` (elevated `K1`, steeper `expPeri`, tighter `Vh0`)
  6. `mitral_regurg` (low `R_m_c`, elevated `C_PV`, afterload rise)
  7. `tricuspid_regurg` (low `R_t_c`, elevated `C_SV`, pulmonary resistance step)
  8. `aortic_stenosis` (elevated `R_a_o`, concentric LV remodeling, exercise load shift)
  9. `systemic_hypertension` (high `R_SA`, low `C_SA`, bradycardic pressor step)
  10. `tachycardia_stress` (high baseline `HR`, altered systolic/relaxation timing)
  11. `bradycardia_high_sv` (low baseline `HR`, high compliance, abrupt pacing/afterload jump)
  12. `biventricular_mixed` (combined LV/RV impairment, bi-valvular regurg, elevated `K1`, multi-axis load shift)
- `tests/worker.py`: Unprivileged `nobody` single-threaded worker (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RLIMIT_FSIZE=64 MiB`) communicating with the root grader over binary stdin/stdout streams (ground truth never written to disk or readable by `nobody`). Captures real C function pointers (`engine.lib.calls`, `simulate`, `predict`, `optParams`) before importing candidate `evaluateModel.py` to prevent monkey-patching or counter manipulation, checks case immutability, enforces output bounds `[-0.30, 0.30]` and admissibility, and tracks peak RSS.
- `tests/grade.py` + `tests/test.sh`: 17 verification families totaling **81 mandatory checks**:
  - `integrity_and_build` (4 checks): file types/sizes `< 512 KiB`, immutable SHA-256 verification, isolated clean build (`sh build.sh`, 60 s timeout), reference kernel build.
  - `dae_physics_and_boundary` (5 checks): direct discrete backward-Euler residual `<= 1e-6`, independent reference discrepancy `<= 2e-4`, blood volume conservation `<= 1e-5 mL`, positivity/branch continuity, read-only input & unphysical/NaN failure handling (`advance` returns `false` -> `ValueError`).
  - `anti_bypass_and_determinism` (5 checks): `calls()` strictly increases during `fit(case)` before `predict()` on all 480 cases, zero input mutation, valid output contract, 12-case reversed-order fresh-worker determinism (`<= 1e-10`), wall-clock (`<= 550 s`) and combined RSS (`<= 3072 MiB`) budgets.
  - `replay_and_physical_invariants_480` (2 checks): independent two-beat replay agreement `<= 2e-4` across all 480 cases × 192 frames × 31 columns, and positivity + volume conservation `<= 1e-5 mL` across all 480 cases.
  - `regime_01_normotensive_baseline` .. `regime_12_biventricular_mixed` (12 × 5 = 60 checks): all 5 per-regime error limits on beat 2 (`rows 96..191`).
  - `pooled_quantitative_sla` (5 checks): all 5 pooled 480-case error limits.

## 3. Discrimination Control Matrix (Private `b-controls/`)
All wrong controls were evaluated against the final frozen verifier (`tests/`), plus an additional 5th ablation control (`control5_strong_gls_noboxcar`) adding joint cross-channel motion profiling:

| Control | Description | Reward | Pass / Fail (81) | Failed Families | Pooled `z` (≤0.055) | Pooled `P` (≤0.347) | Pooled `V` (≤1.29) | Pooled `Q` (≤1.678) | Pooled `S` (≤1.81) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_nop` | Untouched starter workspace (`runSim.hpp` frozen, `fit` returns `0`) | **0.0** | 11 / 70 | 16 / 17 | 0.1516 | 1.6441 | 7.6063 | 6.6842 | 8.4045 |
| `2_bypass` | Valid DAE + standalone Python summary heuristic (zero `kernel.so` calls in `fit`) | **0.0** | 15 / 66 | 14 / 17 | 0.1525 | 1.6721 | 7.7340 | 6.8725 | 8.4939 |
| `3_naive` | Valid DAE + `soft_l1` NLS at nominal times (ignores clocks/modes/motion/shifts) | **0.0** | 20 / 61 | 13 / 17 | 0.1142 | 0.5475 | 2.5453 | 3.6053 | 3.2422 |
| `4_strong_baseline` | Valid DAE + joint `(z, a, b)` NLS + per-channel mode MAP + Cauchy IRLS | **0.0** | 18 / 63 | 13 / 17 | 0.1106 | 0.6821 | 2.5722 | 3.5380 | 3.4234 |
| `5_strong_gls_noboxcar`* | Valid DAE + joint `(z, a, b)` + mode & shared-motion MAP + Cauchy IRLS (pre-tightening scale) | **0.0** | 19 / 62 | 13 / 17 | 0.0995 | 0.6141 | 2.2719 | 3.0881 | 3.0340 |

\*Run at the slightly looser initial noise scale (`0.036/0.042/0.048`); still failed all 12 regimes and all 5 pooled SLAs by `1.68×–1.84×`.

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
Executed via native `harbor run -e docker -a oracle` and `harbor run -e docker -a nop`:
- **`oracle`**: `reward.txt = 1.0`, **81/81 passed (0 failed)**, **0 Harbor exceptions**, verifier elapsed **73.936 s** (`verifier.timeout_sec = 600.0 s` = **8.1×** margin, `>= 4×` required), combined peak worker RSS **101.3 MiB** (`<= 3072 MiB`), max discrete DAE residual `1.997e-09` (`<= 1e-6`), max independent replay discrepancy across all 480 cases `1.960e-07` (`<= 2e-4`), max blood volume drift `1.137e-12 mL` (`<= 1e-5 mL`), reversed-order determinism discrepancy `0.000e+00`, minimum `calls()` per `fit()` = `492,480`.
- **`nop`**: `reward.txt = 0.0`, **11/81 passed (70 failed)**, **0 Harbor exceptions**, verifier elapsed **6.870 s**.

### Oracle Continuous SLA Headroom Table
| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle (Regime) | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---|---:|---:|
| Log correction (`z`) | 0.04225 | 0.055 | **23.2%** | 0.04667 (`normotensive_baseline`) | 0.066 | **29.3%** |
| Pressure (mmHg, 0–5) | 0.25250 | 0.347 | **27.2%** | 0.35047 (`tachycardia_stress`) | 0.421 | **16.8%** |
| Cavity volume (mL, 6–7) | 0.99614 | 1.290 | **22.8%** | 1.22589 (`tachycardia_stress`) | 1.600 | **23.4%** |
| Valve flow (mL/s, 8–11) | 1.18874 | 1.678 | **29.2%** | 1.55927 (`tachycardia_stress`) | 2.095 | **25.6%** |
| Wall stress (mmHg, 12–14) | 1.16482 | 1.810 | **35.6%** | 1.57820 (`tachycardia_stress`) | 2.206 | **28.5%** |

All 10 continuous SLAs have `>= 15%` fair oracle headroom, with the binding axes squarely inside the `15%–24%` sweet spot (`16.8%`, `22.8%`, `23.2%`, `23.4%`).

## 5. Hygiene & Readiness
- Removed manual verification Docker image `bmebench-b-bme-178-npjdigitalme-identification-of-dig:verify`.
- Verified zero residual leaks or control scripts inside `tasks/bme-178-npjdigitalme-identification-of-dig/`.
- Status: **`ready_for_c`**.
