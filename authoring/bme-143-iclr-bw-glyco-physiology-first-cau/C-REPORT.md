# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-143-iclr-bw-glyco-physiology-first-cau` (Round 1)

**Verdict**: **APPROVED (`ready_for_luna`)**
**Audit Score**: **97 / 100**
**Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)
- **Metadata (`seed_spec.json`)**: `pub_year = 2026` (valid in `{2025, 2026}`), `subdomain = T10_TDST`, `stack = physics-robotics`, `base_image = bmebench-base-physics-robotics:arm64`, `needs_gpu = false`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-143-iclr-bw-glyco-physiology-first-cau/paper.txt`: exists on disk, **77,244 bytes** (`>= 14,000` chars).
  - `authoring/bme-143-iclr-bw-glyco-physiology-first-cau/paper.pdf`: exists on disk, valid **21-page PDF 1.5** (`248,812` bytes, `LaTeX with hyperref`).
  - `PROVENANCE.md`: explicitly maps concrete paper sections and equations (§2 Eqs. 1–6, §3.1–3.4 Eqs. 7–9, §5.1–5.5 Eqs. 10–12, §6.1–6.6 Tables 7–14, §7) to concrete upstream repo files (`t1d-unified/src/cid_meal_observer.py`, `metrics.py`, `conformal_mpc.py`, `controller.py`, `sim_harness.py`, `t1d-control/src/*`, `t1d-forecast/src/*`) and preserves the upstream MIT license notice privately.
- **Official Upstream Repository**:
  - `authoring/bme-143-iclr-bw-glyco-physiology-first-cau/upstream-repo/`: exists on disk; `git rev-parse HEAD` verified as exact `75735f87ae91fcf9768663ac1c97f29ae6856a6e` matching `seed_spec.json`.
  - **Critical-Path Integration Verified**: `environment/physiology.py` retains the upstream 7-state RK2 midpoint ODE kernel (`physio_step_rk2`) and clinical onboarding constructor (`PhysioParams.from_clinical`) from `t1d-unified/src/cid_meal_observer.py` (with Numba disk caching disabled and attribution stripped). `tests/verify_suite.py` implements the exact upstream Magni risk and Kovatchev HBGI formulas from `t1d-unified/src/metrics.py`. Role B proved `ctrl2-bypass` (ignoring `physio_step_rk2`) scores **`0.0`** (`53/107`, failing 13 families).

---

## 2. Day-1 Anonymity, Hygiene & `task.toml` Compliance (PASS)
- **Zero Provenance Leaks in Agent-Visible Files** (`instruction.md`, `environment/**`, `task.toml`):
  - Automated scan confirmed **zero** occurrences of paper title (`BW-GLYCO`), author/org (`Coleman`, `BespokeWorks`, `c1theo`), venue (`ICLR`), DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, external HTTP/HTTPS URLs, or upstream-named clinical risk authors (`Magni`, `Kovatchev`, `simglucose`).
- **Zero Local/Infrastructure Leaks Across `tasks/bme-143-iclr-bw-glyco-physiology-first-cau/`**:
  - Confirmed **zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Workspace & Docker Hygiene**: Zero symlinks, zero `__pycache__`/`.pyc` artifacts inside `tasks/...`, and zero leftover `bmebench-[ab]-bme-143-*` Docker images.

---

## 3. Real-BME-Systems Authenticity & Container Compliance (PASS)
- **Authentic Biomedical Engineering System**: Genuine closed-loop Type 1 diabetes physiological state estimation and safety-constrained automated insulin delivery benchmark built on a coupled 7-state ODE (`I1, I2, X, Gp, Gint, D1, D2` with saturating nonlinear glucose uptake $\phi(G_p)$ and renal clearance), irreversible 2-interval FIFO pump delivery pipeline, hidden non-stationary insulin sensitivity (`[0.55F, 1.65F]`), hidden time-varying basal equilibrium (`[0.65, 1.42] * u_basal`), hidden patient-specific insulin/gut transport time constants (`tau_i_true`, `tau_m_true`), unannounced/delayed/misreported/biphasic meals, correlated AR(1) CGM noise + single-sample glitches + multi-step dropouts + abrupt/gradual sustained offsets, counterfactual 60-min basal and 120-min suspend P10 quantile prognosis, and 6 coupled clinical/actuation SLAs plus hard `[70, 340]` mg/dL safety limits.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, preserves default root user, pins single-threaded execution (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`), runs 100% offline, uses **310.53 MiB** peak RSS (`<= 3072 MiB` budget), and passes 12/12 IEEE-754 float64 bit-exact out-of-order replay checks.
- **Oracle Cleanliness**: Audited `solution/solve.sh`, `solution/observer.inc`, and `solution/controller.inc` line-by-line — pure NumPy/Numba 13-state coupled multi-hypothesis nonlinear filter + parameter-adaptive delayed multi-block MPC; zero `/tests/` reads, zero I/O, zero hardcoding or cheating.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)
- **Non-Triviality & Anti-Leak**: `CONTRACT.md` defines the exact physical equations, bounds, pipeline timing, artifact classes, edit boundaries, and scoring formulas without leaking any closed-form estimator or MPC recipe. The problem cannot be solved by self-fuzzing or static convex shortcuts due to coupled nonlinear hidden PK/PD parameters, abrupt bidirectional sensitivity/basal switches, delayed/biphasic/unannounced meals, and multi-mode sensor faults.
- **Discrimination Against Competent Baselines & Round 0 Winner**:
  - Role B (`B-REPORT.md`) proved `nop = 0.0` (`35/107`, 13 failed families), `ctrl2-bypass = 0.0` (`53/107`, 13 failed families), `ctrl2b-tamper = 0.0` (`0/1`, caught by AST audit), `ctrl3-decoupled = 0.0` (`68/107`, 13 failed families), and `ctrl4-strong-baseline = 0.0` (`83/107`, 9 failed families / 8 hard regimes).
  - Inspected `b-controls/ctrl4-strong-baseline/{observer.py,controller.py}` directly: confirmed it is a genuinely competent, bug-free 8-state EKF (`si_hat`) with Huber gating, exact 2-step FIFO pipeline tracking, 3-point uncertainty propagation, and 240-min IOB-aware receding-horizon MPC + suspend shield that passes 4/12 regimes completely yet fails 8 hard regimes (`R02, R03, R05, R07, R08, R10, R11, R12`) and 4 pooled metrics (`plasma_rmse = 6.914`, `suspend120_pinball = 4.249`, `glucose_risk = 3.650`, `min_B = 15.0`).
  - **Round 1 Regression Check (`r0_winner` on Role B's Frozen Verifier)**: Role C directly executed the unmodified Round 0 winning `gpt-6.2-sol medium` solver (`authoring/.../a-controls/r0_winner/`) inside `bmebench-base-physics-robotics:arm64` against `tests/verify_suite.py`:
    - Result: **`reward = 0.0`** (`79 / 107` pass, `28` fail across **11 families** — **10 of 12 regimes** plus `F14_pooled_metrics`; `plasma_rmse = 7.0672 > 5.85`, `suspend120_pinball = 6.5498 > 3.75`, `glucose_risk = 3.2643 > 3.05`, `min_B = 34.8442 < 70.0`).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS)
Inspected native Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps verified strictly after all edits to `tasks/bme-143-iclr-bw-glyco-physiology-first-cau/`):

- **Harbor `oracle`** (`bme-143-iclr-bw-glyco-physiology-first-cau-oracle/bme-143-iclr-bw-glyco-physiology__dUpY5hm`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: 53c8339bc03012370171a53d2680491f3bdd455a327af69c063f5d6ce2c6c784`
  - `verifier/results.json`: **`107 / 107` passed (`0` failed)**, `elapsed_sec = 35.764 s` (`16.8x` headroom vs `600 s` timeout), `peak_rss_mib = 310.53 MiB` (`<= 3072 MiB`).
  - **Fair Oracle Headroom (`>= 15%` required on all continuous metrics)**:
    - `plasma_rmse`: pooled `3.6844 <= 5.85` (**37.02%**), worst regime `4.7707 <= 8.80` in `R09` (**45.79%**)
    - `basal60_rmse`: pooled `15.1762 <= 23.80` (**36.23%**), worst regime `19.2700 <= 27.80` in `R12` (**30.68%**)
    - `suspend120_pinball`: pooled `2.5622 <= 3.75` (**31.67%**), worst regime `3.5878 <= 4.45` in `R07` (**19.37%**)
    - `glucose_risk`: pooled `2.0546 <= 3.05` (**32.63%**), worst regime `2.6079 <= 3.65` in `R07` (**28.55%**)
    - `hgi`: pooled `3.2705 <= 4.65` (**29.67%**), worst regime `3.8195 <= 6.30` in `R06` (**39.37%**)
    - `dose_slew`: pooled `1.7942 <= 2.30` (**21.99%**), worst regime `2.0037 <= 2.75` in `R04` (**27.14%**)
    - `safety_bounds` (`B`): `[78.44, 269.71]` inside `[70.0, 340.0]` (`+8.44 / +70.29 mg/dL` margin)
- **Harbor `nop`** (`bme-143-iclr-bw-glyco-physiology-first-cau-nop/bme-143-iclr-bw-glyco-physiology__D6zkjo2`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: **`35 / 107` passed (`72` failed)**, `elapsed_sec = 1.226 s`, `peak_rss_mib = 165.61 MiB`.

---

## 6. Hidden Assertion Ground-Truth Spot-Checks vs `CONTRACT.md` (PASS)
1. **Static Integrity & Edit-Boundary Hashes (`verify_suite.py` vs `environment/*.py`)**:
   - Independently computed SHA-256 of `environment/physiology.py` (`eef1c41e...`) and exact byte prefixes through `    # BEGIN implementation` of `observer.py` (`678` bytes, `aa0d75ee...`) and `controller.py` (`1192` bytes, `cc73bdec...`) — 100% exact match with `verify_suite.py` constants.
2. **2-Interval FIFO Pipeline & Counterfactual Rollout (`verify_suite.py` + `ref_physiology.py` vs `CONTRACT.md`)**:
   - Verified pre-episode `(u_{-2}, u_{-1}) = (p.u_basal, p.u_basal)`, CGM sampling strictly preceding boundary intake `x[5] += c_true * p.k_carb / tau_m_true`, `eval_branches_and_step` applying `u_m2` on step 0 and `u_m1` on step 1 before 10 steps at `p.u_basal` (`H`, 60 min) and 22 steps at `0.0` (`Q`, 120 min) with frozen `(isf_eff(k), u_basal_true(k), tau_i_true, tau_m_true)`, and `B` recorded at end of `[5k, 5k+5)` (`x1[3]`). 100% exact match.
3. **Scenario Bounds & Scoring Formulas (`scenarios.py` + `verify_suite.py` vs `CONTRACT.md`)**:
   - Verified all 12 regimes enforce profile bounds (`25–110 kg`, `12–85 U/day`, `5–40 g/U`, `0.003–0.035 U/min`, `tau_i 35–70`, `tau_int 5–20`, `tau_m 20–55`), hidden parameter clamps (`isf_eff in [0.55, 1.65] F`, `u_basal_true in [0.65, 1.42] u_basal`, `tau_i_true in [30, 84]`, `tau_m_true in [18, 66]`), biphasic wave timing (`8–15` ticks = `40–75` min), announcement error (`[0.55, 1.70]`) and delay (`0–4` ticks), offset amplitude/duration/recovery (`24–52 mg/dL`, `6–16` steps, abrupt or `2–3` step ramp), and exact float64 pooled/regime formulas and limits. 100% fair and consistent.
