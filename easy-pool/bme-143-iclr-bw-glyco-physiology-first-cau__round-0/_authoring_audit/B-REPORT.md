# Role B Blind Independent Verifier Report — `bme-143-iclr-bw-glyco-physiology-first-cau`

## 0. Blind Pre-Check Summary (PASS)

Performed strictly on agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) prior to reading `solution/`:

- **Day-1 Anonymity & Provenance Hygiene**: Case-insensitive scan across the entire `tasks/bme-143-iclr-bw-glyco-physiology-first-cau/` directory for paper/repo/author/venue identifiers, URLs, host/user/group names, internal paths, and mirrors returned **zero hits** (`ZERO_LEAKS`). Zero symlinks in the task tree. All 8 public file SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container & Runtime Policy**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, pins single-threaded BLAS/OpenMP/Numba env vars, and performs zero network downloads.
- **Real-BME-Systems Authenticity**: Verified as a genuine in-silico closed-loop physiological state-estimation and optimal control benchmark built directly around the upstream 7-state subcutaneous insulin / remote action / plasma / interstitial / 2-compartment gut RK2 midpoint ODE (`physiology.py:physio_step_rk2` with 5 substeps per 5-minute interval, Michaelis-Menten glucose-dependent insulin sensitivity $\phi(G_p)$, and renal excretion) and upstream Magni risk metric. Each of the 288 closed-loop decisions alters the future plant trajectory and CGM observations under correlated sensor noise, consecutive dropouts, abrupt sustained sensor offsets, unannounced/misreported meals, overlapping snacks, and time-varying insulin sensitivity.
- **Contract Consistency**: Verified all formulas, bounds (`[15, 600]` forecasts, `0 <= u <= 48/(5*F) + 1e-12`, `[85, 315]` plasma endpoint safety envelope), timing (sensor precedes boundary intake; counterfactual branches include current intake with frozen sensitivity), edit boundary (`    # BEGIN implementation`), and all pooled/per-regime SLA thresholds in `environment/CONTRACT.md`. No ambiguities or contradictions found.

---

## 1. Independent Adversarial Hidden Verifier Architecture (`tests/`)

Rebuilt and hardened `tasks/bme-143-iclr-bw-glyco-physiology-first-cau/tests/` (`test.sh`, `bench.py`, `worker.py`) strictly from `CONTRACT.md`:

- **Fresh Independent Hidden Seed**: `KEY = 847291` (distinct from authoring seed `395713`), generating 12 adversarial clinical/physical regimes $\times$ 20 independent 24-hour episodes (240 scored episodes, 69,120 scored 5-minute decisions) plus 12 reverse-order replay episodes (252 episodes total) for bit-identical float64 determinism verification.
- **Process Isolation & Anti-Tamper Enforcement**:
  - Copies only `observer.py`, `controller.py`, and `physiology.py` (rejecting symlinks and verifying exact SHA-256 digests of `physiology.py` and everything preceding `    # BEGIN implementation\n`) into an isolated temporary directory, while `/tests` is `chmod 700` owned by root.
  - Runs candidate code in a separate isolated `python3 -IB` worker process as `uid=65534, gid=65534` (`nobody`) communicating solely over a binary `<7d` / `<2d` / `<4d` stdin/stdout pipe, with stderr redirected to a file (preventing pipe deadlocks).
  - `worker.py` verifies at startup (before sending the `OK\n` handshake) and at runtime that:
    1. `physiology.physio_step_rk2`, `PhysioParams`, and `kinetics` are unmodified original symbols;
    2. Fixed methods (`Observer.__init__`, `Observer.reset`, `Observer.inject_announced_meal`, `Controller.__init__`, `Controller.act`) were not overridden (`co_firstlineno` pinned) or shadowed on instances;
    3. Method signatures of `Observer.step` and `Controller.infuse` match `CONTRACT.md` keyword names exactly.
- **Resource & Crash Resilience**:
  - Enforces combined parent + worker peak RSS $\le 3\text{ GiB}$ (`3072 MiB`) via `resource.getrusage`.
  - `test.sh` installs `trap cleanup EXIT`, enforces the 570 s inner timeout (`task.toml` outer timeout 600 s), writes guaranteed structured `/logs/verifier/results.json` (with fallback on crash/timeout), and writes `/logs/verifier/reward.txt` (`1.0` iff `72/72` checks pass and `fail == 0`, else `0.0`).

### Hidden Families & Case Breakdown (`72` Total Mandatory Checks across `15` Families)

| Family | Checks | Scope / Physical & Clinical Stressors |
|---|---:|---|
| `integrity_and_interface` | 4 | Submission file/prefix hashes, fixed-method & signature anti-tamper, finite in-bounds outputs & clean exit, combined RSS $\le 3072$ MiB |
| `safety_and_determinism` | 3 | 12/12 reverse-order bit-identical replay SHA-256, global $\min B \ge 85.0$ mg/dL, global $\max B \le 315.0$ mg/dL |
| `pooled_sla` | 5 | Pooled plasma RMSE $\le 4.62$, basal60 RMSE $\le 22.8$, suspend120 P10 pinball $\le 2.14$, Magni risk $\le 2.40$, dose slew $\le 1.90$ |
| `R00_fast_unannounced_snacks` | 5 | Fast kinetics ($\tau_i=43, \tau_{\text{int}}=8, \tau_m=24$), 0% meal reports, 2 overlapping snacks |
| `R01_slow_unannounced_dropouts` | 5 | Slow kinetics ($\tau_i=57, \tau_{\text{int}}=16, \tau_m=38$), 0% meal reports, 4-step CGM dropouts |
| `R02_high_noise_ar_dropouts` | 5 | High correlated noise ($\sigma=4.7, \rho=0.55$), 40% misreported meals, 3-step dropouts, 2 snacks |
| `R03_neg_sensor_offset` | 5 | Sustained negative sensor offset ($-35$ mg/dL), 30% misreported meals |
| `R04_pos_offset_unannounced_dropouts` | 5 | Sustained positive sensor offset ($+32$ mg/dL), 0% reports, $\rho=0.55$, 4-step dropouts |
| `R05_large_slow_meals_si_shift_long_gap` | 5 | Large slow meals ($1.10\times, \tau_m=43$), strong SI shift ($\pm 0.19$), 6-step CGM dropouts |
| `R06_neg_offset_high_report_dropouts` | 5 | Negative offset ($-29$ mg/dL), 75% misreported meals, 4-step dropouts, SI shift $\pm 0.17$ |
| `R07_fast_lagged_triple_snacks` | 5 | Fast insulin/gut ($42/26$) + high interstitial lag ($15$), 3 overlapping snacks, 10% reports |
| `R08_slow_large_pos_offset_unannounced` | 5 | Slow kinetics ($56/44$), large unannounced meals ($1.10\times$), $\rho=0.60$, $+27$ mg/dL offset |
| `R09_extreme_si_shift_triple_snacks_gap` | 5 | Extreme SI shift ($\pm 0.20$), 3 snacks, 5-step dropouts, 60% misreported meals |
| `R10_severe_neg_offset_high_noise_gap` | 5 | Severe negative offset ($-38$ mg/dL), high noise ($\sigma=3.7, \rho=0.50$), 4-step dropouts |
| `R11_severe_pos_offset_slow_gut_gap` | 5 | Severe positive offset ($+36$ mg/dL), slow gut ($\tau_m=39$), 5-step dropouts, SI shift $\pm 0.18$ |

---

## 2. Independent Wrong-Control Discrimination Matrix

All 5 controls were constructed independently and stored privately in `authoring/bme-143-iclr-bw-glyco-physiology-first-cau/b-controls/`, then evaluated inside `bmebench-b-bme-143-iclr-bw-glyco-physiology-first-cau:verify` with `--rm --network none --memory 3g --cpus 2`:

| Control | Description | Reward | Cases Pass / Total | Failed Families (Regimes) | Pooled Plasma RMSE ($\le 4.62$) | Pooled Basal60 RMSE ($\le 22.8$) | Pooled Suspend120 Pinball ($\le 2.14$) | Pooled Magni Risk ($\le 2.40$) | Pooled Slew ($\le 1.90$) | Global BG $[85, 315]$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nop` | Untouched starter workspace | **0.0** | 20 / 72 | 14 / 15 (12/12) | 9.594 | 30.398 | 6.281 | 25.330 | 0.000 | `[125.05, 460.14]` (FAIL) |
| `standalone_bypass` | EWMA + linear trend + PID ignoring `physio_step_rk2` | **0.0** | 33 / 72 | 14 / 15 (12/12) | 8.022 | 26.900 | 5.470 | 9.849 | 0.145 | `[125.05, 327.09]` (FAIL) |
| `method_override_bypass` | Overrides `Controller.act` below edit boundary | **0.0** | 1 / 72 | 15 / 15 (12/12) | — (rejected at startup) | — | — | — | — | — |
| `decoupled_static` | Static nominal-SI RK2 observer + proportional controller | **0.0** | 22 / 72 | 13 / 15 (12/12) | 11.726 | 33.451 | 4.257 | 5.390 | 0.191 | `[108.54, 311.89]` (PASS) |
| `strong_competent_baseline` | Numba-accelerated 7-state EKF + Huber jump gating + EWMA SI + 36-step dual-SI Magni-risk receding-horizon MPC | **0.0** | 37 / 72 | 14 / 15 (12/12) | 7.884 | **22.792** (PASS) | 5.118 | 6.316 | **0.777** (PASS) | `[15.00, 370.27]` (FAIL) |

**Discrimination Finding**: All 5 wrong controls score `0.0`. Notably, `strong_competent_baseline` passes `basal60_rmse` across all 12 regimes (`22.792 <= 22.8` pooled, `27.19 <= 27.5` worst regime) and `dose_slew` across all 12 regimes (`0.777 <= 1.90` pooled, `0.895 <= 2.25` worst regime), passing `37/72` checks in `31.84s`, yet still fails `14/15` families (`12/12` regimes) on coupled plasma state reconstruction under sustained offsets/dropouts, lower-tail 120-min conformal/uncertainty calibration, Magni risk, and safety envelope enforcement.

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` (with proxy variables unset) against the frozen `tests/` verifier (`KEY = 847291`):

| Harbor Job | Agent | Reward (`reward.txt`) | Cases Pass / Total | Exceptions | Verify Time | Total Job Time | Combined Peak RSS | Replay Digest |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `synth/b-verify-jobs/bme-143-iclr-bw-glyco-physiology-first-cau-oracle` | `oracle` | **1.0** | **72 / 72** | **0** | **25.144 s** | 41 s | **401.24 MiB** (parent 153.14 + worker 248.09) | `ac9ca4c1871026f8...` (12/12 OK) |
| `synth/b-verify-jobs/bme-143-iclr-bw-glyco-physiology-first-cau-nop` | `nop` | **0.0** | **20 / 72** | **0** | **3.156 s** | 19 s | 299.82 MiB (parent 153.32 + worker 146.49) | `98b49030ff8dbbe6...` (12/12 OK) |

- **Timeout Margin**: `verifier.timeout_sec = 600.0s` (inner `570s`) is **`23.9×`** the `25.144s` oracle verify time (exceeds `>= 4×`).
- **Memory Margin**: Combined peak RSS (`401.24 MiB`) uses `13.1%` of the `3072 MiB` (3 GiB) budget.

### Oracle Headroom Table (`KEY = 847291`)

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Local Limit | Local Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `plasma_rmse` (mg/dL) | 3.7972 | $\le 4.62$ | **17.81%** | 5.1449 (`R02`) | $\le 6.90$ | **25.44%** |
| `basal60_rmse` (mg/dL) | 18.2687 | $\le 22.80$ | **19.87%** | 20.8126 (`R07`) | $\le 27.50$ | **24.32%** |
| `suspend120_pinball` (mg/dL) | 1.7190 | $\le 2.14$ | **19.67%** | 2.1121 (`R02`) | $\le 2.81$ | **24.84%** |
| `magni_risk` | 1.9599 | $\le 2.40$ | **18.34%** | 2.3596 (`R00`) | $\le 2.99$ | **21.08%** |
| `dose_slew` (mg/dL eq.) | 1.5354 | $\le 1.90$ | **19.19%** | 1.8200 (`R02`) | $\le 2.25$ | **19.11%** |
| `min_bg` (mg/dL) | 102.8980 | $\ge 85.00$ | **+17.90 mg/dL** (44.74% of `[85, 125]`) | 102.8980 (`R02`) | $\ge 85.00$ | **+17.90 mg/dL** |
| `max_bg` (mg/dL) | 251.9858 | $\le 315.00$ | **+63.01 mg/dL** (33.17% of `[125, 315]`) | 251.9858 (`R01`) | $\le 315.00$ | **+63.01 mg/dL** |

Every binding pooled continuous SLA sits squarely inside the `15%–24%` sweet spot (`17.81%`–`19.87%`), and every per-regime continuous SLA has `19.11%`–`25.44%` headroom.

---

## 4. Docker & Hygiene Verification

- Temporary verification image `bmebench-b-bme-143-iclr-bw-glyco-physiology-first-cau:verify` deleted (`docker rmi -f`).
- Removed any transient `__pycache__` artifacts and re-confirmed `ZERO_LEAKS` across all files in `tasks/bme-143-iclr-bw-glyco-physiology-first-cau/`.
- **Verdict**: `ready_for_c`.
