# Role B Blind Independent Grader & Verification Report

Task ID: `bme-302-ieeetmrb-autocam-hierarchical-path` (`T09_BRB`, `physics-robotics`)

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Provenance**: Audited `instruction.md`, `task.toml`, `PUBLIC-HANDOFF.md`, and all 7 files in `environment/`. Verified exact SHA-256 match against `PUBLIC-HANDOFF.md`, zero paper/author/venue/DOI/arXiv/GitHub leaks, zero local username/hostname/path/mirror leaks.
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64` and preserves default root user.
- **Real-BME-Systems Authenticity**: Confirmed authentic surgical-robotics pickup-camera kinematics (`Arm.fk_prograsp_420093`, `BASE`, `PICKUP`), camera placement geometry (`orient_camera`), and multi-term Huber tracking cost (`TrackingCost.computeCost` / `Replay.stepSimulator`). No toy/stdin-stdout regression and no ambiguity or contradiction in `CONTRACT.md`.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Implemented strictly from `CONTRACT.md` without `tests/Dockerfile` (Harbor 0.28.0 main-container execution):
- [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-302-ieeetmrb-autocam-hierarchical-path/tests/test.sh): Sets thread caps (`OPENBLAS/OMP/MKL/TORCH/NUMEXPR_NUM_THREADS=2`), creates and cleans an isolated staging directory via `trap cleanup EXIT`, runs `/tests/grader.py`, and guarantees fallback `/logs/verifier/results.json` and `/logs/verifier/reward.txt` on crash/timeout.
- [grader.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-302-ieeetmrb-autocam-hierarchical-path/tests/grader.py): Enforces:
  1. `integrity_and_contract` (7 checks): exact SHA-256 verification of immutable `arm.py`, `geometry.py`, and pre-marker prefixes of `costComputation.py` and `solverSimulator.py`; clean 4-file isolated staging; fixed code-object identity verification pre- and post-run (anti-monkey-patch / anti-bypass); `N=6` smoke interface + direct `TrackingCost.estimate()` contract verification; clip-order-independence & determinism (`max_abs_diff <= 1e-10` on reversed probe subset); zero side-effect files created in staging; peak RSS `<= 3072 MiB`.
  2. **13 Hidden Adversarial Regimes (`16` clips each = `208` clips, `N = 112` rows, `23,296` endpoint samples, `93,184` substep checks)** in [workloads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-302-ieeetmrb-autocam-hierarchical-path/tests/workloads.py):
     - `R01_nominal_table_box_arc`: Multi-harmonic wire sweep over a table-mounted exclusion volume, constant delay `d in {0,1,2}`, moderate flex drift.
     - `R02_delay_step_up_repeat`: Mid-clip delay step-up (`d0 < d1`) generating repeated source samples.
     - `R03_delay_step_down_skip`: Mid-clip delay step-down (`d0 > d1`) generating skipped source samples.
     - `R04_long_midclip_outage`: 16–22 frame contiguous `fix` outage across curved maneuver & box passage.
     - `R05_end_clip_outage_high_delay`: High constant delay (`d in {3,4}`) plus 10–14 frame terminal outage.
     - `R06_burst_gross_outliers`: 4–6 multi-frame bursts of 20–55 mm / 18–45° corrupted `fix` detections.
     - `R07_flex_and_hysteresis_backlash`: Strong cantilever flex drift (up to ~3 cm / 6°) + reversal hysteresis deadband + periodic outages.
     - `R08_floor_clearance_dive`: Low-table dive pushing ideal `p_Z` below the `0.018 m` floor guard.
     - `R09_viewing_cone_zy_limit`: Strong yaw+elevation normal tilt pushing `-n_Y` below the `z_Y >= 0.35` viewing-cone guard.
     - `R10_reach_wrist_envelope`: Deep `+Y` extension binding the prismatic `q2 <= 0.24 m` reach envelope alongside box clearance.
     - `R11_tight_box_roof_substep`: High table-mounted box roof (`z <= 0.0445 m`) with fast lateral crossings stressing 1/4, 1/2, 3/4 substep collision checks.
     - `R12_fast_dynamic_reversal`: High-tempo double-reversal motion stressing `STEP`, `ACC`, optical-step (`0.015 m`), and FOV (`31.1° x 24.4°`) coupling.
     - `R13_compound_stress_all_faults`: Simultaneous delay change, 10–14 frame outage, gross outlier bursts, strong flex + hysteresis backlash, and floor/viewing-cone + box binding.
  3. **Pooled SLA (`pooled_sla`, 5 checks)** across all 23,296 endpoints plus **13 per-regime SLAs** (exact `CONTRACT.md` inclusive limits, zero metric tolerance; `1e-8` additive physical guard tolerance). Total hidden checks: **233** (`7 + 208 + 13 + 5`).

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `233/233` passed, `0` Harbor exceptions, verifier elapsed **`85.663 s`** (`7.00x` below `timeout_sec = 600.0`), peak RSS **`112.03 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `2/3` passed (`smoke_exception`), `0` Harbor exceptions, elapsed `0.006 s`.

### Oracle Pooled & Worst-Regime Headroom Table
| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Aim (deg) | 0.26781 | 0.42 | **36.2%** | 0.37635 (`R13`) | 0.537 | **29.9%** |
| Range (mm) | 0.48139 | 1.15 | **58.1%** | 0.93975 (`R05`) | 1.67 | **43.7%** |
| Horizon (deg) | 0.01880 | 0.0266 | **29.3%** | 0.02232 (`R12`) | 0.0335 | **33.4%** |
| Acceleration (frac) | 0.19237 | 0.324 | **40.6%** | 0.22838 (`R12`) | 0.373 | **38.8%** |
| Placement (1000×cost) | 2.77915 | 3.54 | **21.5%** | 3.86554 (`R12`) | 4.62 | **16.3%** |

All 13 regimes passed `17/17` (zero guard violations across all 208 clips / 93,184 substep checks, all 5 metrics passing with `>= 16.3%` worst-regime headroom and `>= 21.5%` pooled headroom).

## 4. Independent Wrong-Control Discrimination Matrix
All 6 independent controls were executed inside fresh Docker containers (`--cpus=2`, thread caps `= 2`) through the frozen `/tests/test.sh` (scripts stored privately in `authoring/.../b-controls/run_controls.py`):

| Control | Reward | Passed / Total | Failed Families | Failure Mode & Pooled Metrics |
|---|---:|---:|---:|---|
| `nop` | **0.0** | 2 / 3 | 1 | `smoke_exception` (`NotImplementedError`) |
| `standalone_bypass` | **0.0** | 2 / 3 | 1 | Blocked by 4-file isolated staging (`ModuleNotFoundError` for external helper) |
| `tamper_fixed_code` | **0.0** | 0 / 1 | 1 | Caught by `static_immutability` SHA-256 verification |
| `decoupled_naive` | **0.0** | 7 / 233 | 14 | Fails all 5 pooled metrics (`aim=13.81, rng=12.13, hor=2.61, acc=1.32, plc=182.06`) & 13/13 regimes |
| `strong_competent_baseline` | **0.0** | 33 / 233 | 14 | Constant global delay + MAD + Savitzky-Golay + upper-face projection + reactive STEP/ACC IK fails all 5 pooled metrics (`aim=17.56, rng=10.20, hor=4.79, acc=0.569, plc=417.72`) & 13/13 regimes |
| `strong_competent_v2_oracle_est` | **0.0** | 21 / 233 | 14 | Even with oracle-grade 1-changepoint IRLS spline estimator + smoothed upper-face spherical projection + exact IK + whole-clip joint Tikhonov smoothing, passes Aim (`0.251`), Range (`0.467`), Placement (`1.709`), yet FAILS pooled Horizon (`0.03568 > 0.0266`), pooled Acceleration (`0.3702 > 0.324`), and substep/dynamic guards across 13/13 regimes |

All 6 wrong controls scored `0.0`, and native Harbor double baseline verified `oracle = 1.0` / `nop = 0.0` with zero exceptions. Task is ready for Role C.
