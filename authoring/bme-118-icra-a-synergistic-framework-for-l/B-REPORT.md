# Role B Blind Independent Grader & Verification Report (Round 2)

- **Task ID**: `bme-118-icra-a-synergistic-framework-for-l`
- **Theme / Stack**: `T09_BRB` / `physics-robotics` (`linux/arm64`, CPU-only, `gpus = 0`)
- **Final Verdict**: **`ready_for_c`**

---

## 0. Blind Independence, Authenticity & Day-1 Anonymity Audit

1. **Strict Blindness Protocol**:
   - Audited only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) before independently designing and freezing `tasks/bme-118-icra-a-synergistic-framework-for-l/tests/{test.sh,verify.py,worker.py,scenarios.bin}`.
   - Confirmed `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, compiles C++17 `libwbc.so` (Cosserat RK4 shooting solver + neural backbone/policy inference), and caches clean immutable reference copies under `/opt/rig/`.
   - **Real-BME-Systems Authenticity**: Verified authentic 3-segment tendon-driven heated continuum robot physics (C++ RK4 Cosserat rod shooting solver, neural firmware prior/drive, 1-tick command queue + spool/encoder dynamics, cable backlash hysteresis, installed guide routing cross-coupling, two viscoelastic relaxing sleeves with reaction feedback and friction dissipation, bilateral moving protected spheres with thermal reservoir + cross-exchange + cumulative exposure + axial thermal take-up, and partial noisy live markers).
   - **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**` (including all 30 tensor block headers of `coefficients.bin`), and `tests/**`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found. Hidden fixture `tests/scenarios.bin` uses a flat little-endian binary format (`B118`) with zero archive headers, timestamps, or UID/GID metadata.

---

## 1. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

| File | SHA-256 | Role |
|---|---|---|
| `tests/test.sh` | `9fd1734504aaa45ebf2be4556bd0a948717f1a0ef480ad8525f1c0ab00878315` | Harbor 0.28.0 main-container entrypoint (`chmod 700 /tests`, 560 s guard inside 600 s timeout, single-thread BLAS, `trap cleanup EXIT`, guaranteed `results.json` + `reward.txt`) |
| `tests/verify.py` | `f61e291ba710bb4cf3e80eb5cdcdc3152758e6b4b2a653c9c1701347ebbc2c5c` | Root-owned authoritative Cosserat plant simulator (clean `/opt/rig/cpp/build/libwbc.so` and `coefficients.bin`), staging validator, `/proc` tree RSS sampler, independent `Firmware.drive` auditor (`<= 1e-10 mm`), and conjunctive SLA grader |
| `tests/worker.py` | `a36717167bb217930cd7423e4a75fbddb7c90fe8ce14814f4cc998beacc37804` | Unprivileged (`nobody`) isolated worker (`python3 -I`, 2-CPU affinity, 3 GiB `RLIMIT_AS`, private OS pipe IPC, stdout silence enforcement, read-only input mutation detection, `CosseratRobot`/`Controller` signature & defaults check, exact single-call `Controller.advance` audit) |
| `tests/scenarios.bin` | `d6795fa40e30d949478c3d69a27e27bf3106c129e6215d5b057f47246b0f6979` | Pre-generated deterministic 14-run adversarial hidden suite across 7 physical regimes (320 KB, loads in < 10 ms) |

### Hidden Case Families (23 Total Conjunctive Checks across 9 Families)

- **`integration_contract` (3 checks)**: Modified regular files only (no symlinks), clean runtime/C++/coefficients staging, API signatures & constructor defaults, unprivileged worker execution, empty stdout, read-only inputs, exact single `advance` call with unmodified `B` and `Firmware.drive` match (`<= 1e-10 mm`), peak worker tree RSS `<= 3 GiB`.
- **7 Distinct Adversarial Physical Regimes (14 runs, 18 approach + 54–72 scored ticks each; 880 scored ticks total)**:
  1. `dual_sleeve_shear` (Runs 0–1, N = 60, 64): Counter-shearing moving sleeves competing with sweeping spheres and curved 3D tracking.
  2. `sweeping_thermal_corridor` (Runs 2–3, N = 68, 72): Long-horizon bilateral spheres sweeping across 7–9 distinct shaft segments, stressing thermal reservoir, cross-exchange, cumulative exposure `D`, buffered clearance `S`, and thermal axial take-up.
  3. `backlash_reversal_routing` (Runs 4–5, N = 58, 62): High cable backlash (`b in [0.21, 0.27] mm`), strong gain mismatch (`+-6–9%`), slow response (`0.41–0.54`), and multi-axis sign reversals stressing guide routing and hysteresis inversion.
  4. `load_jump_dropout` (Runs 6–7, N = 60, 66): Heavy payload (`0.17–0.21 N`), step jumps in lateral tip force `(Fx, Fy)`, and overlapping intermediate marker blackouts (both nodes 10 and 20 simultaneously absent while tip remains live).
  5. `distal_aiming_pivot` (Runs 8–9, N = 56, 62): High-curvature distal aiming sweeps coupled with mid-shaft arching and sleeve centering.
  6. `approach_heat_pinch` (Runs 10–11, N = 54, 60): Heterogeneous slow/fast actuator channels (`0.41–0.76`) with early approach pinch preserving `W`, `D`, and `S` across all ticks `k >= 0`.
  7. `full_coupled_adversarial` (Runs 12–13, N = 66, 72): Full simultaneous coupling of heavy load, high backlash, slow channels, load jumps, dual marker dropouts, counter-shearing sleeves, sweeping dual spheres, and curved distal aiming over long horizons.
- **`pooled_slas` (6 checks)**: Conjunctive RMS limits across all 880 concatenated scored ticks without rounding.

---

## 2. Discrimination Matrix (6 Independent Wrong Controls vs Oracle)

All wrong controls were stored privately under `authoring/bme-118-icra-a-synergistic-framework-for-l/b-controls/r2/` (plus archived Round 1 controls under `a-controls/`) and evaluated freshly against the frozen verifier inside Docker:

| Control | Description | Reward | Pass / Total | Pooled Metrics (`bb / trk / slv / jrk / T / aim`) | Failed Families / Failure Modes |
|---|---|---:|---:|---|---|
| **Control 1: `nop`** | Untouched starter workspace | **0.0** | 0 / 1 | N/A (gated at staging) | `integration_contract` (both required files unchanged) |
| **Control 2: `standalone-bypass`** | Compilable bypass skipping `Firmware.drive` (forged zero drive to `advance`) | **0.0** | 3 / 23 | `5.152 / 5.207 / 3.312 / 0.1956 / 4.552 / 9.222` | All 7 physical families (`drive_mismatch` + limits) + 6/6 `pooled_slas` |
| **Control 3: `decoupled-no-sleeve-thermal`** | Static routing + minimum-norm tip/axis IK ignoring backlash, sleeves, and spheres | **0.0** | 4 / 23 | `3.166 / 8.411 / 1.763 / 0.0019 / 2.794 / 4.438` | All 7 physical families + 5/6 `pooled_slas` |
| **Control 4: `strong-competent-baseline-b`** | Role B independent full-calibration + EKF observer + 1-step/myopic IK with reactive sphere barrier & EWMA smoothing | **0.0** | 6 / 23 | `0.082 / 2.912 / 0.967 / 0.0245 / 0.851 / 1.935` | All 7 physical families + 3/6 `pooled_slas` (`tracking`, `sleeve`, `aiming`) |
| **Control 5: `strong-competent-baseline-h2`** | Full-physics 2-step (`H = 2`) `lsq_linear` MPC with full calibration, routing, sleeve & thermal model (`gpt-6.2-sol medium` caliber) | **0.0** | 19 / 23 | `0.103 / 0.219 / 0.440 / 0.0375 / 0.747 / 0.513` | **`backlash_reversal_routing`**, **`approach_heat_pinch`**, and **2 competing `pooled_slas` (`jerk = 0.03754 > 0.0355`, `aiming = 0.5127 > 0.484`)** |
| **Control 6: `r1-winner`** | Archived Round 1 `gpt-6.2-sol medium` winning strategy | **0.0** | 3 / 23 | `2.509 / 6.653 / 2.490 / 0.1463 / 3.114 / 4.299` | All 7 physical families + 6/6 `pooled_slas` |
| **Oracle (`solution/`)** | Reference 5-step coupled Clarabel QP + joint EKF | **1.0** | **23 / 23** | `0.078 / 0.225 / 0.362 / 0.0292 / 0.752 / 0.209` | **0 failures** |

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table

Executed via native `harbor run -e docker` (Harbor 0.28.0, `0` exceptions):

- **Harbor `oracle` job**: `reward.txt = 1.0`, `23 / 23` pass, `0` exceptions, total Harbor job time `53 s`, verifier `elapsed_sec = 37.686 s` (`verifier.timeout_sec = 600 s` = **15.9×** oracle verify time, well above `>= 4×`), peak worker RSS **`75.97 MiB`** (`<< 3072 MiB`).
- **Harbor `nop` job**: `reward.txt = 0.0`, `0 / 1` pass, `0` exceptions, total Harbor job time `14 s`.

### Pooled Continuous SLA Headroom (Oracle vs Strong 2-Step Baseline vs Contract Limit)

| Pooled Metric | Contract Limit (`<=`) | Oracle (Harbor) | Oracle Headroom | 2-Step Strong Baseline (`H=2`) | 1-Step Strong Baseline (Role B) |
|---|---:|---:|---:|---:|---:|
| Backbone error (mm) | `0.1100` | `0.077903` | **+29.18%** | `0.103249` (+6.14%) | `0.081892` (+25.55%) |
| Tracking error (mm) | `0.4390` | `0.224923` | **+48.76%** | `0.219345` (+50.04%) | `2.911594` (**FAIL**) |
| Elastic sleeve disp. (mm) | `0.6500` | `0.362023` | **+44.30%** | `0.439784` (+32.34%) | `0.966648` (**FAIL**) |
| Normalized drive jerk | `0.0355` | `0.029171` | **+17.83%** | `0.037540` (**FAIL -5.75%**) | `0.024452` (+31.12%) |
| Excess temperature | `0.8950` | `0.751889` | **+15.99%** | `0.747279` (+16.51%) | `0.851026` (+4.91%) |
| Aiming error (mm) | `0.4840` | `0.208855` | **+56.85%** | `0.512719` (**FAIL -5.93%**) | `1.934843` (**FAIL**) |

### Per-Run Oracle Summary (All 14 Runs Pass with Zero Violations)

| Run | Family | Scored Ticks | `bb` (`<=0.139`) | `trk` (`<=0.64`) | `slv` (`<=0.98`) | `jrk` (`<=0.0478`) | `T` (`<=1.02`) | `aim` (`<=1.055`) | `W_max` (`<=73.5`) | `D_max` (`<=68`) | `S_min` (`>=4.93`) | `tip_max` (`<=1.745`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `dual_sleeve_shear` | 60 | 0.0640 | 0.2441 | 0.4206 | 0.03479 | 0.8474 | 0.2157 | 13.8 | 36.1 | 7.25 | 0.494 |
| 1 | `dual_sleeve_shear` | 64 | 0.0736 | 0.1761 | 0.2931 | 0.02811 | 0.8120 | 0.2349 | 6.2 | 47.4 | 6.65 | 0.421 |
| 2 | `sweeping_thermal_corridor` | 68 | 0.0628 | 0.2625 | 0.5305 | 0.04572 | 0.8125 | 0.2527 | 22.3 | 37.2 | 6.75 | 0.498 |
| 3 | `sweeping_thermal_corridor` | 72 | 0.0736 | 0.2136 | 0.3621 | 0.02960 | 0.7629 | 0.2228 | 14.0 | 40.5 | 6.45 | 0.624 |
| 4 | `backlash_reversal_routing` | 58 | 0.0888 | 0.2439 | 0.4268 | 0.03424 | 0.6770 | 0.2620 | 23.1 | 10.6 | 7.20 | 0.566 |
| 5 | `backlash_reversal_routing` | 62 | 0.0715 | 0.1544 | 0.2167 | 0.02126 | 0.7497 | 0.1602 | 4.4 | 27.6 | 6.95 | 0.334 |
| 6 | `load_jump_dropout` | 60 | 0.1115 | 0.2464 | 0.3262 | 0.02116 | 0.7028 | 0.1781 | 8.8 | 9.0 | 7.87 | 0.584 |
| 7 | `load_jump_dropout` | 66 | 0.0773 | 0.2538 | 0.3191 | 0.02872 | 0.6582 | 0.2427 | 9.2 | 6.1 | 8.62 | 0.614 |
| 8 | `distal_aiming_pivot` | 56 | 0.0830 | 0.1918 | 0.1655 | 0.02725 | 0.5998 | 0.1375 | 2.3 | 4.4 | 8.47 | 0.581 |
| 9 | `distal_aiming_pivot` | 62 | 0.0689 | 0.2184 | 0.2787 | 0.03250 | 0.7021 | 0.1672 | 9.5 | 15.8 | 7.28 | 0.530 |
| 10 | `approach_heat_pinch` | 54 | 0.0685 | 0.1530 | 0.2862 | 0.02168 | 0.5849 | 0.1890 | 7.5 | 2.5 | 8.14 | 0.493 |
| 11 | `approach_heat_pinch` | 60 | 0.0803 | 0.2452 | 0.2945 | 0.02088 | 0.7880 | 0.2137 | 7.2 | 29.4 | 7.23 | 0.392 |
| 12 | `full_coupled_adversarial` | 66 | 0.0685 | 0.2647 | 0.4784 | 0.02194 | 0.8651 | 0.2210 | 16.1 | 43.2 | 7.05 | 0.529 |
| 13 | `full_coupled_adversarial` | 72 | 0.0869 | 0.2253 | 0.4246 | 0.02706 | 0.8329 | 0.1706 | 20.3 | 45.3 | 6.93 | 0.481 |

Docker hygiene confirmed: temporary verification image `bmebench-b-bme-118-icra-a-synergistic-framework-for-l:verify` deleted and all containers executed with `--rm`.
