# Role B Blind Independent Verification Report (Round 1)

**Task ID:** `bme-262-iros-smat-staged-multi-agent-train` (`T09_BRB`, `physics-robotics`)
**Verdict:** `ready_for_c`

---

## 1. Pre-Check: Anonymity, Authenticity & Contract Audit

1. **Day-1 Anonymity & Zero Provenance Leaks:**
   - Verified SHA-256 digests of `instruction.md`, `task.toml`, and all files under `environment/` against `PUBLIC-HANDOFF.md` (100% match).
   - Audited `instruction.md`, `task.toml`, `environment/*`, and `tests/*` for paper titles, author names, venue/DOI/arXiv/GitHub URLs, local usernames, hostnames, internal paths, and mirrors: **0 leaks**.
   - `environment/Dockerfile` uses the authorized `bmebench-base-physics-robotics:arm64` base image and retains default root user for Harbor Codex compatibility.
2. **Real-BME-Systems Authenticity:**
   - Confirmed genuine closed-loop 50 Hz bilateral hip exoskeleton deployment problem integrating the frozen upstream `ExoPolicy` (`net.npy`, 18→128→64→2 mirrored tanh MLP) and reference bilateral stride (`hips.txt`, 100-sample periodic gait) with coupled 2-DOF sagittal hip biomechanics, strap compliance deformation & drift/re-seating, cuff migration vs. posture shifts, 4-channel IMU fusion, bilateral EMG crosstalk & torque unloading, motor delay/lag, and five competing multi-objective deployment losses.
3. **Contract Completeness:**
   - `CONTRACT.md` specifies exact equations, stage transitions (`k=0, 120, 300`), tolerances, parameter envelopes, hard bounds, scoring definitions, mandatory probes, and resource budgets without ambiguity or hidden traps.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Built strictly from `CONTRACT.md` without inspecting `solution/` prior to freezing:

- **`tests/test.sh`**: Harbor 0.28.0 main-container entrypoint (`chmod +x`), caps numerical thread pools to 2 threads (`OPENBLAS`/`OMP`/`MKL`/`TORCH`/`NUMEXPR`), creates `/logs/verifier`, cleans temporary state via `trap cleanup EXIT`, and guarantees structured `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of 48 mandatory checks pass, else `0.0`).
- **`tests/worker_host.py`**: Isolated subprocess host with `/workspace` on `sys.path`, detached binary stdio IPC (redirecting stray `stdout` to `stderr`), strict read-only input mutation checks (`frame`, `state`, `nominal`), real finite float64 shape checks, and `Controller` subclass enforcement.
- **`tests/plant_sim.py`**: Independent analytic 6-harmonic Fourier gait simulator (`hips.txt`), exact analytic phase/velocity integrals, coupled anatomical compliance (`f, y, b`), strap deformation (`D[k]` with drift & re-seating), encoder/IMU/EMG noise & post-pilot artifacts/dropouts, and automated envelope self-audit (`validate_trial_envelope`) confirming every parameter stays strictly inside `CONTRACT.md` bounds.
- **`tests/run_verifier.py`**: Verifier-owned immutable `RefExoPolicy` (independent clean comparator + unmodified `nominal`), executing **48 mandatory checks** across 11 families:
  1. `integrity` (2 checks): SHA-256 verification of `net.npy`, `hips.txt`, and `exo_policy.py` prefix up to `# Compensation extension`; 40-tick independent fixed-actor output invariance (`<= 1e-7`).
  2. `probes` (3 checks):
     - `short_glitch_blackout`: 420-tick probe with maximum encoder glitches (`±0.05 rad`, `±1.6 rad/s`) at `k=340..342` immediately followed by 6 consecutive ticks of bilateral encoder loss (`k=343..348`), plus IMU burst and EMG artifact/dropout.
     - `phase_shift_sensitivity`: Two 420-tick steady `0.95 Hz`, amp `0.90`, neutral `0.13 rad`, full-effort trials offset by half a cycle (`RMS(Q_A - Q_B) > 0.15 rad`, `RMS(c_A - c_B) > 0.25` on `k=320..419`).
     - `causality_zero_lookahead`: Two 420-tick trials with identical prefix `k=0..350` and divergent artifacts `k>=351` (exact equality on `Q, W, c` over `k=0..350`).
  3. **6 Adversarial Hidden Regimes × 6 Trials = 36 Full Trials (`k=0..1299`, scored `k=315..1299`)**:
     - `regime_0_nominal_mixed`: Mixed cadence ramps/oscillations (`0.80–1.14 Hz`), moderate posture/migration/compliance drift, effort transitions (`0.42–0.96`), mixed `d in {2,3}` and `limit in {10,15}`, moderate multi-sensor artifacts.
     - `regime_1_cuff_vs_posture`: Large posture shifts (`±0.048..0.065 rad`) overlapping sharp cuff migrations (`±0.040..0.054 rad`), high strap compliance (`0.0088–0.0128`) with heavy drift (`±26–39%`) & re-seating (`0.70–1.30x`), `limit=15`, heavy IMU bursts/dropouts.
     - `regime_2_asymmetric_effort_unloading`: Alternating unilateral effort modulation (`0.345–0.99`), high unloading `L` (`0.36–0.495`), high bilateral EMG crosstalk `leak` (`0.11–0.188`), `limit=15`, heavy EMG artifacts & dropouts.
     - `regime_3_high_cadence_delay_saturation`: Fast cadence (`0.86–1.24 Hz`) with 3 ramps & reversals, lower hip inertia (`1.32–1.78`), higher opposition `beta` (`0.26–0.455`), `d in {2,3}`, `limit in {10,15}`.
     - `regime_4_multi_sensor_corruption`: High encoder Gaussian noise (`sigma_q` up to `0.00595`, `sigma_w` up to `0.189`) with dense overlapping encoder glitches/dropouts, IMU bursts/dropouts, and EMG artifacts/dropouts.
     - `regime_5_slow_gait_braking_combined`: Slower/variable cadence (`0.70–1.08 Hz`) stressing braking power reserve, `d=3`, slow motor `g` (`0.505–0.62`), combined large posture/migration/re-seating, alternating effort drops, high `L`/`leak`, and multi-sensor artifacts.
  4. `pooled_slas` (5 checks): Pooled arithmetic mean across all 36 trials (after any square root) against all 5 ceilings.
  5. `determinism` (1 check): Re-run Trial 0 in the same worker after the full suite (`max |diff| <= 1e-12`).
  6. `resources` (1 check): Wall time `<= 560 s` and combined verifier + worker peak RSS `<= 3072 MiB`.

---

## 3. Discrimination Matrix: 7 Independent Wrong Controls vs. Oracle

All wrong-control scripts reside strictly under `authoring/.../b-controls/r1/` (never in `tasks/`). Every wrong control failed `0.0` overall and failed **all 6/6 hidden regimes**:

| Candidate / Control | Reward | Checks Passed | Regimes Failed | Anatomical (`<=0.0096`) | Fidelity (`<=0.123`) | Braking (`<=0.00476`) | Assistance (`<=0.00605`) | Variation (`<=0.079`) | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **48/48** | **0/6** | **0.007149** | **0.089247** | **0.003874** | **0.003751** | **0.064303** | **63.60** |
| Control 1: Harbor `nop` (starter) | 0.0 | 2/3 (crash) | 6/6 | — | — | — | — | — | 0.27 |
| Control 2: `ctrl2_standalone_bypass` | 0.0 | 8/48 | 6/6 | 1.371203 (FAIL) | 0.475668 (FAIL) | 0.167348 (FAIL) | 0.051396 (FAIL) | 0.008476 (PASS) | 22.24 |
| Control 3: `ctrl3_decoupled_static` | 0.0 | 8/48 | 6/6 | 0.042296 (FAIL) | 0.250906 (FAIL) | 0.041164 (FAIL) | 0.019691 (FAIL) | 0.058100 (PASS) | 24.13 |
| Control 4: `ctrl4_strong_competent` (full SysID + Huber 4-state KF + EMG inv + rollout) | 0.0 | 7/48 | 6/6 | 0.018664 (FAIL) | 0.181460 (FAIL) | 0.015257 (FAIL) | 0.008495 (FAIL) | 0.102123 (FAIL) | 46.02 |
| Control 5: `ctrl5_round0_strategy` (`round0-tools/old.py`) | 0.0 | 7/48 | 6/6 | 0.052467 (FAIL) | 0.209181 (FAIL) | 0.014433 (FAIL) | 0.048943 (FAIL) | 0.083464 (FAIL) | 44.66 |
| Control 6: `r0_winner` (archived `gpt-6.2-sol` R0 winner) | 0.0 | 7/48 | 6/6 | 0.058885 (FAIL) | 0.216710 (FAIL) | 0.010736 (FAIL) | 0.054966 (FAIL) | 0.088897 (FAIL) | 55.91 |
| Control 7: `r0_upgraded_strong` (R0 winner + IMU/EMG fallback upgrade) | 0.0 | 19/48 | 6/6 | 0.013801 (FAIL) | 0.092541 (PASS) | 0.003132 (PASS) | 0.003852 (PASS) | 0.068670 (PASS) | 74.67 |

Notice why both strong competent baselines fail:
- `ctrl4_strong_competent` implements full calibration of encoder, strap, IMU, and EMG (including crosstalk & unloading), Huber-weighted Kalman fusion, and kinematic predictive rollout, yet fails **all 5/5 pooled SLAs and 36/36 trials** because local kinematic extrapolation cannot match a coupled 6-harmonic gait+posture+migration+compliance state-space filter and rollout.
- `r0_upgraded_strong` upgrades the archived Round 0 `gpt-6.2-sol` spline+QP winner with IMU fallback and EMG unloading estimation, passing 4/5 pooled SLAs yet failing **all 6/6 regimes (28/36 trials)** on `anatomical_error` (`0.013801` vs. `0.0096`) because IMU-only fallback without joint encoder+IMU fusion and paired IMU burst gating cannot survive wearable IMU bursts and dropouts during cuff migration and compliance re-seating.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker`:
- **`oracle` job**: `reward.txt = 1.0`, `0` Harbor exceptions, `48/48` checks passed, verifier wall time **`63.596 s`** (`9.43×` headroom vs. `verifier.timeout_sec = 600.0 s`, well above `>= 4×`), combined peak RSS **`87.75 MiB`** (`<= 3072 MiB`).
- **`nop` job**: `reward.txt = 0.0`, `0` Harbor exceptions.

| Metric | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Trial Oracle | Trial Ceiling | Worst-Trial Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `anatomical_error` (rad) | 0.007149 | 0.009600 | **25.53%** | 0.009082 | 0.011250 | 19.27% |
| `actor_fidelity` | 0.089247 | 0.123000 | **27.44%** | 0.123710 | 0.143000 | 13.49% |
| `braking_power_reserve` (W/Nm) | 0.003874 | 0.004760 | **18.62%** | 0.004659 | 0.005710 | 18.40% |
| `regularized_assistance_loss` | 0.003751 | 0.006050 | **37.99%** | 0.007143 | 0.008550 | 16.46% |
| `request_variation` | 0.064303 | 0.079000 | **18.60%** | 0.076070 | 0.091500 | 16.86% |

All 5 pooled continuous SLAs achieve `>= 18.6%` fair oracle headroom (with the binding axes `braking_power_reserve` and `request_variation` right in the `18.6%` sweet spot). Docker verification image `bmebench-b-bme-262-iros-smat-staged-multi-agent-train:verify` was removed and zero orphaned containers remain.
