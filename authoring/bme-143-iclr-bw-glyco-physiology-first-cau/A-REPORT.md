# Round 1 engineering report (`bme-143-iclr-bw-glyco-physiology-first-cau`)

## 1. Round 0 Post-Mortem & Structural Escalation Strategy

Round 0 (archived to `easy-pool/bme-143-iclr-bw-glyco-physiology-first-cau__round-0`) was solved (`1.0`, `72/72`, `52.6 s`) by `gpt-6.2-sol medium` in 1 attempt (140 turns). Inspecting the winning trajectory revealed four structural simplifications in the Round 0 plant that allowed a 7-state reduced Gaussian-mixture EKF plus a static step-0 impulse-response coordinate-descent MPC to reach near-optimal performance:

1. **Deterministic, error-free subcutaneous insulin states `(I1, I2, X)`**: Because Round 0 handed exact `tau_i`, `tau_m`, and `u_basal` in the constructor with zero actuation lag, the winning solver shared one deterministic `(I1, I2, X)` vector across all mixture components and precomputed a single static `_response_matrix` once at `step_idx == 0`.
2. **Narrow sensitivity range (`[0.70, 1.30] F`) and gentle transitions**: The winning solver hard-clamped `si` to `[0.70, 1.30]` and used a tiny constant process variance (`0.00022/step`) with worst-case safety `high_si <= 1.30`.
3. **Idealized meals & simple square sensor offsets**: Announced meals always landed at the exact onset boundary with error in `[-28%, +36%]`, so unconditionally injecting `1.05 * meal` never double-counted; sensor offsets were short (4–9 steps) square pulses with no gradual compression-low recovery or single-tick telemetry glitches.
4. **No high-glucose excursion axis and loose safety/local slack**: Without an explicit hyperglycemia index, the solver could float higher during resistant regimes to clear the `85 mg/dL` lower safety bound while leaving large slack on `max_bg` (`246.5` vs `315.0`).

Round 1 eliminates all four simplifications while preserving 100% real-BME-systems authenticity, the exact upstream 7-state RK2 midpoint ODE kernel (`environment/physiology.py`), the exact `Controller`/`Observer` interface (so the unmodified Round 0 winning solver runs cleanly and fails mechanically on the hardened physics), and exact upstream risk formulas (`magni_risk_array` and `kovatchev_risk` HBGI from `t1d-unified/src/metrics.py`):

- **Coupled latent patient pharmacokinetics & time-varying basal equilibrium**: The constructor supplies nominal onboarding calibrations only. True episode-constant `tau_i_true` varies in `[0.65, 1.45] * tau_i` (clamped `[30, 84]` min), true `tau_m_true` varies in `[0.68, 1.42] * tau_m` (clamped `[18, 66]` min, with mass-conserving meal impulses `C * k_carb / tau_m_true`), and hidden time-varying basal equilibrium `u_basal_true(t)` varies in `[0.65, 1.42] * basal_rate` (patient calibration mismatch + diurnal dawn rhythm + metabolic coupling). Consequently, `(I1, I2, X)` are no longer deterministic and static step-0 impulse matrices break.
- **Irreversible two-interval (10-minute) pump delivery pipeline**: Commanded rates enter an exact 2-step FIFO queue initialized to `(basal_rate, basal_rate)`. On `[5k, 5k+5)` the plant applies `u_{k-2}` while `u_k` enters the queue for `[5(k+2), 5(k+3))`. Both counterfactual branches (`basal60` and `suspend120`) deliver the two already-committed queued rates `(u_{k-2}, u_{k-1})` before switching to the branch command (`basal_rate` or `0.0`).
- **Two-timescale non-stationary sensitivity (`[0.55, 1.65] F`) + realistic clinical meals + diverse sensor faults**: Rapid exercise sensitization (`+0.30..+0.40` shifts over 1–3 steps) and acute stress resistance (`-0.25..-0.35`), biphasic high-fat/protein delayed second meal waves (40–75 min post-onset), delayed meal announcements (`0–4` steps late) with wide carb error (`[-45%, +70%]`, including severe overestimation), extended variable-duration offsets (`4–16` steps, up to `±55 mg/dL`), gradual 2-step compression-low recovery tails, sporadic single-tick telemetry glitches, higher AR(1) correlation (`rho` up to `0.72`, `sd` up to `4.8`), and up to 7-step dropouts.
- **Six competing tight Pareto axes + dual-lock pooled & per-regime ceilings + `[70, 340]` safety envelope**: Adds Kovatchev High Blood Glucose Index (`hbgi`) alongside `plasma_rmse`, `basal60_rmse`, `suspend120_pinball`, `magni_risk`, and `dose_slew` across 12 hidden regimes × 20 episodes (240 scored episodes, 69,120 scored decisions + 12 reverse-order bit-identical replays; `85` mandatory checks across `15` families).

## 2. Scope, Source Evidence & Integrity

- `environment/physiology.py` retains AST-identical `physio_step_rk2` and `from_clinical` from upstream `t1d-unified/src/cid_meal_observer.py` (head SHA `75735f87ae91fcf9768663ac1c97f29ae6856a6e`).
- `environment/observer.py` and `environment/controller.py` keep byte-identical fixed prefixes and edit boundaries (`    # BEGIN implementation`).
- `tests/bench.py` retains AST-identical `magni_risk_array` and `kovatchev_risk` from upstream `t1d-unified/src/metrics.py`, runs candidate code in an isolated `python3 -IB` subprocess as `uid=65534, gid=65534` over a binary stdin/stdout pipe, enforces exact SHA-256 digests and `co_firstlineno` checks via `worker.py`, enforces combined parent + worker RSS `<= 3 GiB`, and enforces 12/12 reverse-order bit-identical float64 replay.
- Verified single-byte mutation of `/workspace/physiology.py` returns `reward = 0.0` (`0/85`, `changed fixed code in physiology.py`).
- Private `audit.py` confirmed AST matches, exact `CONTRACT.md` threshold alignment, syntax validity of all solutions/controls, zero symlinks, and zero provenance/user/mirror leaks (`AUDIT PASSED (ZERO LEAKS)`).

## 3. Hidden Population (12 Adversarial Clinical Regimes)

| ID | Regime Name | Dominant Coupled Stressors |
|---|---|---|
| 0 | `R00_slow_insulin_exercise_surge` | Slow hidden `tau_i` (`1.22–1.42×`), abrupt exercise `si` surge (`+0.36`), unannounced meals + 2 snacks |
| 1 | `R01_dawn_resistance_biphasic_unann` | Strong dawn basal surge (`1.14–1.30× + 0.16`), acute resistance (`-0.32`), slow `tau_m`, biphasic unannounced meals, 5-step gaps |
| 2 | `R02_overbasaled_carb_overest_late_ann` | Over-basaled (`0.70–0.84×`), fast `tau_i`, heavily overestimated (`+20%..+68%`) and late (`0–4` steps) reports, 3-step gaps |
| 3 | `R03_deep_ramping_compression_fast_gut` | Deep ramping-recovery compression lows (`-42 mg/dL`, 5–13 steps), fast hidden `tau_m`, late announcements |
| 4 | `R04_long_pos_offset_unann_high_ar` | Extended positive offsets (`+36 mg/dL`, 8–16 steps), high AR(1) (`rho=0.72, sd=3.6`), slow `tau_i`, silent meals, 5-step gaps |
| 5 | `R05_extreme_si_swing_long_gap_biphasic` | Extreme bi-directional `si` swings (`±0.40`), 7-step dropouts, large biphasic meals, mixed `tau_i`/`tau_m`/`u_basal` |
| 6 | `R06_high_noise_glitches_neg_offset_late` | High noise (`sd=4.8, rho=0.65`) + single-tick glitches, ramping negative offsets, frequent delayed/biased reports (`[-42%, +62%]`) |
| 7 | `R07_fast_insulin_lagged_cgm_triple_snacks` | Fast hidden `tau_i`, long interstitial lag (`16 min`), 3 overlapping snacks + biphasic meals + exercise surge |
| 8 | `R08_slow_pk_pd_dawn_pos_offset_silent` | Simultaneously slow `tau_i` (`1.20–1.40×`) and `tau_m` (`1.20–1.40×`), strong dawn surge, extended `+32 mg/dL` offsets (7–15 steps), silent meals |
| 9 | `R09_rapid_exercise_post_overest_meal` | Postprandial exercise surge (`+0.40`) + basal dip after overestimated (`+15%..+65%`) delayed announcements, 5-step gaps |
| 10 | `R10_severe_neg_offset_long_gap_glitches` | Severe ramping negative offsets (`-40 mg/dL`, 6–15 steps), 6-step gaps, high noise (`sd=4.1, rho=0.60`) + glitches, `±0.30` `si` shifts |
| 11 | `R11_combined_stress_all_axes` | Simultaneous wide `tau_i`/`tau_m`/`u_basal` mismatch, `±0.34` `si` shifts, biphasic + delayed misreported meals, alternating `±35` offsets, 6-step gaps, glitches |

## 4. Round 1 Reference Oracle Design (`solution/`)

- **13-State Coupled Multi-Hypothesis Nonlinear Observer (`solution/observer.inc`)**: Tracks the full coupled continuous state `(I1, I2, X, Gp, Gint, D1, D2, si, b_mult, ti_mult, tm_mult, e_ar, bias)` across up to 20 retained Gaussian-mixture hypotheses using the exact 2-step committed pump pipeline `(q0, q1)` and an analytical midpoint 11×11 coupled transition Jacobian. Branches jointly over: (i) unannounced meals / biphasic second waves, (ii) abrupt `si`/`b_mult` regime transitions during active insulin action, (iii) on-time vs late (`1–4` steps delayed) meal announcements to prevent double-counting, and (iv) a 3-state sensor fault automaton (`clean`, `active_plateau`, `ramp_recovery`) plus single-tick glitch rejection, while estimating `noise_sd` and AR(1) `rho` online. Counterfactual `basal60` and `suspend120` forecasts propagate each component through the delayed `(q0, q1)` pipeline and compute mixture P10 quantiles using local state/parameter gradients plus causal 6-step ACI downside calibration.
- **Online Parameter-Adaptive Delayed Multi-Block MPC (`solution/controller.inc`)**: Recomputes the unit-impulse response curve online at every decision from inferred `(ti_mult, b_mult, si)`, advances the nominal and adverse trajectories through the irreversible committed pipeline `(q0, q1)`, optimizes a 14-block 4-hour delivery schedule balancing Magni risk, HBGI, and slew via coordinate descent, and applies a 56-step multi-corner delayed-recovery safety barrier over `(ti_hat, ti_lo, ti_hi)`, elevated `si_hi`, lowered `b_mult`, and discounted gut reserves with slew-respecting fallback.

## 5. Calibration, Headroom & Deterministic Multi-Seed Replication

Verified inside Docker (`bmebench-a-bme-143-iclr-bw-glyco-physiology-first-cau:r1`, `--rm --network none --memory 3g --memory-swap 3g --cpus 2`) twice each on Development (`395713`), Regression (`1726453473`), and a brand-new unseen Fresh Holdout (`4109827651`, drawn after freezing code, contract, and thresholds). All headroom values use `100 * (limit - val) / limit` for upper ceilings and `100 * (val - limit) / limit` for `min_bg`.

| Check | Limit | Development (`395713`) | Regression (`1726453473`) | Fresh Holdout (`4109827651`) |
|---|---:|---:|---:|---:|
| Pooled Plasma RMSE | `<= 5.85` | 4.79460 (18.04%) | 4.61475 (21.12%) | 4.84434 (17.19%) |
| Pooled Basal60 RMSE | `<= 23.80` | 19.43153 (18.35%) | 19.03186 (20.03%) | 19.08811 (19.80%) |
| Pooled Suspend120 Pinball | `<= 3.75` | 3.05589 (18.51%) | 3.00392 (19.90%) | 3.03220 (19.14%) |
| Pooled Magni Risk | `<= 3.05` | 2.47152 (18.97%) | 2.43584 (20.14%) | 2.46492 (19.18%) |
| Pooled HBGI | `<= 4.65` | 3.77826 (18.75%) | 3.72475 (19.90%) | 3.74393 (19.49%) |
| Pooled Dose Slew | `<= 2.30` | 1.88528 (18.03%) | 1.86523 (18.90%) | 1.88886 (17.88%) |
| Worst Regime Plasma RMSE | `<= 8.80` | 7.29359 (17.12%) | 6.71978 (23.64%) | 7.29491 (17.10%) |
| Worst Regime Basal60 RMSE | `<= 27.80` | 22.86455 (17.75%) | 22.44371 (19.27%) | 21.78515 (21.64%) |
| Worst Regime Suspend120 Pinball | `<= 4.45` | 3.67194 (17.48%) | 3.42478 (23.04%) | 3.65109 (17.95%) |
| Worst Regime Magni Risk | `<= 3.65` | 2.91619 (20.10%) | 2.95741 (18.98%) | 2.80489 (23.15%) |
| Worst Regime HBGI | `<= 6.30` | 5.13809 (18.44%) | 4.87466 (22.62%) | 4.98521 (20.87%) |
| Worst Regime Dose Slew | `<= 2.75` | 2.19835 (20.06%) | 2.17233 (21.01%) | 2.23706 (18.65%) |
| Safety Minimum BG | `>= 70.0` | 83.09767 (18.71%) | 81.33880 (16.20%) | 84.70354 (21.01%) |
| Safety Maximum BG | `<= 340.0` | 252.89912 (25.62%) | 267.67131 (21.27%) | 262.82801 (22.70%) |

Every single pooled and per-regime continuous axis sits squarely inside the `17.10%–23.64%` headroom band across all three seeds (zero slack canyons, zero brittle thresholds).

| Suite | Seed | Rewards (r1/r2) | Cases | Seconds (r1/r2) | Combined Peak RSS (MiB) | Exact Replay Digest (matched r1 == r2) |
|---|---:|---|---|---|---|---|
| Development | 395713 | `1.0 / 1.0` | `85/85` | `35.98 / 35.38` | `431.8 / 431.2` | `0b759ac35758561d...` (12/12 twice) |
| Regression | 1726453473 | `1.0 / 1.0` | `85/85` | `34.41 / 36.41` | `431.3 / 431.9` | `d043ac765c53a38c...` (12/12 twice) |
| Fresh Holdout | 4109827651 | `1.0 / 1.0` | `85/85` | `33.48 / 38.68` | `431.6 / 431.3` | `20b0f0af08e983df...` (12/12 twice) |

- **Runtime Headroom**: `600 s` outer (`570 s` inner) timeout is **`15.5×`** the slowest full-suite oracle run (`38.68 s`), well above `>= 4×`.
- **Memory Headroom**: Combined peak RSS (`431.9 MiB`) is `14.1%` of the `3072 MiB` budget.

## 6. Adversarial Negative Controls (`runs/r1/ctrl_*`, Dev Seed `395713`)

All 6 non-sabotaged negative controls completed the full 252-episode protocol with `12/12` bit-identical replay and **ALL 6 FAILED (`0.0`)**:

| Control | Description | Reward | Pass / Total | Regimes Failing `>=1` / `>=2` Local Axes | Pooled `G` (`<=5.85`) | Pooled `H` (`<=23.80`) | Pooled `Q` (`<=3.75`) | Pooled `MR` (`<=3.05`) | Pooled `HBGI` (`<=4.65`) | Pooled `du` (`<=2.30`) | BG Range `[70, 340]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`r0_winner`** | Exact unmodified Round 0 winning `gpt-6.2-sol` code (`1.0` on R0) | **0.0** | `56 / 85` | **10 / 7** | 11.84 | 26.77 | 9.47 | 4.09 | 2.57 | 2.00 | `[27.2, 274.6]` (FAIL) |
| **`r0_oracle`** | Unmodified Round 0 reference oracle (`1.0` on R0) | **0.0** | `65 / 85` | **10 / 6** | 7.32 | 23.67 | 7.89 | 3.15 | 3.07 | 1.97 | `[50.8, 250.3]` (FAIL) |
| **`strong_competent_baseline`** | Upgraded Round 1 11-state coupled nonlinear EKF + delayed 2-block Magni/HBGI MPC + delayed-recovery barrier | **0.0** | `61 / 85` | **8 / 7** | 8.82 | 28.97 | 4.92 | **2.77** (PASS) | **3.84** (PASS) | **1.69** (PASS) | `[50.6, 274.2]` (FAIL) |
| **`decoupled_or_static`** | 2-step delay aware static nominal kinetics + proportional controller | **0.0** | `21 / 85` | **12 / 12** | 109.16 | 113.32 | 12.10 | 14.81 | 13.41 | 0.58 | `[15.0, 591.1]` (FAIL) |
| **`standalone_bypass`** | External `pump.py` bypassing `observer.py`/`controller.py` | **0.0** | `26 / 85` | **12 / 12** | 21.02 | 33.44 | 7.78 | 22.53 | 25.16 | 0.00 | `[59.7, 600.0]` (FAIL) |
| **`nop`** | Untouched starter workspace | **0.0** | `26 / 85` | **12 / 12** | 21.02 | 33.44 | 7.78 | 22.53 | 25.16 | 0.00 | `[59.7, 600.0]` (FAIL) |

- **`r0_winner` defeat breakdown**: Fails `10/12` regimes on local continuous ceilings (`7/12` on `>= 2` axes: `R00, R02, R03, R06, R09, R10, R11`), fails 4/6 pooled SLAs (`plasma_rmse`, `basal60_rmse`, `suspend120_pinball`, `magni_risk`), and breaches `< 70 mg/dL` in `10/12` regimes down to `27.2 mg/dL`.
- **`strong_competent_baseline` defeat breakdown**: Passes pooled `magni_risk` (`2.77`), `hbgi` (`3.84`), and `dose_slew` (`1.69`), yet fails `8/12` regimes on continuous local ceilings (`7/12` on `>= 2` axes: `R03, R04, R05, R06, R07, R10, R11`, plus `R00`), fails pooled `plasma_rmse`, `basal60_rmse`, and `suspend120_pinball`, and breaches `< 70 mg/dL` in 5 regimes down to `50.6 mg/dL`.

## 7. Reproduction & Cleanup

Build with `docker build --network none -t bmebench-a-bme-143-iclr-bw-glyco-physiology-first-cau:r1 environment`, run `./run.sh oracle SEED` and `./run.sh CONTROL` from the private authoring folder, run `python3 audit.py` to refresh `PUBLIC-HANDOFF.md`, and remove the temporary Docker image with `docker rmi -f bmebench-a-bme-143-iclr-bw-glyco-physiology-first-cau:r1 || true`.

---

## 8. Role A Repair Pass (Post-Role B Blind Verification)

All public files (`environment/**`, `instruction.md`, `task.toml`) and Role B's frozen hidden verifier (`tests/**`) were kept **100% byte-for-byte unchanged** (`8/8` exact SHA-256 match against `PUBLIC-HANDOFF.md`, zero anonymity/provenance leaks, `4/4` Role B wrong controls including `ctrl4_strong_baseline` untouched). Only the reference oracle (`solution/observer.inc` and `solution/controller.inc`) was repaired to resolve both Role B defects cleanly from first principles:

### Root Causes & Fixes
1. **`ORACLE_BIAS_LOCKUP_ON_POSITIVE_GRADUAL_OFFSET_AND_GLITCH` (`solution/observer.inc`, `_filter_r1`)**:
   - **Symmetric gradual ramp recovery (`b_st == 1 -> 2`)**: Removed the negative-only guard (`m[12] < -10.0`) so BOTH positive and negative sustained offsets (`abs(m[12]) > 10.0`) enter gradual ramp recovery whenever the innovation moves back toward zero (`m[12] * raw_res < -2.5 * abs(m[12])`), with magnitude-scaled ramp variance (`max(5.2, 0.16 * abs(cm[12]))^2`) and a sign-flip guard preventing bias polarity inversion during active plateaus or ramps.
   - **Glitch branch during active offsets/ramps**: Added a single-sample glitch emission branch (`r_extra = 28.0^2`, `p_gl = 0.005`, gated by `abs(raw_res) >= 8.5`) to `b_st == 1` (`sm == 3`) and `b_st == 2` (`sm == 2`), and bumped the child buffer `cap = max(32, 24 * n_comp)` so sporadic glitches during an active offset never corrupt or collapse the offset state.
   - **Contract-aligned aging/expiry hazard**: Increased `b_st == 1 -> 0/2` transition hazards past `age_b >= 14`, added an aging penalty for `18 <= age_b <= 20`, prohibited `b_st == 1` persistence past `age_b > 20`, and bounded `b_st == 2` ramp duration (`ramp_age < 4`, resetting `b_start = tick` upon entering `b_st = 2`).
2. **`ORACLE_DOSE_SLEW_HEADROOM_BELOW_15PCT` (`solution/controller.inc`, `_infuse_r1_mpc`)**:
   - Strengthened slew regularization (`smooth = 740.0 * (1.0 - 0.62 * drive)`, `max_fall = 1.85`, `max_rise = 2.05 + 2.35 * drive`), bringing pooled `dose_slew` from `1.976` (`+14.07%`) down to `1.783` (`+22.49%`) and worst-regime `dose_slew` to `2.078` (`+24.44%`).

### Docker Verification on Role B Hidden Verifier (`tests/test.sh`) & Unseen Seeds
Verified inside Docker (`bmebench-a-bme-143-iclr-bw-glyco-physiology-first-cau:dev`, `--rm --network none --memory 3g --memory-swap 3g --cpus 2`, temporary image removed after verification):
- **2× Consecutive Runs**: `reward = 1.0 / 1.0`, **`109/109` passed**, **bit-identical float64 metrics across both runs**, `0` safety violations, `0` bound violations, `12/12` replay matches, elapsed `42.46 s / 48.24 s` (`12.4×` timeout headroom vs `600 s`), combined peak RSS `442.5 / 443.4 MiB` (`14.4%` of `3072 MiB`).

| Metric | Limit | Before Repair | After Repair | Headroom |
|---|---:|---:|---:|---:|
| Pooled `plasma_rmse` | `<= 5.85` | `6.299` (FAIL) | **`4.1871`** | **`+28.43%`** |
| Pooled `basal60_rmse` | `<= 23.80` | `16.752` | **`15.8977`** | **`+33.20%`** |
| Pooled `suspend120_pinball` | `<= 3.75` | `2.979` | **`2.8768`** | **`+23.29%`** |
| Pooled `glucose_risk` | `<= 3.05` | `2.085` | **`2.0653`** | **`+32.29%`** |
| Pooled `hbgi` | `<= 4.65` | `3.215` | **`3.2429`** | **`+30.26%`** |
| Pooled `dose_slew` | `<= 2.30` | `1.976` (`+14.07%`) | **`1.7827`** | **`+22.49%`** |
| Worst-regime `plasma_rmse` (`compound_adversarial`) | `<= 8.80` | `13.19` (FAIL) | **`5.4260`** | **`+38.34%`** |
| Worst-regime `basal60_rmse` (`compound_adversarial`) | `<= 27.80` | `23.66` | **`19.4699`** | **`+29.96%`** |
| Worst-regime `suspend120_pinball` (`oscillating_sensitivity_basal`) | `<= 4.45` | `4.26` | **`3.6591`** | **`+17.77%`** |
| Worst-regime `glucose_risk` (`compound_adversarial`) | `<= 3.65` | `2.94` | **`2.5467`** | **`+30.23%`** |
| Worst-regime `hbgi` (`acute_resistance`) | `<= 6.30` | `4.02` | **`4.0992`** | **`+34.93%`** |
| Worst-regime `dose_slew` (`large_resistant_adult`) | `<= 2.75` | `2.27` | **`2.0779`** | **`+24.44%`** |
| `sustained_sensor_offsets` `plasma_rmse` | `<= 8.80` | `10.85` (FAIL) | **`3.99`** | **`+54.66%`** |
| Safety `B` range | `[70.0, 340.0]` | `[59.61, 306.8]` (34 viol) | **`[75.24, 268.70]` (0 viol)** | `+7.48% / +20.97%` |

- **Independent Fresh Unseen-Seed Stress Test (seed `20261230`, 48 episodes × 288 ticks)**:
  - `pos_gradual` (16 eps): `G_rmse = 3.60` (max ep `5.36`), `Slew = 1.51`, `B = [96.6, 223.0]`, `0` violations.
  - `neg_gradual` (16 eps): `G_rmse = 5.13` (max ep `11.00`), `Slew = 1.60`, `B = [103.1, 236.3]`, `0` violations.
  - `glitch_during_offset` (16 eps): `G_rmse = 4.33` (max ep `7.27`), `Slew = 1.62`, `B = [104.8, 229.7]`, `0` violations.
