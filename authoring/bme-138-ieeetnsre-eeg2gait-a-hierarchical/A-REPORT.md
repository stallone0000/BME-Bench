# Round 2 hardening verification (`bme-138-ieeetnsre-eeg2gait-a-hierarchical`)

## 1. Round 1 post-mortem and root-cause hardening

The archived Round 1 version (`easy-pool/bme-138-ieeetnsre-eeg2gait-a-hierarchical__round-1`) was solved (`1.0`) by `gpt-6.2-sol medium` on attempt 1 in 854.76 s (71 turns, 48 command executions, trial `bme-sol-bme-138-ieeetnsre-eeg2ga-r1-a1-1798590287/bme-138-ieeetnsre-eeg2gait-a-hie__Cmpecdx`). Forensic extraction and byte-exact reconstruction of the winning Round 1 submission (`a-controls/r1_winner/`, verified against Step 73 `ls -la`: `graph.py` = 27,158 bytes, `trajectory.py` = 9,853 bytes) exposed three decisive structural exploits that allowed a single-pass solver to win Round 1 with `30%–39%` headroom:

1. **Stage 1 was pure 2-DOF cap translation with sparse single-channel faults**: `xyz` was never needed in Stage 1 (`L + dx*Gx + dy*Gy` had only 2 spatial DOFs), and the sparse electrode faults (5–10 channels at a time) could be discarded by a quartic redescending Huber-IRLS weighting and simple 2-state variance/gain tracking without modeling spatial coupling or biphasic contact physics.
2. **Stage 2 was a noiseless 1-step-invertible minimum-phase algebraic bijection**: Round 1's `firstLayer` was strictly minimum-phase (`h0` dominant, `max|root| <= 0.785`), and `GE1`/`GE2` disabled `LayerNorm`, `ELU`, residual skips, and biases (`gcn_norm=False`, `gcn_last_act='relu'`, `residual=False`, zero bias). Consequently, `r1_winner` inverted `SensorGraph.encode` exactly one row at a time (`ang_mae = 0.0000°` on clean tokens) without any temporal state-space or lag-buffer stabilization.
3. **Unstressed 2nd-order safety and slack canyons**: Round 1 checked only 2nd-order bounds (`v`, `acc`) without angular jerk or strict knee non-hyperextension (`r1_winner` reached `max_jerk = 2.5 × 10^6 °/s³`), and uniform per-regime ceilings left `30%–39%` pooled headroom.

Round 2 preserves 100% real-BME-systems authenticity and pinned upstream grounding (`https://github.com/nghanwei/eeg2gait` @ `f07fce0550c4f69e18fd0138fac91e6a89a00372`, regenerated directly via `vendor.py`) while keeping exact method signatures (`SensorGraph.restore`, `Trajectory.decode`) so `r1_winner` runs cleanly without crashing and fails substantively (`reward = 0.0`, `18/108` passed). Round 2 combines **four coupled structural killers**:

1. **Coupled 3-DOF rigid-scalp cap motion `(dx, dy, theta)` putting `xyz` on the critical path**: Every electrode's local horizontal shift is `dx_c = dx - theta * y_c`, `dy_c = dy + theta * x_c` (with smooth sway plus coupled abrupt 3-DOF slip-and-twist jumps up to `|Δd| <= 3.2 mm`, `|Δtheta| <= 0.055 rad`, and asymmetric scalp-sector dropouts inducing `d`–`theta` geometric collinearity). Ignoring `theta` (`strong_2dof_cap_baseline`) fails 5 hidden regimes + `pooled_disp`.
2. **Widespread multi-physics contact & front-end faults (cannot be discarded by Huber-IRLS)**:
   - Adjacent-electrode resistive conductive sweat/gel bridging (`||xyz[c1] - xyz[c2]|| < 30 mm`) on up to `7–16` disjoint pairs (`14–32` electrodes, up to `54%` of the cap, `beta ∈ [0.22, 0.48]`), conserving pair sums `y1 + y2 = s1 + s2` while smearing local gradients without variance inflation.
   - Biphasic AC-coupled polarization pops & spatially contiguous `3–5` channel ribbon-tug bursts (`A*(exp(-dt/tau_1) - rho*exp(-dt/tau_2))`, `|A| <= 42 µV`, `tau_1 ∈ [0.05, 0.16] s`, `tau_2 ∈ [0.45, 1.50] s`, `rho ∈ [0.15, 0.45]`).
   - Multi-level & smoothly drifting high-impedance degradation across `18–26` concurrent channels (`g ∈ [0.12, 0.65]`, `m ∈ [1.35, 3.35]`).
   - Front-end amplifier ADC rail clipping at `±65.0 µV` (hard saturation, not `NaN`).
3. **Non-minimum-phase peaked-latency causal `firstLayer` + authentic upstream `LayerNorm` + `ELU` + `GE2` residual + calibrated non-zero biases**: All 12 causal FIR kernels peak at lags 1–2 (`max|root| ∈ [1.18, 2.03]`, `min|H(0..6 Hz)| >= 0.75`), activating upstream `gcn_norm=True`, `gcn_last_act='elu'`, and `GE2` `residual=True` directly from `upstream-repo/models/GaitGraph_model.py`. Any 1-step-at-a-time causal inverter (`naive_1step_stage2`) diverges exponentially within ~20 samples even on noiseless `float32` tokens (`ang = 4.43°`, `vel = 905 °/s`).
4. **3rd-order biomechanical safety bounds & tiered dual-lock Pareto ceilings**: Enforces strict knee non-hyperextension (`[0.0°, 76.0°]`), tighter hip/ankle ROM, `|v| <= 620 °/s`, `|acc| <= 9800 °/s²`, and `|jerk| <= 240,000 °/s³` at every sample, alongside 6 competing tight pooled ceilings (`16.2%–21.5%` oracle headroom across all 3 suites) and three transparent per-regime stress tiers (8 single-mechanism regimes, 3 paired-compound regimes, 1 full compound-stress regime — eliminating slack canyons on `R01`–`R11`).

## 2. Reference solution and validation protocol

The Round 2 reference (`solution/restore.py`, `solution/decode.py`) is strictly causal (`max_future_leak = 0.00e+00`) and stateless (`max_repeat_diff = 0.00e+00`):

- **Stage 1 (`restore.py`)**: 19-state 3-DOF moving-cap IEKF (`[phi_L, phi_R, r_L, r_R, dx, dy, theta]` + velocities + accelerations) with `±65 µV` rail-clipping mask, unbiased nuisance profiling (`count >= 24`) plus causal AR(4) bank-dropout predictor (`count < 24`), mm-scaled 3-DOF slip-and-twist GLRT with consistent Huber-ratio & majority-channel verification, sum-conserving `< 30 mm` sweat-bridge vs. independent-gain likelihood GLRT (`C_hat`), continuous scalar impedance-gain KF (`g_hat`), and state-proportional-noise 2-state biphasic RC polarization KF (`p_fast, p_slow`) with full `nuis_lev` leverage uncertainty and blink-saturation onset guard.
- **Stage 2 (`decode.py`)**: 46-state augmented lag-buffer IEKF (`[p_0..p_9, om, dr, dom]`) with BLAS-vectorized exact `LayerNorm+ELU+residual` VJP across all 10 causal lags and innovation-adaptive process covariance `Q` (Riccati-stabilizing the non-minimum-phase zero dynamics cleanly: `ang_mae = 0.0441°`, `vel_rms = 1.587 °/s` on clean tokens), coupled with a 6-step causal triple-integrator MPC tracker and exact discrete-time 3rd-order braking viability barrier (`max_v = 520 °/s`, `max_acc = 8200 °/s²`, `max_jerk = 198,000 °/s³`, `knee ∈ [1.73°, 73.04°]`).

Docker verification used disposable `--rm` ARM64 containers built as `bmebench-a-bme-138-ieeetnsre-eeg2gait-a-hierarchical:r2` (`sha256:3f179abe3f58de83f3aad6fe083724798470043d599770bcb2612c3597e3ea70`, deleted via `docker rmi -f` after all checks passed), `--network none`, `--cpus 2`, `--memory 3g --memory-swap 3g`, single-thread BLAS/OMP, and read-only `/tests`, `/solution`, `/controls` mounts.

Suites evaluated (`108` mandatory checks across `8` families `F1`–`F8`):
- `dev`: `ROOT_SEED = 514150` (`dev1` solo timing run + `dev2` repeat)
- `fresh` (unseen validation): `ROOT_SEED = 4219381` (`fresh1`, `fresh2`)
- `holdout` (second unseen validation): `ROOT_SEED = 773109` (`holdout1`, `holdout2`)

All repeat pairs (`dev1==dev2`, `fresh1==fresh2`, `holdout1==holdout2`) matched bit-for-bit on every metric, causality audit (`0.00e+00`), safety bound, and pass flag. Both starter and solved `smoke.py` checks passed cleanly.

## 3. Full Docker verification matrix (Oracle + 9 non-sabotaged controls)

| Run | Reward | Pass / 108 | Verifier s | Wall s | Peak MiB | Timeout multiple (`600 s`) | Key outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| `dev1` (solo) | **1.0** | **108 / 108** | **84.0** | **86** | 935.9 | **7.0×** | All 8 families pass (`16.8%–21.5%` pooled headroom) |
| `dev2` | **1.0** | **108 / 108** | 118.6 | 121 | 934.6 | 5.0× | Bit-exact match to `dev1` |
| `fresh1` | **1.0** | **108 / 108** | 110.0 | 112 | 934.9 | 5.4× | All 8 families pass (`16.2%–18.8%` pooled headroom) |
| `fresh2` | **1.0** | **108 / 108** | 114.1 | 116 | 934.7 | 5.2× | Bit-exact match to `fresh1` |
| `holdout1` | **1.0** | **108 / 108** | 115.4 | 117 | 934.6 | 5.1× | All 8 families pass (`16.7%–20.2%` pooled headroom) |
| `holdout2` | **1.0** | **108 / 108** | 105.0 | 108 | 934.8 | 5.6× | Bit-exact match to `holdout1` |
| `r1_winner1` | **0.0** | 18 / 108 | 168.9 | 171 | 945.5 | 3.5× | **Round 1 winner killed** (runs cleanly; fails all 12 regimes + safety + clean probe: `disp=0.855, field=0.322, ang=5.38°, vel=161.6 °/s`) |
| `strong_competent_baseline1` | **0.0** | 99 / 108 | 90.7 | 93 | 934.5 | 6.5× | **Fails 4 hidden regimes (`R03, R04, R05, R12`) + `pooled_field` & `pooled_w1s`** despite full 3-DOF IEKF/GLRT + rail mask + AR(4) + full Oracle Stage 2 |
| `strong_2dof_cap_baseline1` | **0.0** | 102 / 108 | 85.7 | 88 | 935.0 | 6.8× | **Fails 5 hidden regimes (`R02, R07, R09, R10, R12`) + `pooled_disp`** (`disp=0.5229 > 0.435`) from omitting only `theta` twist |
| `naive_1step_stage21` | **0.0** | 40 / 108 | 228.3 | 230 | 934.0 | 2.6× | **Fails all 12 regimes + clean probe** (`ang=4.43°, vel=905.5 °/s`) from 1-step NMP inversion instability |
| `no_3rd_order_safety1` | **0.0** | 93 / 108 | 89.5 | 92 | 934.7 | 6.5× | **Fails all 12 regime safety checks + probe/edge safety** (`15` safety violations; exceeds `|jerk| <= 240,000 °/s³`) |
| `decoupled_or_static1` | **0.0** | 30 / 108 | 84.3 | 86 | 922.4 | 7.0× | Fails all 12 regimes (`disp=1.065, field=3.614, ang=9.72°`) |
| `ignore_graph1` | **0.0** | 55 / 108 | 101.2 | 103 | 934.2 | 5.8× | Fails all 12 regimes + clean probe (`ang=7.89°, vel=104.4 °/s`) |
| `standalone_bypass1` | **0.0** | 29 / 108 | 8.1 | 9 | 922.0 | 66.7× | Executes `standalone.py` cleanly; fails verifier because shipped modules are untouched |
| `nop1` | **0.0** | 29 / 108 | 6.0 | 7 | 924.8 | 85.7× | Unmodified workspace fails all 12 regimes + clean probe |

## 4. Oracle Pareto headroom across all 3 suites (Zero slack canyons on binding axes)

### Pooled 12-regime means (all 6 axes strictly in `16.2%–21.5%` headroom across `dev`, `fresh`, `holdout`)

| Axis | Ceiling | `dev` (`headroom`) | `fresh` (`headroom`) | `holdout` (`headroom`) | `strong_competent` | `strong_2dof` | `r1_winner` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `disp` (`mm`) | `0.435` | `0.3598` (**17.3%**) | `0.3532` (**18.8%**) | `0.3470` (**20.2%**) | `0.4088` | **`0.5229` FAIL** | **`0.8552` FAIL** |
| `field` (`µV`) | `0.148` | `0.1231` (**16.8%**) | `0.1238` (**16.3%**) | `0.1233` (**16.7%**) | **`0.1491` FAIL** | `0.1413` | **`0.3223` FAIL** |
| `ang` (`°`) | `0.492` | `0.4004` (**18.6%**) | `0.4063` (**17.4%**) | `0.4040` (**17.9%**) | `0.4674` | `0.4538` | **`5.3804` FAIL** |
| `vel` (`°/s`) | `15.40` | `12.42` (**19.4%**) | `12.70` (**17.5%**) | `12.54` (**18.6%**) | `13.78` | `13.24` | **`161.64` FAIL** |
| `wf` | `6.12` | `4.993` (**18.4%**) | `5.075` (**17.1%**) | `5.036` (**17.7%**) | `5.618` | `5.415` | **`72.630` FAIL** |
| `w1s` (`°`) | `1.14` | `0.8950` (**21.5%**) | `0.9548` (**16.2%**) | `0.9146` (**19.8%**) | **`1.1640` FAIL** | `1.0285` | **`10.0164` FAIL** |

### Per-regime tier worst-case Oracle headroom (`min` headroom across 3 suites)

| Tier | `disp` | `field` | `ang` | `vel` | `wf` | `w1s` |
|---|---|---|---|---|---|---|
| Single-mechanism (`R01–R08`) | `0.384 / 0.465` (**17.4%**) | `0.131 / 0.160` (**18.1%**) | `0.427 / 0.518` (**17.5%**) | `13.66 / 16.60` (**17.7%**) | `5.30 / 6.42` (**17.5%**) | `1.11 / 1.38` (**19.7%**) |
| Paired-compound (`R09–R11`) | `0.429 / 0.518` (**17.2%**) | `0.158 / 0.186` (**15.1%**) | `0.503 / 0.600` (**16.2%**) | `16.03 / 19.00` (**15.6%**) | `6.03 / 7.25` (**16.8%**) | `1.33 / 1.64` (**18.7%**) |
| Full compound (`R12`) | `0.544 / 0.655` (**16.9%**) | `0.194 / 0.232` (**16.3%**) | `0.571 / 0.692` (**17.4%**) | `16.98 / 20.60` (**17.6%**) | `6.92 / 8.30` (**16.7%**) | `1.95 / 2.35` (**17.0%**) |

### Exact failure breakdown of `strong_competent_baseline` (4 hidden regimes + 2 pooled axes = 9 failures)

- `F5_3dof_cap_and_sweat_bridging` | `R03_sweat_bridging_field`: `0.1688 > 0.1600`, `R03_sweat_bridging_ang`: `0.5323 > 0.5180`
- `F6_contact_faults_and_saturation` | `R04_biphasic_pops_and_ribbon_field`: `0.1649 > 0.1600`
- `F6_contact_faults_and_saturation` | `R05_multilevel_impedance_drift_field`: `0.1686 > 0.1600`
- `F8_compound_stress_and_pooled` | `R12_full_compound_stress_disp`: `0.7389 > 0.6550`, `R12_full_compound_stress_field`: `0.2423 > 0.2320`, `R12_full_compound_stress_ang`: `0.7077 > 0.6920`
- `F8_compound_stress_and_pooled` | `pooled_field`: `0.1491 > 0.1480`, `pooled_w1s`: `1.1640 > 1.1400`

### Exact failure breakdown of `strong_2dof_cap_baseline` (5 hidden regimes + 1 pooled axis = 6 failures)

- `R02_coupled_3dof_slips_disp`: `0.7318 > 0.4650`
- `R07_sector_loss_plus_twist_disp`: `0.7563 > 0.4650`
- `R09_slip_plus_bridging_disp`: `0.6194 > 0.5180`
- `R10_biphasic_plus_clipping_nuis_disp`: `0.7080 > 0.5180`
- `R12_full_compound_stress_disp`: `0.7362 > 0.6550`
- `pooled_disp`: `0.5229 > 0.4350`

## 5. Fairness, Day-1 anonymity, and hygiene audit

- `environment/CONTRACT.md` specifies 100% of every equation, fault envelope, 3-DOF displacement relation, `< 30 mm` sweat-bridge mixing law, biphasic RC and multi-level impedance contact laws, `±65.0 µV` ADC saturation rail, non-minimum-phase `LayerNorm+ELU+residual` fixed graph architecture, 3rd-order biomechanical safety bounds, and all pooled + three-tier per-regime ceilings verbatim (`100% WHAT`, `0% HOW`).
- `environment/graph.py == tests/ref_graph.py` and `environment/trajectory.py == tests/ref_trajectory.py` verified byte-for-byte.
- Full UTF-8 regex & AST audit over all 16 files in `tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/` passed with zero paper/author/venue/DOI/repo/URL/username/hostname/mirror disclosures, zero symlinks, and zero bytecode.
- `PUBLIC-HANDOFF.md` regenerated with exact Round 2 SHA-256 hashes; temporary image `bmebench-a-bme-138-ieeetnsre-eeg2gait-a-hierarchical:r2` deleted and verified absent.
