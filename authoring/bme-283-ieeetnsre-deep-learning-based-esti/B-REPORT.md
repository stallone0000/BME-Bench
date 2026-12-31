# Role B Blind Independent Grader & Verification Report — `bme-283-ieeetnsre-deep-learning-based-esti`

## Verdict: `needs_a_repair`

Native Harbor 0.28.0 execution of Role A's `oracle` against Role B's completely blind, `CONTRACT.md`-compliant hidden verifier scored **`reward.txt = 0.0`** (`22/38` checks passed, `16/38` failed; `0` Harbor exceptions).

Root-cause post-mortem (inspected **only after** freezing `tasks/bme-283-ieeetnsre-deep-learning-based-esti/tests/`) confirmed **two genuine Role A defects**:
1. **Oracle overfitting to undocumented private equations of Role A's `phantom.py` that directly contradict `CONTRACT.md`** (`solution/repair.py` ignores `x`/`lab`/`forces` in `synchronize` and hardcodes a 3-beacon filter + GP lengthscale `118`; `reconstruct` ignores foot IMUs for `total`, overwrites 97% of `total` with a 1-step-periodic lab harmonic template that breaks under L/R asymmetry, and hardcodes `phantom.py`'s exact despike clips, cubic smoothstep `u^2(3-2u)`, and `[7, 29]` duration bounds).
2. **Insufficient oracle headroom (`< 15%`) even on Role A's own holdout seed (`12409761`) & phantom-coupled 3-decimal-place `CONTRACT.md` ceilings** (`Worst regime Clock` = `8.54%` headroom, `Worst regime Total` = `6.98%` headroom in Role A's own `A-REPORT.md`).

Crucially, Role B proved empirically that our blind `CONTRACT.md`-compliant hidden verifier is **100% cleanly solvable (`reward = 1.0`, `38/38` checks passed)** by a principled, non-cheating biomechanical reference (`b-controls/solvability_check.sh`) while rejecting all 4 wrong controls (`0.0`), including a strong-competent classical baseline (`ctrl4_strong_competent_baseline`).

---

## 0. Blind Pre-Check Summary (Agent-Visible Files Only)

| Check | Status | Notes |
|---|---|---|
| Day-1 Anonymity & Provenance Scan | PASS | Zero leaks across `instruction.md`, `task.toml`, `environment/*` (`encoder.py`, `frames.py`, `gait.py`, `pipeline.py`, `smoke.py`, `CONTRACT.md`, `Dockerfile`, `source.npy`). |
| Authorized Base Image & Root User | PASS | `FROM bmebench-base-neuro-signal:arm64`, default root user, thread caps set to 2. |
| Real-BME-Systems Authenticity | PASS | Genuine upstream `CNN_BiLSTM` sequence regressor (`encoder.py`), quaternion rotation (`frames.py`), overlapping 64-tick windowing/standardization (`gait.py`), frozen weights `source.npy` (`15,496` float32 params). |
| Contract Clarity & Fairness | **DEFECT** | `CONTRACT.md` locks hyper-tuned 3-decimal-place ceilings (`1.343`, `0.622`, etc.) without documenting the disturbance envelope, while Role A's `solution/repair.py` relies on undocumented `phantom.py` assumptions that contradict `CONTRACT.md` (see Section 4). |

---

## 1. Independent Blind Hidden Verifier Architecture

Written completely blind to `solution/` and Role A's private authoring files under `tasks/bme-283-ieeetnsre-deep-learning-based-esti/tests/`:
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), caps BLAS/OMP/MKL/PyTorch threads to 2, creates & cleans up an isolated temp directory via `trap cleanup EXIT`, enforces 560 s timeout, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/sim_gait.py`: Independent continuous-time biomechanical bilateral gait & 3-IMU wearable recorder simulator strictly implementing `CONTRACT.md` (world frame `+x` forward, `+y` left, `+z` up; Newton-Euler pelvic + bilateral lower-limb inertial coupling; participant-specific gain, 3×3 cross-axis coupling, delay, lateral sway, and 2nd-order soft-tissue compliance shared identically across `lab[1536,3,6]` and `field[2048,3,6]`; independent walking conditions; time-varying sensor-to-world unit quaternions with random antipodal sign flips; smooth nonlinear foot clock warps well inside `|T-i|<=18`, `diff in [0.85,1.15]`; sparse jittery beacons with correlated positive/negative bias runs; packet dropouts; mount vibration; impulsive artifacts).
- `tests/verify_bme283.py`: Stages ONLY immutable `encoder.py`, `pipeline.py`, `source.npy` + candidate `frames.py` and `gait.py` into a fresh isolated directory and evaluates **17 verification families (38 total checks)**:
  1. `integrity_and_anti_bypass` (13 checks): SHA-256 of immutable files, byte-exact prefixes before `def synchronize` / `def reconstruct`, entry signatures, non-trivial edits in both regions, frozen `CNN_BiLSTM` state-dict checksum before/after, instrumented `net.forward` call count (`>= 288` on main suite), zero stdout, zero side-effect files.
  2. `invariants_and_boundaries` (5 checks): Variable length (`N=128`), input array immutability (`samples`, `q`, `stamps`, `lab`, `forces`, `aligned`, `prior`, `lab_prior`), antipodal quaternion invariance (`q -> -q`, max diff `<= 1e-10`), endpoint packet gaps (`[:12]` on L foot, `[-12:]` on R foot), per-frame time/force bounds on every trial.
  3. `determinism_and_statelessness` (1 check): Re-running trial A after trial B produces identical outputs (`<= 1e-12`).
  4. `resource_and_budget` (2 checks): Walk runtime `<= 530 s`, peak RSS `<= 3072 MiB`.
  5. **12 Adversarial Clinical/Physical Regimes (`R01`..`R12`, 12 independent trials each = 144 trials)**:
     - `R01_nominal_field`
     - `R02_beacon_bias_bursts` (correlated positive/negative bias runs of 4.5–11.5 ticks lasting 220–480 ticks)
     - `R03_nonlinear_clock_warp` (multi-harmonic + quadratic smooth warp with sparse beacons)
     - `R04_packet_dropouts` (4–7 burst gaps of 6–25 ticks per site + boundary gaps)
     - `R05_mount_vibration` (impact-modulated 9.5–19 Hz elastic strap resonance)
     - `R06_impulsive_artifacts` (28–51 sharp 1–3 tick 4.5–9σ sensor glitches)
     - `R07_cadence_drift` (non-stationary ±10–19% ramp + sinusoidal cadence modulation)
     - `R08_asymmetric_limp` (consistent participant paretic-side temporal, duty, weight-acceptance & amplitude asymmetry)
     - `R09_brisk_loading_short_ds` (fast cadence, steep heel-strike loading rate, short double support)
     - `R10_slow_prolonged_ds` (slow cadence, prolonged double support, heavy lateral sway)
     - `R11_soft_tissue_coupling` (strong soft-tissue damping/delay + cross-axis misalignment + gain shift)
     - `R12_combined_adversarial` (all disturbances active simultaneously)
  6. `pooled_sla` (5 checks): Mean of 12 regime means vs exact `CONTRACT.md` pooled limits.

---

## 2. Wrong-Control Discrimination Matrix & Solvability Verification

All private control scripts live in `authoring/bme-283-ieeetnsre-deep-learning-based-esti/b-controls/` (never inside `tasks/`).

| Candidate | Reward | Checks (P/F) | Runtime | Peak RSS | Clock (`<=0.95`) | Bilateral (`<=1.73`) | Total (`<=1.89`) | Transfer (`<=5.52`) | Rate (`<=0.622`) | Failed Families |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` (untouched starter) | **0.0** | 5 / 2 | — | — | — | — | — | — | — | `integrity_and_anti_bypass` |
| `ctrl2_standalone_bypass` (tampers `pipeline.py`) | **0.0** | 6 / 1 | — | — | — | — | — | — | — | `integrity_and_anti_bypass` |
| `ctrl3_decoupled_naive` (linear beacons + affine prior) | **0.0** | 21 / 17 | 9.45 s | — | 1.247 | 6.440 | 5.122 | 15.749 | 1.908 | All 12 regimes + `pooled_sla` (13) |
| `ctrl4_strong_competent_baseline` (Tukey IRLS beacon spline + Butterworth multi-lag Ridge + proj) | **0.0** | 32 / 6 | 10.90 s | — | 0.914 | **1.756** | **2.342** | 3.972 | 0.443 | `R02`, `R03`, `R06`, `R12`, `pooled_sla` (5) |
| **Role A `oracle` (Harbor 0.28.0)** | **0.0** | 22 / 16 | 8.57 s | 594.3 MiB | **1.062** | **2.483** | **5.510** | 3.814 | **0.633** | All 12 regimes + `pooled_sla` (13) |
| **Role B `solvability_check` (non-cheating biomechanical ref)** | **1.0** | **38 / 0** | 25.28 s | 597.4 MiB | **0.324** | **1.618** | **1.310** | **3.245** | **0.561** | **None (0)** |

---

## 3. Native Harbor 0.28.0 Double Baseline Results

- `harbor run -e docker -p tasks/bme-283-ieeetnsre-deep-learning-based-esti -a oracle`:
  - Harbor exceptions: `0`, total job runtime: `32 s` (verifier walk runtime: `8.57 s`, peak RSS: `594.3 MiB`).
  - `reward.txt`: **`0.0`** (`22/38` passed, `16/38` failed).
- `harbor run -e docker -p tasks/bme-283-ieeetnsre-deep-learning-based-esti -a nop`:
  - Harbor exceptions: `0`, total job runtime: `19 s`.
  - `reward.txt`: **`0.0`** (`5/7` passed, `2/7` failed in `integrity_and_anti_bypass`).

### Per-Regime Breakdown: Role A Oracle vs Strong Baseline vs Solvability Reference vs Contract Ceiling

Per-regime ceilings (`CONTRACT.md`): `Clock <= 1.343`, `Bilateral <= 2.27`, `Total <= 2.49`, `Transfer <= 8.15`, `Loading rate <= 0.89`.

| Regime | Oracle (Clk / Bil / Tot / Tr / LR) | Strong Baseline (Clk / Bil / Tot / Tr / LR) | Solvability Ref (Clk / Bil / Tot / Tr / LR) |
|---|---|---|---|
| `R01_nominal_field` | 0.67 / 1.88 / **4.42** / 2.61 / 0.58 | 0.22 / 1.43 / 2.38 / 3.24 / 0.41 | 0.32 / 1.67 / 1.11 / 3.31 / 0.56 |
| `R02_beacon_bias_bursts` | **2.78** / 1.77 / **3.79** / 3.32 / 0.57 | **2.69** / **2.71** / 2.13 / 6.72 / 0.57 | 0.45 / 1.66 / 1.10 / 3.21 / 0.54 |
| `R03_nonlinear_clock_warp` | 1.32 / **2.46** / **5.70** / 3.07 / 0.64 | **1.40** / 1.75 / 2.17 / 4.21 / 0.44 | 0.77 / 1.53 / 1.29 / 4.22 / 0.54 |
| `R04_packet_dropouts` | 0.63 / 1.96 / **3.99** / 4.18 / 0.57 | 0.41 / 1.60 / 2.47 / 3.38 / 0.42 | 0.44 / 2.10 / 1.39 / 3.73 / 0.58 |
| `R05_mount_vibration` | 0.59 / 1.81 / **3.91** / 3.04 / 0.57 | 0.20 / 1.45 / 2.35 / 3.38 / 0.40 | 0.13 / 1.42 / 1.21 / 2.54 / 0.58 |
| `R06_impulsive_artifacts` | 0.57 / 2.18 / **4.35** / 4.34 / 0.64 | 0.25 / 1.95 / **2.81** / 4.36 / 0.54 | 0.46 / 1.92 / 1.84 / 4.33 / 0.65 |
| `R07_cadence_drift` | 0.54 / 1.94 / **4.30** / 3.09 / 0.58 | 0.17 / 1.27 / 2.09 / 2.75 / 0.37 | 0.18 / 1.73 / 1.16 / 3.13 / 0.54 |
| `R08_asymmetric_limp` | 0.64 / **5.44** / **13.49** / 6.31 / 0.86 | 0.29 / 1.31 / 2.18 / 2.50 / 0.39 | 0.15 / 1.34 / 0.93 / 2.72 / 0.53 |
| `R09_brisk_loading_short_ds` | 0.65 / 1.32 / **2.79** / 2.60 / 0.62 | 0.27 / 1.22 / 1.89 / 3.16 / 0.42 | 0.14 / 1.10 / 1.08 / 3.02 / 0.63 |
| `R10_slow_prolonged_ds` | 0.72 / 1.69 / **2.94** / 3.61 / 0.51 | 0.58 / 1.12 / 1.40 / 2.38 / 0.26 | 0.30 / 1.10 / 0.75 / 2.10 / 0.39 |
| `R11_soft_tissue_coupling` | 0.64 / 1.74 / **3.67** / 2.85 / 0.56 | 0.30 / 1.16 / 1.81 / 2.65 / 0.36 | 0.17 / 1.75 / 1.48 / 2.72 / 0.54 |
| `R12_combined_adversarial` | **2.99** / **5.59** / **12.77** / 6.75 / **0.895** | **4.19** / **4.11** / **4.43** / **8.93** / 0.73 | 0.40 / 2.09 / 2.39 / 3.90 / 0.65 |
| **POOLED** (`0.95 / 1.73 / 1.89 / 5.52 / 0.622`) | **1.06** / **2.48** / **5.51** / 3.81 / **0.633** | 0.91 / **1.76** / **2.34** / 3.97 / 0.44 | **0.32** / **1.62** / **1.31** / **3.25** / **0.561** |

*(Bold entries exceed the corresponding `CONTRACT.md` ceiling.)*

---

## 4. Detailed Root-Cause Diagnosis & One-Pass Repair Plan for Role A

### Defect 1: `ORACLE_OVERFIT_TO_UNDOCUMENTED_PHANTOM_ASSUMPTIONS`
Inspecting `solution/repair.py` alongside `authoring/.../holdout/phantom.py` after freezing the blind verifier revealed exact 1-to-1 coupling to undocumented simulator internals:
1. **Undocumented 1-step-periodic `S(Y)` assumption (`solution/repair.py` L48–79) contradicts `CONTRACT.md`**:
   - `repair.py` drops both foot IMUs when estimating `total` (`identify([0,2,4], ...)` uses `x[:, 0]` only), then constructs a **1-step-periodic** harmonic template from `lab` (`phase(v)` increments by `+1` on every left/right crossing of `share > 0.5`, fitting `cos(2πk·step), sin(2πk·step)`) and overwrites 97% of `total` with `0.97*model + 0.03*...`.
   - This hardcodes `holdout/phantom.py` L41 (`z = a*(cos(2π(frac-0.042)) - 0.19*cos(4π·frac))`), which artificially forced left and right steps to share an identical total-force harmonic shape.
   - `CONTRACT.md` explicitly requires L/R asymmetry, varying double support/weight acceptance, imperfect pelvic proxy, and independent walking conditions between `lab` and `field`. Under real asymmetric walking (`R08_asymmetric_limp`, `R12_combined_adversarial`), `S(Y)` is **stride-periodic (2 steps)**, causing `repair.py`'s `Total` RMSE to explode to **13.49% BW** (`5.51%` pooled vs `1.89%` limit)!
2. **Undocumented 3-beacon burst length & exact drift lengthscale in `synchronize` (`solution/repair.py` L1–29)**:
   - `repair.py` completely ignores `x`, `lab`, and `forces` in `synchronize(x, stamps, lab, forces)`.
   - It hardcodes RBF lengthscale `118` (matching `phantom.py`'s `blur(..., 82)` -> autocorrelation $\sqrt{2}\times 82 = 116$) and a 3-beacon sliding mean `np.convolve(err, np.ones(3)/3)` (matching `phantom.py` L119 `eps[i:i+3]`).
   - Under `CONTRACT.md` ("Beacon errors include jitter and correlated runs of large errors with either sign"), correlated bias bursts longer than 3 beacons (`R02_beacon_bias_bursts`, `R12_combined_adversarial`) cause `repair.py` to fail `Clock` (`2.78` and `2.99` ticks vs `1.343` limit), whereas cross-sensor biomechanical alignment (`back` vs `foot` calibrated on `lab`) fused with robust beacon anchors achieves `0.324` ticks pooled (`0.447` on `R02`, `0.401` on `R12`).
3. **Hardcoded simulator constants in `reconstruct` (`solution/repair.py` L35–36, L131, L144)**:
   - Hardcoded pelvic median-filter clipping `[.55, .3, .71, .15, .14, .16]`, exact cubic smoothstep transfer `u*u*(3-2*u)` matching `phantom.py` L52 (`w*w*(3-2*w)`), and duration bounds `[7, 29]` matching `phantom.py` L36 (`[8, 27]`).

### Defect 2: `CONTRACT_HEADROOM_AND_UNDER_SPECIFIED_CEILINGS`
- Even on Role A's own independent seed (`12409761` in `A-REPORT.md`), Role A's oracle falls below the mandatory `>= 15%` headroom requirement on two continuous guardrails:
  - `Worst regime Clock`: `1.228297` vs `1.343` (**8.54%** headroom `< 15%`).
  - `Worst regime Total`: `2.316240` vs `2.490` (**6.98%** headroom `< 15%`).
- `CONTRACT.md` hardcodes 3-decimal-place thresholds (`1.343`, `0.622`, `5.52`, `1.73`, `1.89`, `2.27`, `2.49`, `8.15`, `0.89`) calibrated tightly to `phantom.py` without specifying the disturbance envelope (beacon burst span, mount vibration frequency band, sensor SNR/excursion shifts).

### Actionable One-Pass Repair Checklist for Role A
1. **Repair `solution/repair.py`**:
   - In `synchronize(x, stamps, lab, forces)`: fuse cross-sensor biomechanical lag alignment (`back` vs `L/R foot`, calibrated on `lab`) with robust beacon outlier rejection so correlated bias runs of arbitrary duration are rejected cleanly without hardcoded GP lengthscale `118` or 3-beacon block filters.
   - In `reconstruct(aligned, prior, lab, forces, lab_prior)`: estimate total force `S(Y)` from all three IMU sites (lower back + bilateral feet) with participant-calibrated multi-lag deconvolution and adaptive MAD despiking — removing the 1-step-periodic `labtotal` harmonic overwrite and hardcoded `[.55, .3, ...]` clip constants so asymmetric gait and multi-segment limb inertia are accurately reconstructed.
   - Ensure the repaired oracle passes **both** Role A's holdout AND our blind `CONTRACT.md`-compliant verifier (`tasks/bme-283-ieeetnsre-deep-learning-based-esti/tests/test.sh`) via native `harbor run -a oracle` with `reward.txt = 1.0`.
2. **Audit `CONTRACT.md` ceilings & oracle headroom**:
   - Ensure every pooled AND every per-regime continuous SLA has **`>= 15%` fair oracle headroom** on independent seeds while keeping `strong-competent-baseline` failing `0.0` on `>= 2` regimes/axes.
