# Role B Blind Independent Grader & Verification Report — `bme-283-ieeetnsre-deep-learning-based-esti`

## Verdict: `ready_for_c`

Native Harbor 0.28.0 verification of the repaired task against Role B's freshly rebuilt, completely blind hidden verifier (`seed_base = 739151`, non-integer clock-warp spectra, varied beacon bias episode shapes, varied stance loading hump centers, 288 walks across 12 adversarial clinical/physical regimes, 17 verification families, 41 checks) confirms:
- **Native Harbor `oracle`**: **`reward.txt = 1.0`** (`41/41` checks passed, `0` failed, `0` Harbor exceptions, `27.203 s` walk verify runtime, `46 s` total Harbor job time, `596.68 MiB` peak RSS, `576` `CNN_BiLSTM` forward calls).
- **Native Harbor `nop`**: **`reward.txt = 0.0`** (`5/7` checks passed, `2` failed in `integrity_and_anti_bypass`, `0` Harbor exceptions, `16 s` total Harbor job time).
- **Fair Oracle Headroom (`15%–24%` sweet spot)**: Every single pooled and worst-regime continuous SLA sits cleanly in **`17.12%–24.28%`** headroom (all `>= 15%`), and `verifier.timeout_sec = 600.0 s` provides **`22.1×`** headroom over the `27.203 s` oracle verify time (`>= 4×`).
- **Wrong-Control Discrimination**: **`5/5`** independent controls fail with **`reward.txt = 0.0`**, including `ctrl4_strong_competent_baseline` (fails 6 families / 4 of 5 pooled metrics) AND the archived Round 0 winning strategy (`solvability_check`, fails 11 families / 3 of 5 pooled metrics).

---

## 0. Blind Pre-Check Summary (Agent-Visible Files Only)

| Check | Status | Notes |
|---|---|---|
| Day-1 Anonymity & Provenance Scan | PASS | Zero paper title/author/venue/DOI/arXiv/GitHub URL leaks and zero local usernames/hostnames/internal paths across `instruction.md`, `task.toml`, `environment/*` (`CONTRACT.md`, `Dockerfile`, `encoder.py`, `frames.py`, `gait.py`, `pipeline.py`, `smoke.py`, `source.npy`). `source.npy` is a flat little-endian float32 `(15496,)` array without object serialization. |
| Authorized Base Image & Root User | PASS | `FROM bmebench-base-neuro-signal:arm64`, default root user, thread caps set to 2. |
| Real-BME-Systems Authenticity | PASS | Genuine upstream `CNN_BiLSTM` bilateral vGRF estimator (`encoder.py`), quaternion world-frame rotation (`frames.py`), overlapping 64-tick standardization/windowing (`gait.py`), frozen weights (`source.npy`), end-to-end execution through `pipeline.py`. |
| Contract Clarity & Fairness | PASS | `CONTRACT.md` now specifies the full physical envelope, coordinate/unit conventions, windowing/interpolation semantics, determinism/antipodal tolerances, 288-walk regime structure (`10×20 + 2×44`), and exact pooled/per-regime ceilings with zero ambiguities or undocumented tie-breaks. |

---

## 1. Independent Blind Hidden Verifier Architecture

Built strictly from `CONTRACT.md` prior to inspecting `solution/`:
- `tasks/bme-283-ieeetnsre-deep-learning-based-esti/tests/test.sh` (`chmod +x`): Harbor 0.28.0 main-container verifier entrypoint; sets `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`; creates/cleans isolated temp directory via `trap cleanup EXIT`; enforces `timeout --kill-after=15 560`; guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` on crash or timeout.
- `tasks/bme-283-ieeetnsre-deep-learning-based-esti/tests/sim_gait.py`: Fresh hidden biomechanical 3-IMU gait recorder simulator (`DEFAULT_SEED_BASE = 739151`, trial stride `31`) strictly honoring `CONTRACT.md`'s physical envelope, with:
  - Non-integer continuous clock-warp frequencies (`f1 ~ U(0.65, 1.35)`, `f2 ~ U(1.55, 2.45)`, `f3 ~ U(2.55, 3.35)`) + quadratic/cubic curvature strictly within `|T - i| <= 18` and `diff(T) in [0.85, 1.15]`;
  - Randomized beacon bias episode shapes (arch, raised cosine, monotone ramp; `1–3` episodes of `1–5 s` duration and `2–15` ticks magnitude);
  - Walk-to-walk variation in stance hump/valley centers (`c1 ~ U(0.20, 0.24)`, `c2 ~ U(0.76, 0.80)`, `cdip ~ U(0.48, 0.52)`) coupled consistently through Newton-Euler trunk + bilateral lower-limb inertial kinematics, 2nd-order soft-tissue compliance (`7–35 Hz`, `zeta in [0.4, 0.9]`), cross-axis coupling/gains (`[0.72, 1.32]`), registration offsets (`[-0.8, +2.2]` ticks), and random antipodal quaternion sign flips.
- `tasks/bme-283-ieeetnsre-deep-learning-based-esti/tests/verify_bme283.py`: Stages ONLY `encoder.py`, `pipeline.py`, `source.npy`, `frames.py`, `gait.py` into a fresh isolated directory and evaluates **17 verification families (41 checks)**:
  1. `integrity_and_anti_bypass` (14 checks): Immutable SHA-256 of `encoder.py`, `pipeline.py`, `source.npy`; byte-exact prefixes before `def synchronize` / `def reconstruct`; non-trivial edits in both regions; exact parameter signatures; frozen `CNN_BiLSTM` state-dict + `eval()` mode unchanged before/after; anti-monkeypatch identity check on all 9 instrument helper handles; `net.forward` call count `>= 576` (`2 × 288`); zero stdout; zero side-effect files.
  2. `invariants_and_boundaries` (7 checks): Short variable-length walk (`N = 128`, `M = 1536`), `pipeline.run` input immutability, antipodal quaternion invariance (`q -> -q`, max diff `<= 1e-10` on both `times` and `P`), direct `frames.synchronize` and `gait.reconstruct` input immutability & floating array return checks, endpoint packet gaps (`12` rows NaN on L/R feet and `10` rows on back), legal out-of-range clock endpoints (`T[0,0] < -2` and `T[N-1,1] > N + 1`).
  3. `determinism_and_statelessness` (1 check): Repeatability of Trial A after intervening Trials B and C (`<= 1e-12` on both `times` and `P`).
  4. **12 Adversarial Clinical/Physical Regimes (`R01`–`R12`, `10×20 + 2×44 = 288` walks)**:
     - `R01_nominal_field` (20), `R02_beacon_bias_bursts` (44), `R03_nonlinear_clock_warp` (20), `R04_packet_dropouts` (20), `R05_mount_vibration` (20), `R06_impulsive_artifacts` (20), `R07_cadence_drift` (20), `R08_asymmetric_limp` (20), `R09_brisk_loading_short_ds` (20), `R10_slow_prolonged_ds` (20), `R11_soft_tissue_coupling` (20), `R12_combined_adversarial` (44).
  5. `pooled_sla` (5 checks): Equal-weight mean of the 12 regime means vs `CONTRACT.md` pooled limits.
  6. `resource_and_budget` (2 checks): Walk runtime `<= 530 s`, peak RSS `<= 3072 MiB`.

---

## 2. Wrong-Control Discrimination Matrix

All control scripts and logs live privately under `authoring/bme-283-ieeetnsre-deep-learning-based-esti/b-controls/` (never inside `tasks/`).

| Candidate | Reward | Checks (P/F) | Walk Time | Peak RSS | Clock (`<=0.16`) | Bilateral (`<=1.34`) | Total (`<=1.61`) | Transfer (`<=3.85`) | Rate (`<=0.51`) | Failed Families |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` (untouched starter) | **0.0** | 5 / 2 | — | — | — | — | — | — | — | `integrity_and_anti_bypass` (1) |
| `ctrl2_standalone_bypass` (tampers `pipeline.py`) | **0.0** | 6 / 1 | — | — | — | — | — | — | — | `integrity_and_anti_bypass` (1) |
| `ctrl3_decoupled_naive` (linear beacons + affine prior) | **0.0** | 24 / 17 | 12.67 s | 594.5 MiB | **1.2430** | **6.5133** | **5.3560** | **15.8036** | **1.9415** | All 12 regimes + `pooled_sla` (13) |
| `ctrl4_strong_competent_baseline` (Tukey IRLS beacon spline + Butterworth multi-lag Ridge + proj) | **0.0** | 32 / 9 | 18.35 s | 595.3 MiB | **0.8767** | **1.7778** | **2.4755** | **4.0130** | 0.4485 | `R02`, `R03`, `R04`, `R06`, `R12`, `pooled_sla` (6) |
| `solvability_check` (Round 0 winning strategy: cross-sensor sync + decomposed S/share Ridge) | **0.0** | 28 / 13 | 22.86 s | 600.2 MiB | **0.4174** | **1.7167** | 1.3248 | 3.5151 | **0.5875** | 10 regimes + `pooled_sla` (11) |
| **Native Harbor `oracle`** | **1.0** | **41 / 0** | **27.20 s** | **596.7 MiB** | **0.1282** | **1.0921** | **1.2888** | **3.1909** | **0.4149** | **None (0)** |

*(Bold metric values in control rows exceed `CONTRACT.md` pooled limits.)*

---

## 3. Native Harbor 0.28.0 Double Baseline & Headroom Table

- **`harbor run -e docker -p tasks/bme-283-ieeetnsre-deep-learning-based-esti -a oracle`**:
  - Reward: **`1.0`**, Harbor exceptions: **`0`**, total job runtime: `46 s`, verifier walk runtime: `27.203 s` (`verifier.timeout_sec = 600.0 s` -> **`22.1×`** safety factor), peak RSS: `596.68 MiB` (`<= 3072 MiB`), `CNN_BiLSTM` forward calls: `576`.
- **`harbor run -e docker -p tasks/bme-283-ieeetnsre-deep-learning-based-esti -a nop`**:
  - Reward: **`0.0`**, Harbor exceptions: **`0`**, total job runtime: `16 s`.

### Oracle Headroom Audit (Every Continuous SLA `>= 15%`)

| Axis | Scope | Oracle Value | Contract Limit | Headroom | Status |
|---|---|---:|---:|---:|---|
| Clock (ticks) | Pooled | 0.1282 | 0.1600 | **19.90%** | PASS |
| Bilateral (%BW) | Pooled | 1.0921 | 1.3400 | **18.50%** | PASS |
| Total (%BW) | Pooled | 1.2888 | 1.6100 | **19.95%** | PASS |
| Transfer (pp) | Pooled | 3.1909 | 3.8500 | **17.12%** | PASS |
| Loading rate (BW/s) | Pooled | 0.4149 | 0.5100 | **18.64%** | PASS |
| Clock (ticks) | Worst regime (`R12_combined_adversarial`) | 0.2507 | 0.3200 | **21.64%** | PASS |
| Bilateral (%BW) | Worst regime (`R12_combined_adversarial`) | 1.3951 | 1.7200 | **18.89%** | PASS |
| Total (%BW) | Worst regime (`R12_combined_adversarial`) | 1.8324 | 2.4200 | **24.28%** | PASS |
| Transfer (pp) | Worst regime (`R06_impulsive_artifacts`) | 3.9518 | 5.0500 | **21.75%** | PASS |
| Loading rate (BW/s) | Worst regime (`R09_brisk_loading_short_ds`) | 0.4644 | 0.5900 | **21.28%** | PASS |

### Oracle Per-Regime Breakdown (`seed_base = 739151`, 288 walks)

| Regime | Walks | Clock (`<=0.32`) | Bilateral (`<=1.72`) | Total (`<=2.42`) | Transfer (`<=5.05`) | Rate (`<=0.59`) |
|---|---:|---:|---:|---:|---:|---:|
| `R01_nominal_field` | 20 | 0.1006 | 1.0918 | 1.3022 | 3.2937 | 0.4268 |
| `R02_beacon_bias_bursts` | 44 | 0.1494 | 1.0663 | 1.3355 | 2.9003 | 0.3942 |
| `R03_nonlinear_clock_warp` | 20 | 0.1755 | 1.0007 | 1.1684 | 2.8602 | 0.3858 |
| `R04_packet_dropouts` | 20 | 0.1280 | 1.2213 | 1.6426 | 3.9081 | 0.4530 |
| `R05_mount_vibration` | 20 | 0.1066 | 1.0238 | 1.2654 | 3.1196 | 0.4151 |
| `R06_impulsive_artifacts` | 20 | 0.1143 | 1.2351 | 1.2077 | 3.9518 | 0.4356 |
| `R07_cadence_drift` | 20 | 0.1007 | 1.3059 | 1.2220 | 3.7888 | 0.4535 |
| `R08_asymmetric_limp` | 20 | 0.1003 | 1.0623 | 1.0161 | 3.0312 | 0.4205 |
| `R09_brisk_loading_short_ds` | 20 | 0.1023 | 0.8178 | 1.2992 | 2.5182 | 0.4644 |
| `R10_slow_prolonged_ds` | 20 | 0.1076 | 0.7018 | 0.7328 | 1.5894 | 0.2626 |
| `R11_soft_tissue_coupling` | 20 | 0.1018 | 1.1829 | 1.4411 | 3.4317 | 0.4085 |
| `R12_combined_adversarial` | 44 | 0.2507 | 1.3951 | 1.8324 | 3.8984 | 0.4592 |

---

## 4. Post-Freeze Oracle Integrity Audit

Inspected `solution/repair.py` only **after** freezing `tests/` and completing both native Harbor baselines:
- `synchronize` fuses participant-calibrated foot-to-trunk/share lag alignment (sliding clipped-cost prefix sums + sub-sample parabolic refinement) with short-difference jitter estimation and IRLS cubic B-spline reconciliation against beacon timestamps; no hardcoded simulator warp basis, no hardcoded 3-beacon burst filter, no seed assumptions.
- `reconstruct` performs adaptive MAD despiking, separates 3-site total force (`back` + `L/R foot`) from bilateral support fraction (`18` IMU channels + frozen `CNN_BiLSTM` prior), fits direction-specific non-parametric weight-transfer profiles per event via robust Gauss-Newton timing/dilation estimation, and applies full-stride (period-2, preserving L/R laterality) kernel registration with local variance-ratio shrinkage when high-frequency mount noise is detected.
- All Round 0 defects (`ORACLE_OVERFIT_TO_UNDOCUMENTED_PHANTOM_ASSUMPTIONS` and `CONTRACT_HEADROOM_AND_UNDER_SPECIFIED_CEILINGS`) are completely resolved.
