# Role B Blind Independent Grader Report — `bme-145-npjdigitalme-bcgnet-an-ai-model-tr`

**Verdict**: `ready_for_c` (Role A cleanly resolved both previously flagged oracle generality defects in `solution/recovery.py`; native Harbor 0.28.0 `oracle` now scores **`1.0`** (`105/105` checks, `0` exceptions, `39.3%–69.9%` headroom on all 12 SLA limits), `nop` scores **`0.0`** (`20/105`, `0` exceptions), and all 4 wrong controls including a strong classical baseline fail `0.0`.)

---

## 1. Pre-Check: Blind Independence, Anonymity & Authenticity

1. **Strict Blind Independence**: The complete hidden verifier (`tests/test.sh`, `tests/verify_b.py`, `tests/bench_gen.py`) and all 4 private wrong controls (`authoring/.../b-controls/`) were designed, implemented, and frozen reading **only** agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`). The frozen `tests/` suite was left completely unmodified during re-verification of Role A's repaired `solution/recovery.py`.
2. **Day-1 Anonymity & Provenance**: All 11 public files match the exact SHA-256 digests in `PUBLIC-HANDOFF.md`. A full byte/regex scan across the entire task directory (`instruction.md`, `task.toml`, `environment/**`, `tests/**`, `solution/**`) returned **`0`** hits for paper titles/authors/venues, DOIs/arXiv/GitHub/HTTP URLs, usernames, hostnames, or internal paths. No archives or `tests/Dockerfile` exist under `tasks/`.
3. **Container & Runtime Hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64` and preserves default `root` user. `tests/test.sh` is executable (`chmod +x`), writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` cleanly with `trap cleanup EXIT`, requires zero internet access, and runs single-threaded BLAS/OpenMP/PyTorch.
4. **Real-BME-Systems Authenticity**: Authentic contactless pressure-pad sleep monitor restoration task integrated directly with the frozen calibrated multi-branch 1D ResNet + RotaryContext + `seqProj` monitor (`model.py`, `residual.py`, `heads.py`, `extractors.py`, `pipeline.py`, `calibration.bin`).

---

## 2. Independent Hidden Verifier Design (`tasks/.../tests/`)

Implemented cleanly in three files with deterministic PCG64 seeds (`MASTER_SEED = 20261230`), zero internet access, and 105 mandatory checks across 17 structured families:
- `tests/test.sh`: timeout wrapper (`560 s`), single-threaded numeric env, `trap cleanup EXIT`, guaranteed fallback `0.0` + `results.json` writer on unexpected failure.
- `tests/bench_gen.py`: independent deterministic synthetic bench generating **12 adversarial clinical/physical regimes × 18 records = 216 records (`T = 300 s`)**, strictly obeying every physical constraint and convention in `CONTRACT.md`:
  - `R01_baseline_apnea`: baseline hypopnea/apnea episodes, moderate preload wander, sparse affine vibration.
  - `R02_strong_preload_slope_vibration`: wide preload swings `[0.52, 1.48]` coupled with strong preload-slope vibration (`slope_frac = 0.72–0.92`, mixed signs).
  - `R03_preload_saturation_steps`: smooth posture shifts settling/saturating onto `[0.5, 1.5]` plateaus + strong `< 0.06 Hz` pad drift.
  - `R04_low_preload_weak_signal`: sustained low preload `[0.52, 0.78]` + elevated electronic noise (`sigma_p = 0.018–0.022 FU < 0.05`, `sigma_w = 0.0045–0.0065 FU < 0.012`).
  - `R05_heavy_drift_slow_drive`: heavy `< 0.053 Hz` pad drift (`1.0–1.65 FU`) + strong slow bed drive (`0.07–0.42 Hz`) overlapping respiration.
  - `R06_tachypnea_second_harmonic`: fast breathing (`0.28–0.342 Hz`) with prominent 2nd harmonic (`0.56–0.684 Hz`) near cardiac band.
  - `R07_bradypnea_long_apnea`: slow breathing (`0.12–0.16 Hz`) near the `< 0.06 Hz` drift boundary with deep prolonged apnea + recovery hyperpnea.
  - `R08_tachycardia_hrv_transients`: elevated HR (`86–135 bpm`), narrow J lobes (`12.6–15.5 ms`), strong RSA, interval jitter, and surges.
  - `R09_bradycardia_morph_shift`: slow HR (`44–58 bpm`), wide J lobes (`18–21.4 ms`), strong respiration-coupled I/J/K/reflection morphology modulation.
  - `R10_tonal_transient_vibration`: sparse taps spanning full `0..20` delays with strong mechanical tones (`2–22 Hz`, `40–180 Hz`) and damped burst transients.
  - `R11_intense_complex_snore`: carrier + overtones + broadband inspiratory turbulence (`35–190 Hz`) with crisp zero quiet intervals under broadband drive.
  - `R12_combined_compound_stress`: simultaneous preload saturation, strong `0..20` affine vibration, heavy `< 0.06 Hz` drift, variable breathing/HR, and complex snore.
- `tests/verify_b.py` (105 mandatory checks across 17 families):
  - `integrity` (9 checks): exact SHA-256 verification of all 6 immutable files, exact prefix/suffix byte preservation around `# BEGIN EDIT` / `# END EDIT` in `extractors.py` and `model.py`, AST validation, and anti-shadowing check.
  - `interface_and_invariants` (4 checks): variable durations `T = 60 s` and `T = 120 s` bounds, plus in-process determinism & call-independence (`A -> B -> A` within `1e-6`) for both persistent `force` and `transfer` workers.
  - `anti_bypass_and_isolation` (6 checks): sequential isolated persistent `pipeline.py force` and `pipeline.py transfer` workers with distinct `TMPDIR`s (zero live IPC), workspace immutability snapshots before/after each worker, deterministic permuted record order for `transfer`, standalone clean-signal `(ref_flow, ref_cardiac)` anti-steganography transfer probe, frozen `pipeline.monitor()` two-row batch evaluation in CPU inference mode, and full-record `[0, T)` inclusive finite/range bounds on all 216 records.
  - `R01..R12` (72 checks, 12 families × 6 axes): per-regime mean RMSE vs `CONTRACT.md` worst-regime limits across all 6 axes.
  - `pooled_and_worst_sla` (12 checks): exact inclusive `CONTRACT.md` pooled and worst-regime limits (no rounding or added tolerance).
  - `resource_budget` (2 checks): concurrent peak RSS (`grader + max(force, transfer) <= 3072 MiB`) and wall-clock time (`<= 570 s`).

---

## 3. Repair Verification Summary

Role A's repair in `solution/recovery.py` cleanly fixed both previously identified generality defects without modifying `CONTRACT.md` or any public file:
1. **Sparse preload-affine tap selection (`unmix`)**: Replaced the hard-coded `0.105` cutoff with a noise-scaled 2-DOF Wald test (`wald > 36.0`) plus preload-range gain floor (`hypot(c0, max(s_l, 0.35) * c1) > 0.03`) and Huber-reweighted IRLS on standardized preload slope `u = (p - p0) / scale_l`.
2. **Joint drift-vs-preload-flow separation (`separate_flow_drift`)**: Replaced the single-pass `0.071 Hz` Butterworth subtraction with joint regularized linear least squares solving `raw ≈ drift + p4 * flow` at 4 Hz over an explicit `< 0.060 Hz` drift basis and `[0.065, 0.82] Hz` flow basis.

---

## 4. Discrimination Control Matrix & Native Harbor 0.28.0 Double Baseline

All 4 private wrong controls (stored exclusively in `authoring/.../b-controls/`) and native Harbor 0.28.0 `oracle` and `nop` runs were evaluated against the exact same frozen `tests/` verifier (`0` Harbor exceptions).

### Overall Pass/Fail Matrix

| Run / Control | Reward | Pass / Fail / Total | Verify Elapsed (s) | Peak Concurrent RSS (MiB) | Outcome Summary |
|---|---:|---:|---:|---:|---|
| Control 1: `nop` (Harbor `nop`) | **0.0** | 20 / 85 / 105 | 21.3 (37 s Harbor) | 1389.3 | Fails all 6/6 axes (all 12 regimes) + standalone transfer probe |
| Control 2: `ctrl2_standalone_bypass` | **0.0** | 8 / 1 / 9 | 0.001 | — | Immediate abort on `integrity` (`edit_region_model.py` modified `Monitor.forward`) |
| Control 3: `ctrl3_decoupled_static` | **0.0** | 23 / 82 / 105 | 37.0 | 1484.2 | Fails all 6/6 axes (linear preload before drift/vib, lags 0..5 static OLS, integer peaks, cumtrapz) |
| Control 4: `ctrl4_strong_competent` | **0.0** | 39 / 66 / 105 | 87.2 | 1655.2 | **Fails ALL 6/6 axes** (both pooled & worst) despite PCHIP preload, 42-tap 0..20 preload-affine OLS, drift-before-preload, Butterworth bandpasses, 3-pt parabolic peaks, highpassed cumtrapz |
| **Native Harbor `oracle` (repaired)** | **1.0** | **105 / 0 / 105** | **76.942** (93 s Harbor) | **1594.04** | **100% PASS across all 17 families; `0` Harbor exceptions; `7.8×` timeout margin (`600 s` vs `76.9 s`)** |

### Pooled & Worst-Regime Quantitative SLA & Headroom Table

#### Pooled Mean RMSE (12 regimes × 18 records = 216 records)

| Axis | `CONTRACT.md` Pooled Max | Harbor `oracle` | Oracle Headroom | `ctrl4_strong_competent` | `ctrl3_decoupled_static` | Harbor `nop` |
|---|---:|---:|---:|---:|---:|---:|
| `hr` (bpm) | **0.0361** | **0.013992** (PASS) | **61.24%** | 0.071696 (FAIL) | 41.693341 (FAIL) | 11.541894 (FAIL) |
| `vol` (std) | **0.0546** | **0.020395** (PASS) | **62.65%** | 0.137458 (FAIL) | 0.253926 (FAIL) | 0.993656 (FAIL) |
| `flow` (FU) | **0.00922** | **0.004362** (PASS) | **52.69%** | 0.046725 (FAIL) | 0.119037 (FAIL) | 0.541927 (FAIL) |
| `cardiac` (FU) | **0.00434** | **0.002634** (PASS) | **39.30%** | 0.019818 (FAIL) | 0.114638 (FAIL) | 0.132006 (FAIL) |
| `snore` (FU) | **0.0177** | **0.005332** (PASS) | **69.88%** | 0.019020 (FAIL) | 0.127805 (FAIL) | 0.043731 (FAIL) |
| `event` (prob) | **0.0325** | **0.012669** (PASS) | **61.02%** | 0.084203 (FAIL) | 0.165294 (FAIL) | 0.681819 (FAIL) |

#### Worst-Regime Mean RMSE (max across 12 regimes)

| Axis | `CONTRACT.md` Worst Max | Harbor `oracle` | Oracle Headroom | Oracle Worst Regime | `ctrl4_strong_competent` |
|---|---:|---:|---:|---|---:|
| `hr` (bpm) | **0.0572** | **0.023165** (PASS) | **59.50%** | `R04_low_preload_weak_signal` | 0.157960 (FAIL) |
| `vol` (std) | **0.127** | **0.039235** (PASS) | **69.11%** | `R06_tachypnea_second_harmonic` | 0.209491 (FAIL) |
| `flow` (FU) | **0.0144** | **0.006947** (PASS) | **51.76%** | `R12_combined_compound_stress` | 0.061880 (FAIL) |
| `cardiac` (FU) | **0.00547** | **0.003140** (PASS) | **42.60%** | `R12_combined_compound_stress` | 0.036122 (FAIL) |
| `snore` (FU) | **0.0219** | **0.008459** (PASS) | **61.37%** | `R04_low_preload_weak_signal` | 0.028335 (FAIL) |
| `event` (prob) | **0.0731** | **0.030274** (PASS) | **58.59%** | `R07_bradypnea_long_apnea` | 0.113805 (FAIL) |

### Per-Regime Harbor Oracle Breakdown (18 records per regime)

| Regime | `hr` (<=0.0572) | `vol` (<=0.127) | `flow` (<=0.0144) | `cardiac` (<=0.00547) | `snore` (<=0.0219) | `event` (<=0.0731) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `R01_baseline_apnea` | 0.01088 | 0.01413 | 0.00302 | 0.00237 | 0.00469 | 0.00882 | PASS (6/6) |
| `R02_strong_preload_slope_vibration` | 0.01250 | 0.01446 | 0.00314 | 0.00239 | 0.00499 | 0.01031 | PASS (6/6) |
| `R03_preload_saturation_steps` | 0.01518 | 0.02032 | 0.00614 | 0.00281 | 0.00571 | 0.01032 | PASS (6/6) |
| `R04_low_preload_weak_signal` | 0.02316 | 0.01651 | 0.00390 | 0.00312 | 0.00846 | 0.01014 | PASS (6/6) |
| `R05_heavy_drift_slow_drive` | 0.01014 | 0.02022 | 0.00613 | 0.00231 | 0.00435 | 0.01283 | PASS (6/6) |
| `R06_tachypnea_second_harmonic` | 0.01127 | 0.03923 | 0.00400 | 0.00248 | 0.00447 | 0.01476 | PASS (6/6) |
| `R07_bradypnea_long_apnea` | 0.01069 | 0.03324 | 0.00477 | 0.00225 | 0.00445 | 0.03027 | PASS (6/6) |
| `R08_tachycardia_hrv_transients` | 0.02111 | 0.01375 | 0.00360 | 0.00279 | 0.00438 | 0.00894 | PASS (6/6) |
| `R09_bradycardia_morph_shift` | 0.00734 | 0.01442 | 0.00354 | 0.00290 | 0.00452 | 0.00795 | PASS (6/6) |
| `R10_tonal_transient_vibration` | 0.01263 | 0.01520 | 0.00367 | 0.00235 | 0.00522 | 0.00893 | PASS (6/6) |
| `R11_intense_complex_snore` | 0.01371 | 0.01639 | 0.00348 | 0.00272 | 0.00633 | 0.00975 | PASS (6/6) |
| `R12_combined_compound_stress` | 0.01931 | 0.02686 | 0.00695 | 0.00314 | 0.00641 | 0.01901 | PASS (6/6) |

---

## 5. Runtime, Memory & Docker Hygiene Confirmation

- **Verifier timeout margin**: `verifier.timeout_sec = 600.0 s`, `oracle_verify_sec = 76.942 s` (`7.80×` margin, well above the `>= 4×` requirement).
- **Peak memory budget**: `1594.04 MiB` concurrent RSS (`grader = 857.82 MiB`, `force = 736.22 MiB`, `transfer = 596.53 MiB`), well below the `3072 MiB` (`3 GiB`) budget.
- **Docker hygiene**: Confirmed no `bmebench-b-bme-145-npjdigitalme-bcgnet-an-ai-model-tr:verify` image remains on the host.
