# Role B Blind Independent Grader & Verification Report — `bme-197-npjdigitalme-actitect-a-generaliza`

## Verdict: `ready_for_c`

- **Day-1 Anonymity & Provenance Pre-Check**: **PASS** (zero paper/author/venue/DOI/arXiv/GitHub/local-path/mirror leaks across `instruction.md`, `task.toml`, `environment/**`, `tests/**`, and `solution/**`; all 14 public file SHA-256 hashes match `PUBLIC-HANDOFF.md`; `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets 2-thread BLAS/OMP/Torch limits).
- **Real-BME-Systems Authenticity Check**: **PASS** (genuine multi-sensor triaxial wrist accelerometer field calibration + irregular-timestamp/gap/impulse restoration + gravity-coupled causal bed-vibration cancellation wired directly through unmodified upstream nocturnal actigraphy filtering, movement segmentation, and RMS energy modules in `wrist/pipeline.py`, `wrist/filter.py`, `wrist/movements.py`, `wrist/local_.py`, and `wrist/utils.py`).
- **Contract Consistency Check**: **PASS** (`CONTRACT.md` is clear, unambiguous, mathematically self-consistent, and matches `tests/verify_suite.py` and `tests/regimes.py` verbatim).
- **Round 2 Post-Repair Verification**: Role A resolved all 4 defects identified in Round 1 (`ORACLE_ASYMMETRIC_HIGHPASS_BUG`, `ORACLE_TRUNCATED_CAUSAL_MEMORY`, `ORACLE_HARDCODED_GAIN_CLAMP`, `ORACLE_MIDBOUT_GAIN_COLLAPSE`) in `solution/recover.py` (matched high-pass regression, 16-tap 150 ms causal memory, energy-centroid contact-gain interpolation across bouts with unit-mean scale normalization, off-grid subtraction + iterative spline-inversion residual correction, and adaptive STFT spectral shrinkage) and calibrated `CONTRACT.md` SLAs to the 15%–24% headroom sweet spot. Native Harbor 0.28.0 `oracle` now passes **69/69 (1.0)** and `nop` fails **0/1 (0.0)** with **0 exceptions**, while all **6 independent wrong controls fail (0.0)**.

---

## 1. Independent Blind Verifier Design (`tasks/bme-197-npjdigitalme-actitect-a-generaliza/tests/`)

Designed independently from `CONTRACT.md` prior to inspecting `solution/`:

- **`tests/test.sh`** (`chmod +x`): Harbor 0.28.0 main-container entrypoint (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `trap cleanup EXIT`, guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- **`tests/regimes.py`**: Independent physical phantom generator covering **12 distinct acquisition & motion regimes × 2 independent recordings = 24 recordings** (durations 10–45 min, `M` in `[200, 800]` calibration epochs with both high-variance and low-variance contamination, SPD `A` with eigenvalues in `[0.858, 1.142]`, `|b| < 0.1`, `|k| < 0.01`, `T` in `[20, 40]` °C, nominal wrist rates `80–120` Hz with clock drift/jitter and multi-sample gaps, isolated single-axis impulsive faults up to ±8 g rail, 1/4096 g ADC quantization, broadband bed excitation strictly inside `0.85–19.5` Hz + drifting narrowband spectral lines, causal bed FIR memory up to 150 ms with zero prehistory, strap-fixed + gravity-linear vector coupling, smooth scalar contact drift, and not-a-knot cubic spline off-grid sampling):
  1. `01_nominal_balanced` (10 min, 98/102 Hz)
  2. `02_low_rate_offgrid_80hz` (12 min, 80.0/83.5 Hz, bursts up to 14.5 Hz)
  3. `03_high_rate_jitter_120hz` (12 min, 116.5/120.0 Hz, strong clock drift & jitter)
  4. `04_severe_packet_gaps` (12 min, frequent 3–6 sample packet dropouts)
  5. `05_heavy_impulsive_faults` (12 min, 4.5 single-axis impulses/min up to 7.6 g)
  6. `06_extreme_calib_thermal` (14 min, `M=200/260`, near-boundary SPD `A`, 14% low-var contamination, 19 °C temp swing)
  7. `07_drifting_narrowband_bed` (15 min, 4 drifting spectral lines sweeping ±2.8 Hz + broadband)
  8. `08_long_causal_memory_bed` (15 min, resonant 150 ms causal bed FIR across full lags `0..15`)
  9. `09_rapid_posture_rolls` (15 min, 7 large 55°–165° rolls with 3 bursts coinciding with rolls + anisotropic gravity coupling)
  10. `10_strong_contact_drift` (18 min, smooth 4× contact strength swing `s(t) in [0.38, 1.62]` + 140 ms tail)
  11. `11_subtle_tremor_and_twitches` (18–20 min, prominent respiration/tremor + subtle bursts & close twitch pairs)
  12. `12_long_horizon_combined_stress` (30–45 min, `M=620/800`, 84/116 Hz, all stresses combined)
- **`tests/worker_exec.py` & `tests/verify_suite.py`**: Verifies exact SHA-256 hashes of all 6 protected upstream files before import, verifies both `calibration.py` and `resampling.py` were modified, blocks module shadowing, executes all 24 cases plus a post-suite determinism/statelessness re-run of Case 0 in a single persistent isolated Python worker (`python3 -I`) via `wrist.pipeline.process`, enforces clean stdout, and verifies **7 hidden verification families (69 total hidden checks)**:
  - `integrity_and_interface` (2 checks)
  - `calibration_physical_invariants` (24 checks: symmetry ≤ 1e-8, SPD eigenvalues ∈ [0.75, 1.25], 12 thermal probes at 23 & 37 °C ≤ 4 mg)
  - `reconstruction_physical_invariants` (24 checks: `max ||Y|| <= 4.0 g`, pre-filter mean `||X - Y|| <= 0.010 g`)
  - `determinism_and_statelessness` (1 check: repeat Case 0 after all 24 recordings within `1e-12` max entrywise error)
  - `regime_slas` (12 checks: per-regime Quiet/Active/Detail/Energy/Extent ceilings)
  - `pooled_slas` (5 checks: pooled unweighted mean ceilings)
  - `resource_budget` (1 check: verifier + worker peak RSS `<= 3072 MiB` and wall clock `<= 580 s`)

---

## 2. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`) & Oracle Headroom Table

- **Harbor `oracle`** (`bme-197-npjdigitalme-actitect-a-generaliza-oracle`): **`reward = 1.0`**, **69/69 passed**, `0` Harbor exceptions, total job runtime `39 s`, verifier wall time **`22.166 s`** (`verifier.timeout_sec = 600.0 s >= 27.0×` oracle verify time), total peak RSS **`1043.49 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`** (`bme-197-npjdigitalme-actitect-a-generaliza-nop`): **`reward = 0.0`**, **0/1 passed** (`aborted: integrity_failed`), `0` Harbor exceptions, total job runtime `19 s`, verifier wall time `0.001 s`.

### Pooled & Worst-Regime SLA Headroom (Oracle)

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle | Regime Limit | Worst-Regime Headroom | Worst Regime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Quiet (mg) | 1.9644 | 2.4800 | **+20.79%** | 2.0586 | 2.8400 | **+27.51%** | `10_strong_contact_drift` |
| Active (mg) | 4.7953 | 6.0000 | **+20.08%** | 6.1426 | 7.5500 | **+18.64%** | `02_low_rate_offgrid_80hz` |
| Detail (mg/tick) | 2.5511 | 3.2500 | **+21.50%** | 3.5517 | 4.3200 | **+17.79%** | `02_low_rate_offgrid_80hz` |
| Energy (mg RMS) | 0.3697 | 0.4700 | **+21.33%** | 0.6183 | 0.8000 | **+22.71%** | `02_low_rate_offgrid_80hz` |
| Extent (%) | 0.3113 | 0.4300 | **+27.60%** | 1.0265 | 1.4200 | **+27.71%** | `04_severe_packet_gaps` |

### Per-Regime Oracle Breakdown (Regime Limits: Q ≤ 2.84, A ≤ 7.55, D ≤ 4.32, E ≤ 0.80, Ext ≤ 1.42%)

| Regime | Quiet (mg) | Active (mg) | Detail (mg/tick) | Energy (mg) | Extent (%) | Result |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `01_nominal_balanced` | 1.879 | 4.663 | 2.385 | 0.449 | 0.295% | PASS |
| `02_low_rate_offgrid_80hz` | 2.056 | 6.143 | 3.552 | 0.618 | 0.223% | PASS |
| `03_high_rate_jitter_120hz` | 1.931 | 4.689 | 2.607 | 0.185 | 0.055% | PASS |
| `04_severe_packet_gaps` | 1.905 | 5.190 | 2.642 | 0.426 | 1.026% | PASS |
| `05_heavy_impulsive_faults` | 2.037 | 4.754 | 2.475 | 0.374 | 0.047% | PASS |
| `06_extreme_calib_thermal` | 1.919 | 4.522 | 2.340 | 0.270 | 0.132% | PASS |
| `07_drifting_narrowband_bed` | 1.958 | 4.665 | 2.522 | 0.251 | 0.410% | PASS |
| `08_long_causal_memory_bed` | 1.876 | 4.453 | 2.320 | 0.349 | 0.103% | PASS |
| `09_rapid_posture_rolls` | 1.962 | 4.636 | 2.477 | 0.377 | 0.349% | PASS |
| `10_strong_contact_drift` | 2.059 | 4.771 | 2.541 | 0.395 | 0.398% | PASS |
| `11_subtle_tremor_and_twitches` | 1.940 | 4.265 | 2.114 | 0.450 | 0.573% | PASS |
| `12_long_horizon_combined_stress` | 2.050 | 4.793 | 2.640 | 0.294 | 0.127% | PASS |

*(Additional unseen-seed generalization check with `base_seed` shifted by `+180291` confirmed zero seed overfitting: pooled Quiet=2.039 mg, Active=4.728 mg, Detail=2.534 mg/tick, Energy=0.325 mg — closely matching the frozen suite.)*

---

## 3. Independent Wrong-Control Discrimination Matrix (`authoring/.../b-controls/`)

All **6 independent wrong controls** (kept privately under `authoring/bme-197-npjdigitalme-actitect-a-generaliza/b-controls/`, never inside `tasks/`) were executed inside Docker (`--rm --cpus=2`, 2-thread BLAS/OMP/Torch) against the frozen hidden verifier and **all 6 score `0.0`**:

| Control | Description | Reward | Pass / Total | Pooled Q (≤2.48) | Pooled A (≤6.00) | Pooled D (≤3.25) | Pooled E (≤0.47) | Pooled Ext % (≤0.43) | Failed Families / Regimes | Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Control 1: `nop`** | Untouched starter workspace (Harbor & Docker) | **0.0** | 0 / 1 | — | — | — | — | — | integrity (`0/1`) | 0.001 |
| **Control 2: `standalone_bypass`** | Compilable bypass ignoring upstream protected files / module path | **0.0** | 0 / 1 | — | — | — | — | — | integrity (`0/1`) | 0.001 |
| **Control 3: `decoupled_naive`** | Naive calibration + resampling without causal gravity-coupled cancellation | **0.0** | 4 / 69 | 78.279 (FAIL) | 81.942 (FAIL) | 52.318 (FAIL) | 14.788 (FAIL) | 275.54% (FAIL) | 24/24 calib, 24/24 phys, 12/12 regimes, 5/5 pooled | 8.01 |
| **Control 4: `strong_competent_baseline`** | Robust Cauchy SPD+thermal calib (24/24 pass) + Hampel + CubicSpline + 45s sliding-window 16-tap IRLS FIR (no gravity coupling) | **0.0** | 32 / 69 | 8.434 (FAIL) | 10.484 (FAIL) | 6.747 (FAIL) | 0.876 (FAIL) | 15.540% (FAIL) | 20/24 phys, 12/12 regimes, 5/5 pooled | 9.19 |
| **Control 5: `strong_gravity_baseline`** | Same + 90s sliding-window isotropic `u_a` gravity coupling (no cross-axis `u`, no off-grid subtraction, no denoising) | **0.0** | 45 / 69 | 7.333 (FAIL) | 8.477 (FAIL) | 5.625 (FAIL) | 0.590 (FAIL) | 1.484% (FAIL) | 7/24 phys, 12/12 regimes, 5/5 pooled | 55.34 |
| **Control 6: `full_gravity_classical`** | Full Cauchy SPD+thermal calib + 4-pt Lagrange despiking + full 64-feature `[1, u_x, u_y, u_z]` 16-tap matched-HP IRLS + energy-centroid contact-gain interpolation + off-grid bed subtraction (no spline-inversion correction or STFT spectral shrinkage) | **0.0** | 54 / 69 | **5.440** (FAIL) | 5.779 | **3.851** (FAIL) | 0.389 | **0.437%** (FAIL) | **12/12 regimes**, **3/5 pooled** | 21.79 |

Even an exceptionally strong classical solver (`ctrl6_full_gravity_classical`) that passes 100% of calibration (24/24) and pre-filter physical invariants (24/24) still fails **12/12 regimes** and **3/5 pooled SLAs** (`Quiet`, `Detail`, `Extent`), proving strong discrimination against both standard and near-complete heuristics while giving the clean physics-based oracle **+17.8% to +27.7%** headroom across every continuous metric.

---

## 4. Hygiene & Cleanup Confirmation

- Temporary Docker verification image `bmebench-b-bme-197-npjdigitalme-actitect-a-generaliza:verify` removed; `0` orphaned containers remain.
- `tasks/bme-197-npjdigitalme-actitect-a-generaliza/tests/` contains only `test.sh` (`chmod +x`), `verify_suite.py`, `worker_exec.py`, and `regimes.py` (no `tests/Dockerfile`, no wrong-control scripts, no provenance leaks).
