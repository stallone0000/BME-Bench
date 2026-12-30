# Role B Blind Independent Grader Report — `bme-213-nature-a-universal-log-for-medical`

## 1. Pre-Check & Public Surface Audit

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified across `instruction.md`, `task.toml`, and all 7 files under `environment/`. All 9 SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` (Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2), keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Verified authentic biomedical signal-processing and clinical archive audit pipeline grounded in upstream `audit.py` (`confirmed_alerts`, `ablett4_transition`, `dismissed_alerts`, `false_positive_alerts`, `strata`, `Archive.window_median_beat`, `Archive.medoid_window`, `Archive.middle_beat`) with isolated persistent worker transport in `replay.py`.
- **Contract Consistency (`CONTRACT.md`)**: Crisp, unambiguous, zero contradictions or undocumented tie-breaks. Exact clinical boundary semantics, bandpass parameters, landmark tie/plateau semantics, and float64 aggregation hierarchy all match `audit.py` and `replay.py`.

---

## 2. Independent Blind Hidden Verifier Design (`tasks/bme-213-nature-a-universal-log-for-medical/tests/`)

Built strictly from `CONTRACT.md` and `environment/` **before** reading `solution/` or `A-REPORT.md`:

- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`, `mkdir -p /logs/verifier`, `trap cleanup EXIT`, fallback `0.0` writing on unexpected crash, thread caps `=2`, exits `0` cleanly).
- `tests/hidden_workload.py`: Deterministic generator (`MASTER_SEED = 749182635`) producing:
  - **90 clinical admissions** (10 regimes × 9 admissions) + **1 dedicated edge-boundary linkage admission** (testing ID `0`, `1e9`-scale IDs, non-contiguous shuffled IDs & DataFrame index, out-of-order & non-consecutive revisions, exact duplicate repeats, late null-reason overrides, cross-field garbage columns on both `open` and `review` rows, nullable floats, case-sensitive reason checks vs case-insensitive `'noise'` substring exclusion, and exact boundaries `T-21601`, `T-21600`, `T`, `T+21600`, `T+21601`, `299s`, and `300s` against both retained and excluded alerts), cross-verified against intact `/workspace/audit.py::strata`.
  - **2,160 synthetic PPG + 2-axis calibrated contact-motion windows** (`3000 × 3`, `100 Hz`) across **10 distinct adversarial biomedical regimes** (216 windows each):
    1. `R0_baseline_multidelay`: Multi-delay linear + quadratic + cross-axis sensor coupling (`d_k ∈ [0, 10]`), smooth signed gains, physiological HR 76–144 bpm, 2–6 lost spans (`≤12` samples).
    2. `R1_harmonic_overlap`: Strong FM-drifting contact tremor deliberately overlapping instantaneous `f0`, `2f0`, and `3f0` pulse harmonics.
    3. `R2_strong_quadratic_cross`: Dominant second-order (`m1²`, `m2²`) and cross-axis (`m1·m2`) coupling (2–3× linear amplitude).
    4. `R3_gain_reversal_drift`: Smoothly signed time-varying gains `g_k(t)` reversing polarity over the 30 s window (strap slip / probe re-seating).
    5. `R4_max_delay_dispersion`: Extreme integral delay dispersion (`0–10 ms` mixed with `80–100 ms`) across the 5 channels plus elevated sensor noise.
    6. `R5_overlapping_gaps`: 7–10 optical dropout spans (`6–12` samples each) with intentional overlaps creating merged gaps up to 16 samples.
    7. `R6_motion_transients`: 3–5 brief high-amplitude localized contact jolts/bursts (`0.08–0.22 s`, `3.2–5.2×` amplitude) coupled nonlinearly into col 0.
    8. `R7_tachycardia_high_rate`: Rapid & ramping tachycardia (`132–154 bpm`, instantaneous up to `164 bpm`).
    9. `R8_bradycardia_deep_reflection`: Bradycardia (`74–86 bpm`) with prominent delayed arterial reflection, deep closure dip, and strong respiratory amplitude modulation (`24–35%`).
    10. `R9_combined_stress_shift`: Combined wide arbitrary linear sensor scale (`0.3×–50×`), gain reversals, motion transients, elevated noise, and intra-group morphological outliers testing medoid selection (`Archive.medoid_window`).
- `tests/verify.py`: Executes candidate exclusively through intact `/workspace/replay.py` subprocess, verifies byte-for-byte SHA-256 of `audit.py` and `replay.py`, tracks peak worker RSS (`VmHWM ≤ 3072 MiB`), validates all 2,160 traces/peaks/median-beats via intact `audit.Archive`, enforces bit-identical deterministic replay in a fresh second worker process, and checks all 50 per-regime + 5 pooled unrounded float64 SLAs (`74` total mandatory checks across `13` families).

---

## 3. Discrimination Control Matrix (`b-controls/`, Private)

All four independent wrong controls scored **`0.0`** cleanly:

| Control | Pass / Total | Pooled Trace (`≤0.0815`) | Pooled Slope (`≤0.1125`) | Pooled Timing (`≤0.177`) | Pooled Contour (`≤0.00875`) | Pooled Overlay (`≤0.132`) | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_nop` (untouched starter) | 5 / 13 | — | — | — | — | — | **0.0** |
| `02_standalone_bypass` (tampered `replay.py`) | 3 / 4 | — | — | — | — | — | **0.0** |
| `03_decoupled_linear_static` (bandpass + static linear `[m1, m2]`) | 19 / 74 | 1.14553 | 1.54259 | 5.81894 | 0.212164 | 0.58484 | **0.0** |
| `04_strong_competent_baseline` (full 5-ch nonlinear + 0..10 delay CD + 4-mode Legendre TV OLS + DCT baseline + CubicSpline gaps, no pulse decoupling) | 34 / 74 | 0.14333 | 0.20574 | 0.25887 | 0.017173 | 0.10777 | **0.0** |

Note: `04_strong_competent_baseline` passes linkage (90/90 + edge), determinism, memory, validity (2160/2160), and Overlay, yet fails **4/5 pooled metrics** and **40/74 total checks** across all 10 hidden regimes.

---

## 4. Native Harbor 0.28.0 Double Baseline & Root-Cause Defect Analysis

### Harbor 0.28.0 Runs (`oracle` and `nop`)
- **Harbor `nop`**: `reward = 0.0`, `pass = 5/13`, `0` exceptions, `0.786s` verify time.
- **Harbor `oracle` (unmodified Role A `solution/waveforms.py`)**: **`reward = 0.0`**, `pass = 28/74` (`fail = 46`), `0` exceptions, `65.058s` verify time, peak RSS `144.8 MiB`.
  - Passed `integrity_and_contract` (`6/6`), `clinical_linkage_and_determinism` (`3/3`), and all `validity_invariants` (`10/10`), **but failed signal recovery SLAs across all 10 regimes**!

### Exact Numeric Comparison: Role A Oracle vs Repaired Role A Probe vs Blind Independent Solver vs Ceilings

| Metric / Regime | Contract Ceiling | Role A `oracle` (Harbor, Unmodified) | Role A + Delay Fix Probe (5-line fix) | Role A + Delay & 7-Harmonic Fix | Blind Independent Solver (`D2`-prewhitened) | Strong Baseline (`04`) |
|---|---:|---:|---:|---:|---:|---:|
| **Pooled Trace** | **0.0815** | **0.30702 (FAIL)** | 0.04731 (41.9% margin) | ~0.0473 (42% margin) | **0.04316 (47.0% margin)** | 0.14333 (FAIL) |
| **Pooled Slope** | **0.1125** | **0.43581 (FAIL)** | 0.06861 (39.0% margin) | ~0.0684 (39% margin) | **0.06304 (44.0% margin)** | 0.20574 (FAIL) |
| **Pooled Timing** | **0.177** | **1.08385 (FAIL)** | 0.11324 (36.0% margin) | ~0.111 (37% margin) | **0.07759 (56.2% margin)** | 0.25887 (FAIL) |
| **Pooled Contour** | **0.00875** | **0.044115 (FAIL)** | 0.007336 (16.2% margin) | ~0.00704 (19.5% margin) | **0.005323 (39.2% margin)** | 0.017173 (FAIL) |
| **Pooled Overlay** | **0.132** | 0.12730 (3.6% margin) | 0.09312 (29.5% margin) | ~0.093 (29.5% margin) | **0.09293 (29.6% margin)** | 0.10777 (PASS) |
| `R0` Trace (`≤0.0995`) | 0.0995 | **0.2004 (FAIL)** | 0.0417 | — | 0.0396 | 0.132+ (FAIL) |
| `R1` Trace (`≤0.0995`) | 0.0995 | **0.2042 (FAIL)** | 0.0728 | — | 0.0456 | 0.199+ (FAIL) |
| `R2` Trace (`≤0.0995`) | 0.0995 | **0.2194 (FAIL)** | 0.0411 | — | 0.0401 | 0.139+ (FAIL) |
| `R3` Trace (`≤0.0995`) | 0.0995 | **0.8698 (FAIL)** | 0.0417 | — | 0.0388 | 0.143+ (FAIL) |
| `R4` Trace (`≤0.0995`) | 0.0995 | **0.1580 (FAIL)** | 0.0448 | — | 0.0450 | 0.134+ (FAIL) |
| `R5` Trace (`≤0.0995`) | 0.0995 | **0.2010 (FAIL)** | 0.0509 | — | 0.0550 | 0.151+ (FAIL) |
| `R6` Trace (`≤0.0995`) | 0.0995 | **0.1639 (FAIL)** | 0.0441 | — | 0.0399 | 0.136+ (FAIL) |
| `R7` Trace (`≤0.0995`) | 0.0995 | **0.1251 (FAIL)** | 0.0348 | 0.0349 | 0.0543 | 0.140+ (FAIL) |
| `R8` Contour (`≤0.0110`) | 0.0110 | **0.03322 (FAIL)** | **0.01219 (FAIL)** | **0.00920 (16.4% margin)** | 0.00567 | 0.024+ (FAIL) |
| `R9` Trace (`≤0.0995`) | 0.0995 | **0.7380 (FAIL)** | 0.0447 | — | 0.0441 | 0.132+ (FAIL) |
| **Checks Passed** | **74 / 74** | **28 / 74 (0.0)** | **73 / 74 (0.0)** | **74 / 74 (1.0)** | **74 / 74 (1.0)** | **34 / 74 (0.0)** |

---

## 5. Exact Defects Requiring Role A Repair (`needs_a_repair`)

All defects are in `tasks/bme-213-nature-a-universal-log-for-medical/solution/waveforms.py` and can be resolved cleanly in **one single pass** (no changes to `CONTRACT.md` or `environment/` needed!):

1. **Defect 1 (Critical — Rank-1 Static Delay Selector Breaks on Smooth Signed Time-Varying Gains)**:
   - **Location**: `solution/waveforms.py`, lines 88–95 (`r = B @ b; coeff = r / ((B*B)@observed[::3]+1e-6); delays[j] = np.argmax(r * coeff)`).
   - **Contract Violated**: `CONTRACT.md` explicitly permits *"a smooth signed gain varying over seconds"* for each delayed response.
   - **Reproducible Counterexample**: Any window where a channel's smooth signed gain $g_j(t)$ crosses zero (e.g. $g_j(t) \propto (t - 15)/15$ in `R3_gain_reversal_drift` or zero-mean random smooth gains in `R0_baseline_multidelay`) has $\int g_j(t) r_j(t)^2\,dt \approx 0$, causing the static rank-1 inner product `B @ b` to vanish and select a random wrong delay (`R3` Trace = `0.8698`, `R9` Trace = `0.7380`, `R0` p75 Trace = `0.5561`).
   - **Verified Fix**: Score each candidate delay `d in range(11)` by projecting `current` onto the smooth time-varying Legendre gain basis `B = base[:, ::3] * bank[j, d, ::3]` (a 6×6 linear solve per lag, adding only ~9 s over all 2,160 windows; total runtime ~74.5 s vs 600 s timeout = 8.05× margin). Drops `R3` Trace `0.8698 → 0.0417` and passes `73/74` checks immediately.

2. **Defect 2 (Secondary — 5-Harmonic Truncation Distorts Bradycardic Deep-Reflection Contour)**:
   - **Location**: `solution/waveforms.py`, lines 97 & 110 (`np.arange(1, 6)`).
   - **Contract Violated**: `CONTRACT.md` covers pulse rates down to `68 bpm` (`1.13 Hz`) under a `0.5–8 Hz` target bandpass with changing reflection and closure dip. At `74–86 bpm` (`R8_bradycardia_deep_reflection`), harmonics 6–7 (`6.8–8.0 Hz`) lie inside the passband and carry the sharp closure dip; truncating at 5 harmonics and blending `0.58 * periodic` pushes `R8` Contour to `0.01219 > 0.01100`.
   - **Verified Fix**: Extend harmonic order from `np.arange(1, 6)` to `np.arange(1, 8)` (verified on `R8`: Contour drops `0.01219 → 0.00920`, `16.4%` headroom, with zero regression on `R7` tachycardia: Trace `0.0349`, Slope `0.0433`, Contour `0.00406`).

3. **Defect 3 (Minor Scale-Invariance Bug — Hardcoded `.001` Floor in `phase_lock`)**:
   - **Location**: `solution/waveforms.py`, line 59 (`return z*base/np.maximum(abs(base),.001)`).
   - **Contract Violated**: `CONTRACT.md` specifies *"arbitrary linear sensor units"* (`std > 1e-8`). For signals scaled below `1e-3`, `abs(base) < 0.001` shrinks `|lock| < 1` and destroys higher harmonics.
   - **Verified Fix**: Replace `.001` with a scale-relative floor `max(float(np.max(np.abs(base))) * 1e-6, 1e-12)`.

Once Role A applies these three fixes to `solution/waveforms.py` and re-verifies with Harbor `oracle` + `nop`, `oracle` will score `1.0` (`74/74` checks) in `~75s` with `>= 16%` fair headroom across every pooled and per-regime axis while all 4 wrong controls remain `0.0`.
