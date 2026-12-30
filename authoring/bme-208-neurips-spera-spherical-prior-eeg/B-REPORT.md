# Role B Blind Independent Verification Report — `bme-208-neurips-spera-spherical-prior-eeg`

## 1. Blind Pre-Check & Authenticity Audit
Before designing or freezing the hidden verifier (`tasks/bme-208-neurips-spera-spherical-prior-eeg/tests/`), only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected. `solution/` was never read during verifier design or calibration.

- **Day-1 Anonymity & Provenance Hygiene**: Verified clean across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` (zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, mirror URLs, local usernames, hostnames, or task-ID leaks).
- **Container & Resource Compliance**: `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, retains default root user for Harbor Codex compatibility, and pins `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Verified authentic. The task extends the real upstream spherical-prior Legendre EEG foundation architecture (`PairwiseLegendreBias`, `LegendreAnchor`, `EEGEncoder`, `DividedSpatiotemporalBlock`, `FullAttentionBlock`, `compute_logspec_view`, `encode_teacher_targets`) on a coupled switching linear-Gaussian dynamical system (SLDS) inverse problem with split-bank burst timing offsets, electrode-level AR(1) contact faults, ocular dipole interference, dynamically rewired bipolar incidence trees, absent scalp sites, and frozen representation/spectral/CRPS evaluation.
- **Contract Consistency**: `CONTRACT.md` is mathematically complete and unambiguous across the lead-field specification, Phantom Law, hard output bounds, and all 6 pooled and per-regime SLA ceilings.

---

## 2. Independent Hidden Verifier Design (`tests/verify.py` & `tests/test.sh`)
- **Harbor 0.28.0 Main-Container Architecture**: No `tests/Dockerfile`; `tests/test.sh` runs directly inside the main container with `trap cleanup EXIT`, 2-thread CPU limits, offline execution, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` emission.
- **Independent Reference Isolation**: Before importing `/workspace/eeg`, `verify.py` verifies exact SHA-256 digests and byte lengths of all four fixed modules (`__init__.py`, `config.py`, `layers.py`, `views.py`), exact byte-for-byte preservation of `# BEGIN EXTENSION` and all bytes above it in `spatial.py` and `encoder.py`, and `< 1 MiB` module size bounds. It then loads an isolated temporary copy (`_ref_eeg`) of the verified fixed portions to instantiate an un-monkey-patchable reference `PairwiseLegendreBias` and frozen `instrument()` probe.
- **Hard Invariants & Anti-Bypass Checks (`integrity_and_anti_bypass`, 12 checks)**:
  - Fixed-file SHA-256 & `# BEGIN EXTENSION` prefix preservation (6 checks) and candidate import (1 check).
  - Pure degree-8 Legendre (`coeff = [0,...,0,1]`) adversarial `lead_field` sensitivity check (`max_abs_err <= 2e-5`) proving genuine use of the supplied `PairwiseLegendreBias` response and calibration vector.
  - Frozen `instrument()` weight-state SHA-256 immutability across all 120 recordings.
  - Per-recording `G` snapshot immutability, read-only input SHA-256 checks across multiple regimes, repeated-call determinism checks, and `<= 3 GiB` peak RSS check.
  - On every single recording: `lead_field` float64 accuracy (`<= 2e-5`), finite `wave` in `[-15, 15]` with `1 <= S <= 32` and spatial mean `<= 2e-5`, and valid `clock` / `contact` probability simplex rows (`[0, 1 + 1e-6]`, row-sum error `<= 1e-6`).
- **12 Independent Hidden Biomedical Regimes (10 recordings each = 120 fresh recordings, seeds `808000..819009`)**:
  1. `R01_nominal_splitbank`: `C=16, K=6, M=6, P=2, L=20, g=5`, alternating-bank tree, split-bank noise asymmetry.
  2. `R02_ocular_overlap`: `C=18, K=6, M=7, P=2, L=20, g=5`, strong VEOG/HEOG (`2.2×`) overlapping slow neural delta/theta (`1.2–3.8 Hz`), frontal target mask.
  3. `R03_absent_extrap`: `C=22, K=6, M=7, P=2, L=20, g=5`, 7 persistently absent scalp sites with absent-heavy target mask.
  4. `R04_dynamic_rewire`: `C=20, K=7, M=7, P=3, L=20, g=5`, gate-by-gate montage rewiring across all 30 gates.
  5. `R05_wide_clock_gap`: `C=14, K=5, M=6, P=2, L=25, g=10`, 11 burst-offset hypotheses with wide trailing gap.
  6. `R06_short_gate_p1`: `C=14, K=5, M=6, P=1, L=10, g=4`, minimum 1-second recording (`P=1`) and minimum 50 ms gate (`L=10`) with faster rhythms.
  7. `R07_severe_bridge_fault`: `C=14, K=5, M=5, P=2, L=16, g=6`, odd lead count `M=5`, `L=16`, frequent severe contact faults (`p=0.75, s=2.8, r=0.91`) on alternating-bank bridging electrodes.
  8. `R08_subtle_persistent`: `C=16, K=5, M=7, P=2, L=20, g=5`, subtle low-amplitude, high-persistence AR(1) contact artifacts (`p=0.52, s=0.78, r=0.94`).
  9. `R09_nonstat_bursts`: `C=18, K=7, M=8, P=3, L=20, g=5`, strong gate-varying amplitude bursts (`log-normal sd=0.45`).
  10. `R10_low_snr_hetero`: `C=14, K=5, M=7, P=2, L=20, g=5`, elevated heteroscedastic lead noise (`sigma` up to `0.52`).
  11. `R11_high_dim_sharp`: `C=32` (max), `K=10, M=10, P=2, L=20, g=3`, sharp high-degree Legendre kernel, 6 absent sites, sparse target mask.
  12. `R12_long_compact_minM`: `C=10` (min), `K=4` (min), `M=4` (min), `P=6` (max, `T=1200`), `L=25` (max), `g=7`, 48 dynamically rewired gates.
- **Total Mandatory Checks**: `90` (`12` integrity/anti-bypass/contract/resource checks + `72` per-regime continuous SLAs across 12 regimes + `6` pooled continuous SLAs).

---

## 3. Independent Wrong-Control Discrimination Matrix
All controls are stored privately under `authoring/bme-208-neurips-spera-spherical-prior-eeg/b-controls/` and executed against the frozen `/tests/test.sh` inside a 2-CPU container.

| Control | Description | Pass / Total | Failed Families | Key Failing Pooled / Regime Scores | Reward |
|---|---|---:|---:|---|---:|
| 1. `nop` | Untouched starter workspace (`NotImplementedError`) | 7 / 8 | 1 (`integrity_and_anti_bypass`) | `lead_field` raises `NotImplementedError` | `0.0` |
| 2. `standalone-bypass` | Ignores `PairwiseLegendreBias.forward` & `self.coeff` (hardcoded degree-2 cosine kernel) | 10 / 133 | 14 (all) | `anti_bypass.lead_field_degree8` err `3.977 > 2e-5`; all 120 recordings fail `lead_field` | `0.0` |
| 3. `decoupled-static` | Bug-free static ridge inversion (`d=0`, uniform clock, prior contact, `S=1`) | 12 / 90 | 13 (12 regimes + pooled) | `V=1.208`, `L=0.757`, `R=0.802`, `P=1.770`, `Clk=1.830`, `Cnt=1.784` (all 6 pooled fail) | `0.0` |
| 4A. `competent-rts-point` | Bug-free classical engineering solver (exact `lead_field`, spatial Gaussian clock/contact, full RTS smoother `S=1`) | 68 / 90 | 12 (11/12 regimes + pooled) | Fails 4 pooled SLAs: `L=0.340>0.335`, `P=1.096>0.700`, `Clk=1.253>0.202`, `Cnt=1.136>0.700` | `0.0` |
| 4B. `competent-decoupled-kf-ffbs` | Bug-free ultra-strong 2-stage decoupled per-gate KF (no fault coupling during clock, no cross-gate discrete smoothing) + exact Carter-Kohn FFBS `S=16` | 88 / 90 | 2 (`R07_severe_bridge_fault`, `pooled_suite_slas`) | `pooled.clock=0.610 > 0.202` (`-202.0%`), `R07.clock=0.550 > 0.510` (`-7.9%`) | `0.0` |

All 5 wrong controls (including two genuinely competent, bug-free classical/decoupled baselines) score **`0.0`**.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward.txt = 1.0`, `90 / 90` checks passed, `0` exceptions, verify time **`103.89 s`** (Harbor total job runtime `2m 03s`), peak RSS **`610.2 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `7 / 8` checks passed, `0` exceptions, verify time **`0.06 s`** (Harbor total job runtime `22s`).
- **Timeout Margin**: `verifier.timeout_sec = 600.0 s` is **`5.78×`** oracle verify time (`>= 4×` requirement satisfied).

### Oracle Pooled Performance & Headroom
| Metric | Oracle Pooled | Pooled Ceiling | Oracle Headroom | Worst Oracle Regime (vs Regime Ceiling) | Worst Regime Headroom |
|---|---:|---:|---:|---|---:|
| Voltage | 0.398438 | 0.500 | **20.31%** | `R07_severe_bridge_fault`: 0.494699 / 0.610 | **18.90%** |
| Latent error | 0.281166 | 0.335 | **16.07%** | `R02_ocular_overlap`: 0.344213 / 0.412 | **16.45%** |
| Relation error | 0.139390 | 0.246 | **43.34%** | `R12_long_compact_minM`: 0.171808 / 0.296 | **41.96%** |
| Power error | 0.563737 | 0.700 | **19.47%** | `R07_severe_bridge_fault`: 0.631486 / 0.761 | **17.02%** |
| Clock error | 0.031331 | 0.202 | **84.49%** | `R07_severe_bridge_fault`: 0.245579 / 0.510 | **51.85%** |
| Contact error | 0.133886 | 0.700 | **80.87%** | `R08_subtle_persistent`: 0.596604 / 0.822 | **27.42%** |

Minimum headroom across all 78 continuous SLA checks (6 pooled + 72 per-regime): **`16.07%`** (`pooled.latent`), with the three primary binding continuous axes (`voltage`, `latent`, `power`) sitting squarely in the `16%–21%` sweet spot.

### Oracle Per-Regime Breakdown
| Regime | Voltage (`<=0.610`) | Latent (`<=0.412`) | Relation (`<=0.296`) | Power (`<=0.761`) | Clock Brier (`<=0.510`) | Contact Brier (`<=0.822`) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `R01_nominal_splitbank` | 0.402159 | 0.292685 | 0.131227 | 0.578873 | 0.046830 | 0.165536 | PASS |
| `R02_ocular_overlap` | 0.457045 | 0.344213 | 0.143410 | 0.605863 | 0.089616 | 0.225018 | PASS |
| `R03_absent_extrap` | 0.352778 | 0.271184 | 0.132117 | 0.548743 | 0.000575 | 0.287870 | PASS |
| `R04_dynamic_rewire` | 0.410536 | 0.290224 | 0.153859 | 0.564696 | 0.033935 | 0.139375 | PASS |
| `R05_wide_clock_gap` | 0.435678 | 0.302556 | 0.128118 | 0.592328 | 0.116365 | 0.074608 | PASS |
| `R06_short_gate_p1` | 0.348589 | 0.257302 | 0.114576 | 0.551095 | 0.221782 | 0.261914 | PASS |
| `R07_severe_bridge_fault` | 0.494699 | 0.324676 | 0.156835 | 0.631486 | 0.245579 | 0.242433 | PASS |
| `R08_subtle_persistent` | 0.344721 | 0.229953 | 0.114928 | 0.534706 | 0.005386 | 0.596604 | PASS |
| `R09_nonstat_bursts` | 0.289053 | 0.214271 | 0.136955 | 0.440900 | 0.001223 | 0.170454 | PASS |
| `R10_low_snr_hetero` | 0.416551 | 0.292212 | 0.126202 | 0.577983 | 0.141464 | 0.250239 | PASS |
| `R11_high_dim_sharp` | 0.364413 | 0.253754 | 0.162643 | 0.543223 | 0.000000 | 0.159369 | PASS |
| `R12_long_compact_minM` | 0.465035 | 0.300964 | 0.171808 | 0.594944 | 0.245479 | 0.152340 | PASS |

---

## 5. Verdict
All blind independence, authenticity, anonymity, discrimination control, runtime, memory, and headroom gates passed cleanly. Status: **`ready_for_c`**.
