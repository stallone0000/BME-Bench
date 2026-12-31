# Role B Blind Independent Grader Report — `bme-275-aaai-rhythmmamba-fast-lightweight`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict Blind Protocol**: Audited only agent-visible files (`instruction.md`, `task.toml`, `environment/*`, `PUBLIC-HANDOFF.md`) prior to designing, writing, and first-running the complete hidden verifier in `tasks/bme-275-aaai-rhythmmamba-fast-lightweight/tests/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 7 SHA-256 hashes against `PUBLIC-HANDOFF.md` (100% match). Grep audit across `instruction.md`, `task.toml`, `environment/`, and newly written `tests/` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, or internal path leaks.
- **Container Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream biomedical signal processing architecture (`FusionStem`, `AttentionMask`, `selective_scan_ref`, multi-history shifted `Block`, `SpectralLayer`) embedded in a coupled two-stage offline optical rPPG reconstruction pipeline (`encode -> stem.calibrate -> pool -> predictor.process -> predictor.predict`).
- **Contract Consistency**: `environment/CONTRACT.md` defines exact observation geometry, timing (`720` frames @ `30 Hz`), 14-bit quantization (`[0.035, 0.99]`), phase-advance rule, sign convention, interface bounds, isolated execution model, and unrounded float64 metrics/ceilings across 12 hidden regimes × 56 clips with no ambiguity or undocumented traps.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
Replaced `tasks/bme-275-aaai-rhythmmamba-fast-lightweight/tests/` with a completely independent, deterministic, offline verifier:
- `tests/fixed_ref.py`: Trusted copies of fixed `FusionStem`/`encode`, `AttentionMask`/`pool`, and `Block`/`selective_scan_ref`/`SpectralLayer`/`process`, plus immutable SHA-256 prefix verification of `/workspace/stem.py` (1924 bytes) and `/workspace/predictor.py` (2271 bytes) up to `# --- editable extension ---`.
- `tests/worker.py`: Persistent subprocess worker launched via `python3 -I` (isolated mode, `PYTHONPATH` stripped, separate empty working directories for `stem` and `predictor`) communicating over binary length-prefixed pipes, strictly validating return type, dtype, shape, and finiteness, and reporting `ru_maxrss`.
- `tests/simulator.py`: Independent physical optical radiance & physiological pulse generator implementing 12 distinct adversarial acquisition regimes × 56 independent clips (`672` clips total, deterministic PCG64 seeds) plus 2 in-domain boundary stress probes (`hr=47.0` near `[0.035, 0.99]` clipping edges; `hr=148.0` with full-quadrant step occlusion).
- `tests/evaluate.py` & `tests/test.sh`: Executes trusted fixed stages, isolated workers, per-clip contract validation, determinism & order-independence re-evaluation (3 clips re-run in reverse order, `atol=1e-10`), zero side-channel file checks, 3 GiB combined RSS budget check, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` with `trap cleanup EXIT`.

### 12 Hidden Acquisition Regimes (56 Clips Each = 672 Clips)
1. `nominal_mixed`: Multi-mode illumination, shared+local motion, RSA + mild rate wander, occasional single-cell occlusion.
2. `green_lamp_inband_tracker`: Strong green-biased lamp modulation with a 6–13.5 s windowed disturbance tracking/crossing the true pulse fundamental & 2nd harmonic (`1.5–4.5×` pulse amplitude).
3. `drifting_lamp_transfer`: Strong spatial illumination gradients + slowly drifting skin-to-reference transfer gain (`±24%`) across brightness, tint, and green-biased modes.
4. `inband_motion_crossing`: Strong shared+local skin motion crossing pulse fundamental/2nd harmonic with wide tile-dependent green coupling spread (`±0.34`).
5. `motion_colour_drift_nonlinear`: Strong motion with slow chromatic direction drift (`±0.24`) and quadratic nonlinear shading/specular contribution.
6. `rapid_hr_acceleration`: Steep monotonic sigmoid accelerations/decelerations, Gaussian surges, and double shifts (`24–52` bpm excursions within 24 s) + elevated RSA.
7. `brady_tachy_extremes`: Split bradycardia (`50.5–62` bpm, near `SpectralLayer` 0.48 Hz high-pass transition) and tachycardia (`118–140` bpm, 3rd harmonic up to `~7 Hz` where quadrature phase lag peaks).
8. `complex_morphology_amplitude_shift`: Strong 2nd/3rd harmonics (`h2` up to `0.46`, `h3` up to `0.20`) with within-clip harmonic ratio and envelope amplitude modulation.
9. `multi_cell_occlusions`: 2–4 local occlusion events (24–88 frames) spoiling 2–4 skin cells simultaneously (including full 2×2 quadrants and cross-quadrant blocks).
10. `low_snr_dark_skin_weak_pulse`: Darker skin reflectance (`G0 in [0.10, 0.22]`), weaker pulsatile depth (`1.9–2.9` mNp), elevated shot+read sensor noise on both skin and reference strips.
11. `coupled_lamp_motion_occlusion`: Simultaneous triple-threat combining in-band green-biased lamp, crossing tile-dependent motion, and multi-cell occlusions.
12. `coupled_nonstationary_full_stress`: Joint physiological nonstationarity (HR accelerations + morphology/amplitude shift) coupled with drifting lamp transfer and drifting nonlinear motion.

---

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

| Baseline | Harbor Reward | Harbor Exceptions | Harbor Total Time | Verifier Time | Checks Passed | Peak RSS (Total) |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | **1.0** | 0 | 48 s | 34.07 s (`17.6×` below 600 s timeout) | 22 / 22 | 247.5 MiB / 3072 MiB |
| `nop` | **0.0** | 0 | 16 s | 0.80 s | 6 / 22 | — |

### Oracle Performance & Headroom vs. `CONTRACT.md` Ceilings

| Metric | Oracle Pooled | Pooled Max | Pooled Headroom | Oracle Worst Regime | Worst Regime Name | Regime Max | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---|---:|---:|
| `waveform` | 0.14101 | 0.265 | **46.8%** | 0.24421 | `low_snr_dark_skin_weak_pulse` | 0.328 | **25.5%** |
| `slope` | 0.18006 | 0.340 | **47.0%** | 0.32126 | `low_snr_dark_skin_weak_pulse` | 0.421 | **23.7%** |
| `amplitude` | 0.05097 | 0.103 | **50.5%** | 0.10367 | `low_snr_dark_skin_weak_pulse` | 0.126 | **17.7%** |
| `rate` (bpm) | 0.90676 | 2.100 | **56.8%** | 1.30233 | `low_snr_dark_skin_weak_pulse` | 2.710 | **51.9%** |
| `rate_change` (bpm) | 1.34991 | 3.180 | **57.5%** | 1.81588 | `low_snr_dark_skin_weak_pulse` | 4.040 | **55.1%** |

All 65 continuous SLAs (5 pooled + 60 per-regime) pass with `>= 17.7%` oracle headroom; binding worst-regime continuous axes sit cleanly in the `17.7%–25.5%` sweet spot.

### Oracle Per-Regime Breakdown (Mean over 56 Clips/Regime)

| Regime | Waveform (`<=0.328`) | Slope (`<=0.421`) | Amplitude (`<=0.126`) | Rate (`<=2.71`) | Rate Change (`<=4.04`) |
|---|---:|---:|---:|---:|---:|
| `nominal_mixed` | 0.113 | 0.147 | 0.035 | 0.75 | 1.12 |
| `green_lamp_inband_tracker` | 0.141 | 0.175 | 0.051 | 0.91 | 1.40 |
| `drifting_lamp_transfer` | 0.126 | 0.161 | 0.044 | 0.82 | 1.23 |
| `inband_motion_crossing` | 0.123 | 0.155 | 0.042 | 0.77 | 1.12 |
| `motion_colour_drift_nonlinear` | 0.127 | 0.159 | 0.048 | 0.79 | 1.15 |
| `rapid_hr_acceleration` | 0.138 | 0.171 | 0.041 | 1.13 | 1.70 |
| `brady_tachy_extremes` | 0.126 | 0.162 | 0.041 | 0.85 | 1.32 |
| `complex_morphology_amplitude_shift` | 0.135 | 0.176 | 0.049 | 0.77 | 1.15 |
| `multi_cell_occlusions` | 0.123 | 0.158 | 0.045 | 0.90 | 1.37 |
| `low_snr_dark_skin_weak_pulse` | 0.244 | 0.321 | 0.104 | 1.30 | 1.82 |
| `coupled_lamp_motion_occlusion` | 0.134 | 0.167 | 0.051 | 0.89 | 1.34 |
| `coupled_nonstationary_full_stress` | 0.161 | 0.211 | 0.061 | 1.01 | 1.49 |

---

## 4. Independent Wrong-Control Discrimination Matrix (`b-controls/`)

All 5 private wrong controls (stored outside `tasks/` in `authoring/bme-275-aaai-rhythmmamba-fast-lightweight/b-controls/`) were evaluated inside the identical containerized verifier:

| Control | Description | `smoke.py` | Verifier Reward | Cases Pass/Total | Pooled `(W, S, A, R, dR)` | Failure Summary |
|---|---|---:|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | fail (`1`) | **0.0** | 6 / 22 | — | Fails all probes, regimes, pooled, determinism |
| `ctrl2_bypass` | Modifies immutable `FusionStem` above marker | pass (`0`) | **0.0** | 1 / 2 | — | Immediately rejected by `immutable_prefix_stem` SHA-256 check |
| `ctrl3_naive` | Static `G - 0.5*(R+B)` skin-only + Butterworth bandpass + global FFT peak HR | pass (`0`) | **0.0** | 9 / 22 | `(0.731, 1.012, 0.191, 6.87, 3.18)` | Fails all 12 regimes + pooled across all 5 metrics |
| `ctrl4_strong_baseline` | Exact banded `FusionStem` inversion + properly regularized static 12-feature strip regression + tile-wise `G~[R,B]` regression + 2-stage MAD occlusion gating + exact `SpectralLayer`/nominal-`Block` FFT inversion + robust quadrant fusion + STFT+Viterbi HR | pass (`0`) | **0.0** | 9 / 22 | `(0.417, 0.903, 0.096, 1.68, 2.29)` | Fails all 12 regimes + pooled on `waveform`, `slope`, and `amplitude` |
| `ctrl5_ultra_competent` | Full `ctrl4` stack PLUS sliding-window phase-tracked 3-harmonic least-squares waveform synthesis (lacking drifting transfer/colour-drift, quadratic motion, out-of-band/EIV estimation & joint nonlinear phase-amplitude optimization) | pass (`0`) | **0.0** | 16 / 22 | `(0.274, 0.414, 0.091, 1.50, 2.03)` | Fails 5 regimes (`inband_motion_crossing`, `motion_colour_drift_nonlinear`, `low_snr_dark_skin_weak_pulse`, `coupled_lamp_motion_occlusion`, `coupled_nonstationary_full_stress`) + pooled on `waveform`, `slope`, and `amplitude` |

## 5. Verdict
`ready_for_c`. The task is authentic, leak-free, fairly calibrated with `>= 17.7%` oracle headroom across every pooled and per-regime SLA, verified end-to-end via native Harbor 0.28.0 (`oracle = 1.0`, `nop = 0.0`, 0 exceptions), and cleanly rejects all 5 independent wrong controls including an ultra-competent 8-stage signal processing baseline.
