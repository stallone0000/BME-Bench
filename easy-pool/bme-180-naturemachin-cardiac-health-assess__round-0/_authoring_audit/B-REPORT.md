# Role B Blind Independent Grader Report — `bme-180-naturemachin-cardiac-health-assess`

## 1. Blind Pre-Check & Authenticity Audit

- **Strict Blindness**: Only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were read prior to designing, implementing, and freezing `tasks/bme-180-naturemachin-cardiac-health-assess/tests/`. `solution/` was never consulted.
- **Day-1 Anonymity & Integrity**: All public file SHA-256 digests match `PUBLIC-HANDOFF.md`. Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in public files or in `tests/`. `receiver.npy` is a flat 56,149-element `float32` array with a standard NumPy header and no embedded metadata.
- **Container & Base Image**: `environment/Dockerfile` uses the authorized `bmebench-base-neuro-signal:arm64` base image with default root user and single-threaded numerical libraries (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
- **Real-BME-Systems Authenticity**: Authentic multimodal wearable ECG + optical PPG patch-transformer receiver (`Encoder`, `Transformer`, `Attention`, `FeedForward`, `ChannelWiseLinear`) with frozen trained parameters (`receiver.npy`) and a real 12-lead ECG inverse reconstruction problem coupling subject-specific 3D cardiac dipole lead geometry, Einthoven/Goldberger physical constraints, conduction-pattern/effort calibration manifolds, optical PPG fusion, sensor gain calibration, beat-level timing/QRS-duration/repolarization warps, packet loss, and wearable motion/contact artifacts.
- **Contract Clarity**: `CONTRACT.md` specifies exact tensor shapes/dtypes, physical/temporal conventions, limb-lead identities (`<= 1e-5 mV`), amplitude bounds (`[-4, 4] mV`), 12 regimes × 24 subjects × 48 beats structure, and all 5 pooled + 60 per-regime float64 limits without ambiguity or contradiction.
- **Cleanup of Pre-Existing Drafts**: Three stale draft scripts (`grade.py`, `phantom.py`, `worker.py`) previously present in `tests/` were removed so `tests/` contains exclusively the independent Role B verifier (`test.sh`, `verify.py`, `generator.py`).

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files created in `tasks/bme-180-naturemachin-cardiac-health-assess/tests/`:
- `test.sh` (`chmod +x`): Initializes `/logs/verifier/reward.txt` (`0.0`), enforces single-threaded env vars, runs `verify.py` under `timeout -k 10 570`, cleans up temporary files via `trap cleanup EXIT`, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crash/timeout.
- `generator.py`: Deterministic, fixed-seed 3D cardiac dipole + optical PPG forward simulator producing 12 independent acquisition regimes (`24` independent subjects × `48` beats per regime = `13,824` query beats total). Every subject has a fixed 3D torso lead-field matrix obeying exact Einthoven & Goldberger limb geometry (`~3.3e-16 mV` residual), two conduction patterns (narrow vs delayed ventricular conduction), smooth 9-point effort calibration (`e_k = -1 + k/4`), and beat-level variations strictly within `CONTRACT.md` bounds (`delta_t in [-10, 10]`, `s_qrs in [0.75, 1.25]`, `delta_T in [-12, 12]`, `delta_ppg in [-6, 6]`, `a_beat in [0.95, 1.05]`, subject gains up to `±20%`, slow baseline wander, broadband noise, 50/60 Hz mains pickup, localized contact transients, and packet loss zeroed before `encode()`).
- `verify.py`: Executes **16 hidden verification families** (`95` mandatory checks total):
  1. `integrity` (6 checks): Exact SHA-256 verification of `network/__init__.py`, `network/backbone.py`, `network/receiver.npy`; exact byte-for-byte immutability of the first 35 lines of `network/model.py`; fresh `smoke.py` execution; strict `load_state_dict(state, strict=True)`.
  2. `interface_and_invariants` (10 checks): Output shape/dtype/finiteness/bounds/Einthoven-Goldberger checks; zero stdout contamination; input tensor immutability; exact determinism; cross-call subject independence; beat-order equivariance (no sequential adjacency assumptions); channel-order invariance; edge cases (`B=1`, single ECG + PPG, all-ECG-lost beat with PPG intact, zero input); and two anti-bypass checks proving genuine dependence on both `tokens` and the supplied `ChannelWiseLinear` receiver weights (`wearable`).
  3. `regime_00` through `regime_11` (12 families × 6 checks = 72 checks: per-regime hard requirements + all 5 metrics against `CONTRACT.md` regime limits):
     - `regime_00_baseline_multilead`: 3 ECG + PPG, moderate variations, mild noise/dropout
     - `regime_01_single_lead_I_ppg`: Single limb lead `I` + PPG
     - `regime_02_single_lead_V2_ppg`: Single precordial lead `V2` + PPG
     - `regime_03_single_lead_V5_gain`: Single lateral lead `V5` + PPG with extreme subject gain biases (`±20%`)
     - `regime_04_heavy_qrs_packet_loss`: 2 ECG + PPG with high packet loss targeting QRS patches (`p=2,3`)
     - `regime_05_burst_multichannel_dropout`: 2–3 ECG + PPG with multi-packet contiguous bursts including full-QRS ECG dropout
     - `regime_06_severe_gain_calibration`: 2 ECG + PPG with extreme subject channel gain bias (`0.80–0.87` / `1.13–1.20`)
     - `regime_07_extreme_timing_qrs_warp`: Full `±10` sample depolarization shift, `±25%` QRS duration scaling, `±12` sample repolarization shift
     - `regime_08_severe_baseline_and_mains`: Strong slow baseline wander + 50/60 Hz mains pickup
     - `regime_09_contact_transients_motion`: Frequent localized electrode pops, biphasic motion spikes, and step-decay glitches
     - `regime_10_conduction_shift_st_stress`: Elevated pattern-1 delayed conduction (65%), ST stress, full `±12` T-shift & `±6` PPG jitter
     - `regime_11_compound_adversarial`: Combined worst-case wearable telemetry stress (1–2 ECG + PPG)
  4. `pooled_sla` (5 checks): Unweighted mean across all 12 regimes vs `CONTRACT.md` pooled limits in `float64`.
  5. `resource_budget` (2 checks): Total wall time `<= 570 s`, peak RSS `<= 3072 MiB` (`3 GiB`).

## 3. Discrimination Control Matrix

All control scripts are stored privately in `authoring/bme-180-naturemachin-cardiac-health-assess/b-controls/` and executed inside isolated Docker containers (`--cpus=2 --memory=4g`, fresh `/tests/` mount).

| Control / Candidate | Reward | Pass / Total | Failed Families | Waveform (`<=11.85`) | QRS Slope (`<=5.12`) | QRS Exc (`<=37.35`) | ST Level (`<=15.75`) | T Level (`<=7.20`) | Runtime (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **95 / 95** | **0** | **6.24** | **3.45** | **18.77** | **6.09** | **4.38** | **15.86** | **572.5** |
| Control 1: `nop` (Harbor) | 0.0 | 5 / 7 | 2 | — | — | — | — | — | 1.44 | 530.5 |
| Control 2: `standalone-bypass` | 0.0 | 28 / 95 | 14 (incl. anti-bypass) | 49.19 | 31.57 | 84.45 | 30.50 | 36.59 | 7.58 | 545.4 |
| Control 3: `decoupled-ridge` | 0.0 | 29 / 95 | 13 (limb id + 11 regimes) | 42.4–68.7* | 15.4–25.1* | 201.8–383.5* | 28.4–76.9* | 50.3–87.8* | 14.66 | 550.0 |
| Control 4: `strong-competent` (ECG+PPG, 25-pt spline, 2-pass gain, detrend, sub-sample shift) | 0.0 | 45 / 95 | 13 (all 12 regimes + pooled) | 18.97 | 6.94 | 40.63 | 22.20 | 16.47 | 63.71 | 610.9 |
| Control 5: `ultra-competent` (ECG-only L2 warp w/ `s_qrs`, `delta_T`, 2-pass gain) | 0.0 | 39 / 95 | 13 (all 12 regimes + pooled) | 21.80 | 7.03 | 58.28 | 34.38 | 23.61 | 101.25 | 604.4 |

*\*Control 3 aborted `regime_00` due to a hard Einthoven/Goldberger violation after naive post-clamping and failed all 55 metric checks across the remaining 11 regimes.*

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward.txt = 1.0`, `0` Harbor exceptions, `95 / 95` checks passed, verifier runtime `15.855 s` (`verifier.timeout_sec = 600.0 s` = **37.8×** oracle verify time), peak RSS `572.51 MiB` (`< 3072 MiB`).
- **`nop`**: `reward.txt = 0.0`, `0` Harbor exceptions, `5 / 7` checks passed (`2` failed), verifier runtime `1.435 s`.

### Pooled Oracle Headroom (`>= 15%` required on all continuous SLAs)

| Metric | Oracle Pooled | Contract Limit | Headroom (%) | Worst Regime Oracle | Regime Limit | Worst-Regime Headroom (%) |
|---|---:|---:|---:|---:|---:|---:|
| Waveform (µV) | 6.2364 | 11.85 | 47.4% | 8.0514 (`regime_02_single_lead_V2_ppg`) | 16.00 | 49.7% |
| QRS slope (µV/sample) | 3.4494 | 5.12 | 32.6% | 4.6978 (`regime_03_single_lead_V5_gain`) | 8.45 | 44.4% |
| QRS excursion (µV) | 18.7706 | 37.35 | 49.7% | 20.4061 (`regime_03_single_lead_V5_gain`) | 39.30 | 48.1% |
| ST level (µV) | 6.0879 | 15.75 | 61.3% | 7.4103 (`regime_07_extreme_timing_qrs_warp`) | 18.35 | 59.6% |
| T level (µV) | 4.3760 | 7.20 | 39.2% | 5.0095 (`regime_09_contact_transients_motion`) | 8.40 | 40.4% |

### Per-Regime Oracle Performance Summary

| Regime | Waveform (`<=16.00`) | QRS Slope (`<=8.45`) | QRS Exc (`<=39.30`) | ST Level (`<=18.35`) | T Level (`<=8.40`) |
|---|---:|---:|---:|---:|---:|
| `regime_00_baseline_multilead` | 4.25 | 2.24 | 17.32 | 4.64 | 3.61 |
| `regime_01_single_lead_I_ppg` | 6.79 | 3.96 | 17.88 | 5.39 | 4.29 |
| `regime_02_single_lead_V2_ppg` | 8.05 | 4.55 | 17.74 | 6.39 | 4.52 |
| `regime_03_single_lead_V5_gain` | 7.25 | 4.70 | 20.41 | 6.14 | 4.89 |
| `regime_04_heavy_qrs_packet_loss` | 6.00 | 4.11 | 18.27 | 5.60 | 4.02 |
| `regime_05_burst_multichannel_dropout` | 4.93 | 2.60 | 18.42 | 5.45 | 3.91 |
| `regime_06_severe_gain_calibration` | 5.55 | 2.81 | 18.38 | 6.03 | 4.14 |
| `regime_07_extreme_timing_qrs_warp` | 6.41 | 3.27 | 19.70 | 7.41 | 4.67 |
| `regime_08_severe_baseline_and_mains` | 5.60 | 2.85 | 18.29 | 6.22 | 4.18 |
| `regime_09_contact_transients_motion` | 6.37 | 3.02 | 19.00 | 6.43 | 5.01 |
| `regime_10_conduction_shift_st_stress` | 6.30 | 3.08 | 19.67 | 6.64 | 4.53 |
| `regime_11_compound_adversarial` | 7.33 | 4.19 | 20.18 | 6.71 | 4.75 |

## 5. Verdict

All blind pre-checks, integrity/anti-bypass checks, 5 wrong-control discriminations, Docker hygiene checks (`bmebench-b-bme-180-naturemachin-cardiac-health-assess:verify` removed), and native Harbor 0.28.0 double-baseline checks (`oracle = 1.0`, `nop = 0.0`) passed cleanly. Task is **`ready_for_c`**.
