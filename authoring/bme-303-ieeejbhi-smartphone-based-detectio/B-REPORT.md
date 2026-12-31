# Role B Blind Independent Grader Report — `bme-303-ieeejbhi-smartphone-based-detectio`

## Executive Verdict: `ready_for_c`

Following Role A's repair of `environment/CONTRACT.md`, `solution/recover.txt`, and `solution/estimate.txt`, the task passes **all** blind independent Role B checks:
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero matches across all 18 files in `tasks/bme-303-ieeejbhi-smartphone-based-detectio/`. All 11 public file SHA-256 hashes match `PUBLIC-HANDOFF.md` identically.
- **Docker & Base Image**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, preserves default root user, sets 2-thread env vars, and maintains `/opt/reference/` as the immutable measurement reference.
- **Real-BME-Systems Authenticity**: Authentic coupled dual-microphone smartphone chest auscultation interference cancellation (time-varying multipath room channel with lung-sound leakage into the ambient mic) + event-free directional feature-transfer moment estimation built directly on the upstream `Recording` (`util/dataset.py`), `generate_fbank` (`util/utils.py`), and `FrequencyTransfer` (`models/ast_ftms.py`) pipeline.
- **Independent Fresh-Seed Verification**: To guarantee zero overfitting to any prior verification seed, Role B rotated the hidden synthetic suite in `tests/synth_suite.py` to a brand-new independent master seed (`MASTER_SEED = 20260917`), enforced literal singleton-dimension `Recording.align` reference calls in `tests/verify_bme303.py`, and stripped `/tests` from `sys.path` inside `tests/worker_runner.py` before freezing `tests/`.
- **Native Harbor 0.28.0 Double Baseline**:
  - **`oracle`**: **`1.0`** (`86 / 86` checks passed, `0` Harbor exceptions, `70.10 s` verify runtime vs `600.0 s` timeout = **`8.56×`** headroom, `613.6 MiB` peak RSS vs `3072 MiB` limit).
  - **`nop`**: **`0.0`** (`5 / 86` checks passed, `0` Harbor exceptions, `59.38 s` verify runtime).
- **Adversarial Discrimination Controls**: **`5 / 5` independent wrong controls failed `0.0`** (including a very strong classical DSP baseline `ctrl5_very_strong_classical` with exact algebraic lung-leakage elimination `z = x1 - alpha * x0`, burst gating, short-window 13-tap regularized WLS, and STFT tonal/transient median separation + normative `features()` recomputation, which still scored `8 / 86` and failed all 6 pooled SLAs and all 12 regimes by `2.1×–6.3×`).

---

## 1. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

- **Files**: `tests/test.sh` (`+x`), `tests/verify_bme303.py`, `tests/worker_runner.py`, `tests/synth_suite.py` (`MASTER_SEED = 20260917`).
- **Isolation & Anti-Bypass**:
  - Evaluates candidate code strictly in an isolated persistent Python worker subprocess (`worker_runner.py`) with `/tests` removed from `sys.path`, subprocess creation (`subprocess.Popen`, `os.system`, `os.fork`, `os.posix_spawn`, `multiprocessing.Process`) blocked during `pipeline.process`, stdout redirected, per-clip 30 s timeout, and peak `VmHWM <= 3072 MiB`.
  - Verifies SHA-256 of all 6 immutable starter files under `/opt/reference` and 4 fixed files under `/workspace` (`pipeline.py`, `util/utils.py`, `util/__init__.py`, `models/__init__.py`).
  - Verifies Python AST + signatures of `Recording` (`resample_audio`, `butter_lowpass_filter`, `align` unchanged; `recover` executable AST changed) and `FrequencyTransfer` (`__init__`, `forward` unchanged; `estimate` executable AST changed).
  - Re-runs 1 probe clip per regime (`12` clips) in **reverse order** inside a fresh worker (`max |diff| <= 1e-8` on `wave`, `location`, `scale`) plus an isolated single-clip **pure-quiet minimum-gain boundary probe** (`E=0`, no events, `g=0.01`, `alpha=0.12`, sensor SD `0.002`).
- **16 Hidden Families (`86` mandatory checks total)**:
  1. `integrity_and_contract` (4 checks): `/opt/reference` hashes, fixed `/workspace` hashes, `Recording` AST/signature, `FrequencyTransfer` AST/signature.
  2. `determinism_and_resources` (4 checks): `192/192` finite/shape/bounds validity, `192/192` full-length Euclidean norm ratio in `[0.70, 1.30]`, reversed-order determinism (`<= 1e-8`) + boundary probe, peak `VmHWM <= 3072 MiB`.
  3. `pooled_waveform_slas` (4 checks): Pooled means for Wheeze (`<= 0.0262`), Crackle (`<= 0.0286`), Interference (`<= 0.0618`), Quiet (`<= 0.0111`).
  4. `pooled_transfer_slas` (2 checks): Pooled means for Spectral Offset (`<= 0.0599`) and Modulation Error (`<= 0.0410`).
  5–16. `regime_R01_nominal_balanced` through `regime_R12_full_clinical_stress` (`12` regimes × `6` metrics = `72` checks; `16` clips/regime = `192` total clips spanning all four event categories in every regime):
     - `R01_nominal_balanced`: moderate leakage (`0.08–0.16`), 2–3 echoes (`<= 8` lags), slow modulation (`0.4–2.5 Hz`).
     - `R02_high_lung_leakage`: leakage `0.22–0.31`.
     - `R03_fast_channel_modulation`: channel modulation `4.5–10.5 Hz`, direct swing `0.14–0.24`.
     - `R04_dense_long_multipath`: 4–5 mixed-polarity reflections up to full `3 ms` (`1..12` samples).
     - `R05_severe_voiced_interference`: strong voiced speech bursts (`level 5.5–8.5`, voiced ratio `0.75–0.92`) overlapping wheezes.
     - `R06_broadband_friction_bursts`: strong friction bursts (`level 5.0–8.0`) + heavy HF noise (`0.20–0.45`).
     - `R07_sustained_harmonic_wheezes`: sustained (`1.25–2.05 s`) drifting harmonic wheezes (`85%` harmonic).
     - `R08_dense_coarse_crackles`: dense 10–16 crackle trains (`amp 1.40–2.40`).
     - `R09_low_gain_high_hf_noise`: minimum common gain (`0.010–0.016`) + elevated contact rustle (`0.006–0.013`), sensor (`0.003–0.007`), and HF noise (`0.25–0.55`).
     - `R10_high_gain_strong_cardiac`: maximum gain (`0.038–0.050`) + strong cardiac motion (`0.32–0.48`) + deep breathing (`0.72–0.90`).
     - `R11_combined_leakage_fast_mod`: coupled high leakage (`0.20–0.29`) + fast modulation (`3.5–9.5 Hz`) + lags up to 12.
     - `R12_full_clinical_stress`: simultaneous harmonic wheezes, dense crackles, voiced+friction bursts, high leakage, and fast multipath up to 12 samples.

---

## 2. Wrong Controls & Native Harbor 0.28.0 Double Baseline Matrix

All wrong controls are kept privately in `authoring/bme-303-ieeejbhi-smartphone-based-detectio/b-controls/` and executed in isolated `--rm --cpus=2` containers against the frozen hidden verifier (`MASTER_SEED = 20260917`). `oracle` and `nop` were executed via native `harbor run -e docker`.

| Run / Control | Reward | Passed / Total | Verify Time (s) | Peak RSS (MiB) | Failure Summary |
|---|---:|---:|---:|---:|---|
| **Harbor `nop`** (`ctrl1_nop`) | **0.0** | 5 / 86 | 59.38 | 585.2 | 0 Harbor exceptions; fails AST edits, norm ratios, all 6 pooled & 12 regime SLAs |
| `ctrl2_bypass` | **0.0** | 6 / 86 | 49.62 | 584.2 | Direct `::12` decimation + source-moment copy; fails all 6 pooled & 12 regime SLAs |
| `ctrl3_static` | **0.0** | 6 / 86 | 67.21 | 585.1 | Static 13-tap Wiener FIR + naive median/MAD; fails all 6 pooled & 12 regime SLAs |
| `ctrl4_strong_baseline` | **0.0** | 8 / 86 | 62.35 | 584.7 | Quiet-gated `alpha` + 160 ms Hann block 13-tap Wiener + 2D mel outlier inpainting; fails all 6 pooled & 12 regime SLAs |
| `ctrl5_very_strong_classical` | **0.0** | 8 / 86 | 74.88 | 587.1 | Algebraic leakage-free `z = x1 - alpha * x0` + burst gating + 80 ms Hann 13-tap WLS + STFT tonal/transient median separation + normative `features()`; fails all 6 pooled & 12 regime SLAs |
| **Harbor `oracle`** | **1.0** | **86 / 86** | **70.10** | **613.6** | **0 Harbor exceptions; passes 100% of integrity, determinism, boundary, norm, pooled, and regime checks** |

---

## 3. Exact Quantitative Metrics & Oracle Headroom Table (`MASTER_SEED = 20260917`)

| Metric | Pooled Ceiling | Regime Ceiling | `ctrl4_strong_baseline` Pooled (Worst) | `ctrl5_very_strong_classical` Pooled (Worst) | **Harbor `oracle` Pooled (Headroom)** | **Harbor `oracle` Worst Regime (Headroom)** |
|---|---:|---:|---:|---:|---:|---:|
| Wheeze preservation | 0.0262 | 0.0520 | 0.16589 (0.29795) | 0.11480 (0.19027) | **0.019740 (+24.7%)** | **0.030306 (+41.7%, R09)** |
| Crackle preservation | 0.0286 | 0.0580 | 0.15212 (0.29511) | 0.10882 (0.20043) | **0.019586 (+31.5%)** | **0.045122 (+22.2%, R11)** |
| Interference rejection | 0.0618 | 0.0975 | 0.34526 (0.58537) | 0.26391 (0.36587) | **0.043019 (+30.4%)** | **0.063426 (+34.9%, R12)** |
| Quiet fidelity | 0.0111 | 0.0143 | 0.07575 (0.13293) | 0.02323 (0.02738) | **0.008800 (+20.7%)** | **0.012459 (+12.9%, R09)** |
| Spectral offset | 0.0599 | 0.1000 | 0.53027 (0.84556) | 0.37977 (0.68825) | **0.047969 (+19.9%)** | **0.073141 (+26.9%, R07)** |
| Modulation error | 0.0410 | 0.0625 | 0.25848 (0.48524) | 0.22408 (0.43691) | **0.033700 (+17.8%)** | **0.052857 (+15.4%, R11)** |

### Key Headroom & Runtime Observations
- Every pooled metric sits squarely in the fair **`+17.8%` to `+31.5%`** oracle headroom sweet spot on the fresh unseen seed `20260917` (binding axes: Modulation error `+17.8%`, Spectral offset `+19.9%`, Quiet fidelity `+20.7%`, Wheeze preservation `+24.7%`).
- Every regime ceiling passes across all 12 regimes with `+12.9%` to `+41.7%` headroom (the tightest regime is `R09_low_gain_high_hf_noise` quiet fidelity at `0.012459 / 0.0143`, governed by the irreducible unshared contact rustle `0.006–0.013` and sensor noise `0.003–0.007`).
- `verifier.timeout_sec = 600.0 s` provides **`8.56×`** headroom over the `70.10 s` oracle verification runtime (`>= 4×` required).
- Peak memory is `613.6 MiB` (`20%` of the `3072 MiB` budget).
- Temporary verification Docker image `bmebench-b-bme-303-ieeejbhi-smartphone-based-detectio:verify` has been removed and zero orphaned containers remain.
