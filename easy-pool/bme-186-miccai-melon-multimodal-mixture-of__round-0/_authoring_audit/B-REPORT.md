# Role B Independent Verifier Report — `bme-186-miccai-melon-multimodal-mixture-of`

## 1. Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict Blind Independence**: Designed, calibrated, and froze the complete hidden verifier (`tests/test.sh` + `tests/verify_monitor.py`) and all 5 independent wrong controls strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without reading `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Docker & Base Image Compliance**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, retains default root user, sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and disables CUDA (`CUDA_VISIBLE_DEVICES=""`).
- **Real-BME-Systems Authenticity**: Confirmed authentic upstream GPLv3 multimodal mixture-of-experts wrist actigraphy monitor (`experts.py`, `readout.py`, `preprocess.py`, `model.py`) requiring coupled mechanical bed-vibration cancellation (12-channel lagged + nonlinear time-varying piecewise-linear transfer across 7 knots), unflagged electronic transient rejection, 1–5 sample packet-loss imputation, adaptive quiet/active denoising, exact float64 temporal/spectral view alignment, and whole-shift frozen `readout.Fusion` inference.
- **Contract Clarity**: `CONTRACT.md` specifies unambiguous mathematical definitions, array tolerances (`A <= 1e-7`, `D <= 1e-5`, `P <= 2e-6`), norm bounds (`[0.25, 2.5] g`), runtime entry-point requirements, and 6 quantitative mean/individual ceilings across 12 hidden regimes.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- `tasks/bme-186-miccai-melon-multimodal-mixture-of/tests/test.sh` (`chmod +x`): Harbor 0.28.0 main-container runner with `mkdir -p /logs/verifier`, `trap cleanup EXIT`, 2-thread CPU caps, `timeout -k 10 540`, and crash-safe fallback JSON/reward emission.
- `tasks/bme-186-miccai-melon-multimodal-mixture-of/tests/verify_monitor.py`: Fully offline, deterministic (fixed per-regime RNG seeds `9199`, `9300–9311`), zero pre-computed workspace reliance, **23 total hidden checks** across **8 families** (`integrity_and_contract`, 6 distinct adversarial biomedical signal families covering 12 shifts of `B=24, N=7200`, and `aggregate_mean_ceilings`):
  1. **`integrity_and_contract` (5 checks)**:
     - `frozen_files_sha256`: Byte-exact SHA-256 verification of `/workspace/experts.py` and `/workspace/readout.py`, plus runtime `Fusion.state_dict()` immutability hash check.
     - `module_import_and_init`: Clean fresh import and single `model.Monitor().eval()` instantiation.
     - `probe_edge_and_contract`: `(B=2, N=2400)` probe shift testing extreme elevation (`arcsin` clipping), runtime entry-point instrumentation (`preprocess.restore` called once returning `X`, `compute_window_features` >=1, `create_spectrogram` >=1, `readout.Fusion.forward` called in eval mode on full CPU `float32` tensors `(B, M, 5)` and `(B, M, 33, 36)` with exact float64 output match), norm bounds `[0.25, 2.5] g`, and exact view/score recomputation consistency.
     - `determinism_and_statelessness`: Re-evaluates the exact same `(B=2, N=2400)` probe shift on the same `Monitor().eval()` instance *after* all 12 hidden regimes and asserts `max_abs <= 1e-12` across `(X, A, D, P)`, preventing cross-call state/calibration leakage.
     - `memory_budget_under_3gib`: Verifies peak RSS (`VmHWM` / `ru_maxrss`) `<= 3072 MiB`.
  2. **`coupling_drift_and_nonlinearity` (2 regimes)**:
     - `regime_01_rapid_coupling_drift`: Large continuous linear drift of all 12 transfer gains across the 7 knots (`0, 1200, ..., 7200`) under strong broadband + tonal bed vibration.
     - `regime_02_strong_nonlinear_shocks`: Large nonlinear transfer gains (`R * |R| / 0.1`) excited by repeated damped bed shocks (`~0.35 g`).
  3. **`spectral_overlap_and_harmonics` (2 regimes)**:
     - `regime_03_inband_drifting_tones`: Three drifting narrowband bed tones sweeping `0.45–2.9 Hz` (directly overlapping wrist cadence) with strong multi-lag (`t, t-1, t-2`) coupling.
     - `regime_04_high_cadence_2nd_harmonic`: High-cadence active motion (`1.2–2.65 Hz`) with prominent second harmonic (`2.4–5.3 Hz`).
  4. **`telemetry_dropouts_and_glitches` (2 regimes)**:
     - `regime_05_dense_long_dropouts`: Dense 1–5 sample contiguous `NaN` packet losses heavily weighted toward 3–5 sample runs during active bouts.
     - `regime_06_clustered_glitches_dropouts`: Dense unflagged `0.08–0.48 g` disturbances including adjacent 2–3 sample clusters and disturbances bordering `NaN` dropout boundaries.
  5. **`noise_floor_and_quiet_sensitivity` (2 regimes)**:
     - `regime_07_high_read_noise`: Elevated white Gaussian read noise (`0.0040 g`) testing the quiet-noise vs active-fidelity tradeoff.
     - `regime_08_quiet_dominant_transport`: Mostly resting patient (~62% quiet) exposed to intense bed transport vibration and shocks.
  6. **`posture_and_orientation_shifts` (2 regimes)**:
     - `regime_09_rapid_posture_extreme_elev`: Rapid smooth posture transitions with near-vertical `|x/vm| ~ 0.84–0.94` (steep `arcsin` sensitivity).
     - `regime_10_heterogeneous_bursts`: Strong cross-burst heterogeneity across rest, moderate, and vigorous bursts exercising whole-shift `Fusion` cross-attention.
  7. **`coupled_adversarial_stress` (2 regimes)**:
     - `regime_11_correlated_witness_drift`: Partially collinear 3-axis witness vibration with drifting nonlinear transfer gains.
     - `regime_12_full_combined_stress`: Simultaneous stress across all coupling, shock, tonal, dropout, adjacent-glitch, and elevated-noise (`0.0033 g`) mechanisms.
  8. **`aggregate_mean_ceilings` (6 checks)**: Unweighted arithmetic means across all 12 shifts against `CONTRACT.md` mean ceilings.

## 3. Wrong-Control Discrimination Matrix (5 Controls, All Failed `0.0`)

Private control scripts are stored in `authoring/bme-186-miccai-melon-multimodal-mixture-of/b-controls/`.

| Control | Description | Reward | Cases Passed | Regimes Passed | Mean Ceilings Passed | Key Failure Modes |
|---|---|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `3 / 23` | `0 / 12` | `0 / 6` | `NotImplementedError` in `preprocess.restore` |
| `ctrl2_bypass` | Standalone inline `model.py` bypassing `preprocess.*` + per-burst `Fusion` | `0.0` | `3 / 23` | `0 / 12` | `0 / 6` | Caught by runtime instrumentation + whole-shift `Fusion` shape & `P` consistency |
| `ctrl3_naive` | Exact views/Fusion + static 9-ch linear OLS + linear gap fill + 5 Hz lowpass | `0.0` | `5 / 23` | `0 / 12` | `0 / 6` | Fails all 6 means & all 12 regimes (`quiet=0.0138`, `D=9.71 dB`, `P=0.117`) |
| `ctrl4_strong_baseline` | Exact views/Fusion + **full 84-param piecewise-linear 12-ch Huber IRLS** + Hampel + cubic spline + 4.5 Hz Butterworth | `0.0` | `6 / 23` | `0 / 12` | `1 / 6` | Fails 5/6 means (`quiet=0.00209`, `active_diff=0.00267`, `A=0.0307`, `D=2.86 dB`, `P=0.00593`) and all 12 regimes |
| `ctrl5_pwconst_wiener` | Exact views/Fusion + 12-ch piecewise-constant per-minute IRLS + glitch rejection + **adaptive STFT Wiener denoiser** | `0.0` | `6 / 23` | `0 / 12` | `1 / 6` | Fails 5/6 means (`quiet=0.00428`, `active_diff=0.00525`, `A=0.0737`, `D=5.16 dB`, `P=0.0201`) and all 12 regimes |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`) & Headroom Table

- **Harbor `oracle`**: `reward.txt = 1.0`, `23 / 23` checks passed, `0` Harbor exceptions, verifier elapsed time **`20.22 s`** (total Harbor job `38 s`, `verifier.timeout_sec = 600.0 s` = **`29.7×`** oracle verify time), peak RSS **`779.2 MiB`** (`< 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `3 / 23` checks passed, `0` Harbor exceptions, verifier elapsed time `3.29 s` (total Harbor job `21 s`), peak RSS `614.07 MiB`.

| Metric | Mean Ceiling | Oracle Mean | Mean Headroom | Indiv Ceiling | Oracle Max Shift | Indiv Headroom | Strong Baseline (`ctrl4`) Mean / Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `quiet_rms` (g) | `0.00168` | `0.0010405` | `+38.07%` | `0.00189` | `0.0013573` | `+28.19%` | `0.0020887` / `0.0027429` (FAIL) |
| `active_diff_rms` (g/sample) | `0.00248` | `0.0015453` | `+37.69%` | `0.00327` | `0.0021927` | `+32.94%` | `0.0026746` / `0.0049445` (FAIL) |
| `lost_rms` (g) | `0.00770` | `0.0038500` | `+50.00%` | `0.01170` | `0.0049958` | `+57.30%` | `0.0076447` / `0.0101403` (PASS) |
| `A_mae_scaled` | `0.02500` | `0.0156005` | `+37.60%` | `0.02990` | `0.0225907` | `+24.45%` | `0.0306676` / `0.0396960` (FAIL) |
| `D_rms_clipped` (dB) | `1.860` | `1.26243` | `+32.13%` | `1.970` | `1.57136` | `+20.24%` | `2.86362` / `3.66615` (FAIL) |
| `P_mae` | `0.00216` | `0.0015547` | `+28.02%` | `0.00296` | `0.0020414` | `+31.03%` | `0.0059271` / `0.0090637` (FAIL) |

Every continuous SLA has **`>= 20.2%` individual headroom** and **`>= 28.0%` mean headroom** for the oracle, while every strong classical/partial baseline fails decisively across 5/6 metrics and all 12 regimes. Status: **`ready_for_c`**.
