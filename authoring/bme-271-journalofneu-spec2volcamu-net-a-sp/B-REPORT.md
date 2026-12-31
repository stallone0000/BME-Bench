# Role B Blind Independent Verification Report — `bme-271-journalofneu-spec2volcamu-net-a-sp`

## 1. Pre-Check & Authenticity Audit
All agent-visible files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/instrument.py`, `environment/model.py`, `environment/smoke.py`, `PUBLIC-HANDOFF.md`) were audited prior to inspecting `solution/`:

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified clean across `instruction.md`, `task.toml`, `environment/**`, and the new `tests/**`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-host thread caps, and copies only public workspace files. `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Confirmed authentic. `environment/instrument.py` embeds the real upstream PyTorch modules (`MultiScaleConv`, `TimeSelfAttention`, `Spatial.forward_corev0` / `selective_scan_fn` 4-way 2D selective-scan Mamba spatial operator) wrapped into fixed neural encoder (`features`) and spatial basis/volume decoder (`maps`, `volumes`). The agent must solve an unsupervised multi-channel spatial-spectral EEG inverse problem (`SpectrogramEncoder.restore`) coupled through `features()` and `maps()` to a noisy hemodynamic EEG-to-BOLD calibration problem (`VolumeDecoder.calibrate`).
- **Contract Clarity**: `CONTRACT.md` is mathematically unambiguous, self-consistent, and specifies exact array shapes, coordinate conventions, physical bounds, float64 scoring formulas (including exact zero-padded `3x3x3` box raw-moment SSIM), and pooled/per-regime limits.

## 2. Independent Verifier Architecture (`tasks/bme-271-journalofneu-spec2volcamu-net-a-sp/tests/`)
Designed and written blindly from `CONTRACT.md` before reading `solution/`:

- **`test.sh`**: Creates `/logs/verifier`, configures single-threaded numerical libraries (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`), cleans temporary directories via `trap cleanup EXIT`, invokes `/tests/run_verifier.py`, and guarantees clean fallback `results.json` + `reward.txt` on any unexpected crash.
- **`worker_stage.py`**: Runs `SpectrogramEncoder.restore` and `VolumeDecoder.calibrate` in **two separate persistent Python child processes** communicating over dedicated binary pipe FDs while capturing child `stdout` separately to enforce strict stdout silence. Marks every input NumPy array read-only (`flags.writeable = False`), enforces return dtype (`float32`/`float64`), exact shape, finiteness, and physical bounds (`[-2, 2]` and `[-4, 4]`), converts outputs to `float64` before the next stage, and reports process `VmHWM`.
- **`workloads.py`**: Deterministic synthetic biomedical phantom generator producing **12 hidden acquisition regimes × 10 independent subjects each** (`N=144`, `M=48`, 96 query epochs; 120 graded subjects total) plus boundary/determinism subjects (`N=24, M=10` and `N=48, M=16`). Every subject models subject-specific brain masks and 6 cortical regions passed through `maps(atlas, mask)`, nonnegative scalp lead fields, unit-peak Gaussian nominal spectra with fixed per-subject spectral peak shifts `delta_r in [-1, 1]`, smooth background + localized positive/negative neural modulations passed through `features(A, spectra)`, physiological double-Gaussian regional HRFs (positive peak 6.5–13.5 s, smaller negative rebound at longer lags, no intercept), overlapping rank-1 coherent emissions with nonstationary intermittent variance, sensor-specific broadband offsets, heteroscedastic noise, unmarked high-energy transients, full-epoch electrode losses (`NaN`), and BOLD calibration volumes corrupted by spatial noise, per-epoch common tissue offsets, and occasional large regional outliers.
- **`metrics.py`**: Exact `float64` implementations of `Source`, `Volume`, `Structure` (exact zero-padded 3×3×3 box raw-moment `1 - SSIM`), `Active` (`|B| >= 0.5`), and `Quiet` (`|B| <= 0.04`) over query epochs only.
- **`run_verifier.py`**: Runs the trusted outer cascade (`features`, `maps`, `volumes`) in the parent verifier process and organizes **24 mandatory hidden checks across 9 families**:
  1. `integrity_and_anti_bypass` (3 cases): `instrument_exact_bytes` (SHA-256), `model_ast_enclosing_structure` (AST equality outside `restore`/`calibrate`), `upstream_cascade_equivalence` (verifies `model.Reconstruction()` calls genuine `instrument.{features,maps,volumes}` once each and matches split workers).
  2. `interface_determinism_isolation` (4 cases): `small_epoch_boundary_contract` (`N=24, M=10`), `determinism_and_no_cross_subject_state` (`A -> B -> A` across same persistent workers), `silent_stdout_and_readonly_interface`, `memory_budget_under_3gib` (sum of `VmHWM <= 3072 MiB`).
  3. `baseline_and_spectral_shift` (2 regimes): `R01_nominal_multimodal`, `R02_strong_spectral_shift` (`|delta_r| in [0.65, 1.00]`).
  4. `coherent_emissions` (2 regimes): `R03_overlapping_coherent_emissions` (4 overlapping nonstationary emissions), `R04_high_rank_nonstationary_drift` (5 emissions, 10x variance modulation).
  5. `sensor_faults_and_transients` (2 regimes): `R05_heavy_electrode_loss` (21% full-epoch NaN drops), `R06_severe_transients_and_broadband` (strong broadband offsets, 4.5x heteroscedasticity, 3.6% high-energy spikes).
  6. `calibration_corruptions` (2 regimes): `R07_calibration_regional_outliers` (16% large regional BOLD corruptions), `R08_calibration_common_offsets_and_noise` (large global tissue offsets + correlated spatial BOLD noise).
  7. `hemodynamic_and_anatomical_diversity` (2 regimes): `R09_diverse_hrf_dynamics`, `R10_high_overlap_anatomy_and_quiet_contrast`.
  8. `combined_stress` (2 regimes): `R11_combined_eeg_and_bold_stress`, `R12_adversarial_nonstationary_shift` (nonstationary artifact variance shift between calibration and query epochs).
  9. `pooled_contract_slas` (5 cases): pooled arithmetic means across all 12 regimes checked against exact `CONTRACT.md` pooled bounds.

## 3. Wrong-Control Discrimination Matrix
Six independent wrong controls (stored privately in `authoring/bme-271-journalofneu-spec2volcamu-net-a-sp/b-controls/`) were executed through the exact frozen `/tests/test.sh` inside Docker (`--cpus=2`):

| Control | Description | Reward | Passed / Total | Failed Regimes | Source (<=0.250) | Volume (<=0.192) | Structure (<=0.0205) | Active (<=0.126) | Quiet (<=0.081) | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nop` | Untouched starter `model.py` (`NotImplementedError`) | **0.0** | 4 / 24 | 12 / 12 | — | — | — | — | — | 6.8 s |
| `standalone_bypass` | Modifies `forward` methods to bypass `instrument.py` | **0.0** | 1 / 2 (aborted at AST check) | — | — | — | — | — | — | 1.0 s |
| `decoupled_naive` | Zero-filled NaNs, unweighted OLS on nominal spectra, naive OLS BOLD calibration | **0.0** | 7 / 24 | 12 / 12 | 2.0678 | 1.3637 | 0.4996 | 0.8450 | 0.5626 | 25.6 s |
| `strong_competent_baseline` | Bug-free classical solver: strict NaN masking, exact Schur broadband removal, heteroscedastic Huber IRLS WLS, tissue-offset unmixing + smooth Huber HRF (no shift/coherent subspace) | **0.0** | 7 / 24 | 12 / 12 | 1.1424 | 0.7604 | 0.2981 | 0.5352 | 0.2754 | 36.1 s |
| `strong_shift_no_coh` | Strong classical solver + per-region spectral shift `delta_r` optimization + Tukey smooth HRF (no coherent emission subspace removal) | **0.0** | 7 / 24 | 12 / 12 | 1.2610 | 0.7485 | 0.2947 | 0.5528 | 0.2549 | 41.3 s |
| `good_restore_naive_calibrate` | Full shift-guarded coherent-subspace `restore` (passes `Source=0.188`) paired with naive OLS/Ridge `calibrate` (no tissue offset / outlier robustness) | **0.0** | 8 / 24 | 12 / 12 | **0.1880** (pass) | 0.6118 | 0.1999 | 0.3743 | 0.1715 | 92.4 s |

Every single wrong control failed `0.0`, including strong classical baselines and stage-specific ablations failing all 12/12 hidden regimes and 4–5 pooled metrics.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed via `harbor run -e docker`:

- **`oracle`**: `reward.txt = 1.0`, `24 / 24` cases passed, `0` Harbor exceptions, verifier runtime **`38.1 s`** (`15.7x` headroom under `verifier.timeout_sec = 600.0`), total peak RSS **`1574.7 MiB`** (`<= 3072 MiB`), `0` stdout bytes, `0.00e+00` determinism and cascade diffs.
- **`nop`**: `reward.txt = 0.0`, `4 / 24` cases passed, `0` Harbor exceptions, verifier runtime **`5.2 s`**.

### Oracle Quantitative Headroom Table (120 Hidden Subjects)

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Max-Regime Oracle (Regime) | Regime Limit | Max-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Source** | 0.1525 | 0.2500 | **+39.0%** | 0.1914 (`R12`) | 0.2940 | **+34.9%** |
| **Volume** | 0.1181 | 0.1920 | **+38.5%** | 0.1469 (`R12`) | 0.2300 | **+36.1%** |
| **Structure** | 0.01516 | 0.02050 | **+26.0%** | 0.02326 (`R12`) | 0.02830 | **+17.8%** |
| **Active** | 0.0788 | 0.1260 | **+37.5%** | 0.0990 (`R12`) | 0.1550 | **+36.1%** |
| **Quiet** | 0.0446 | 0.0810 | **+44.9%** | 0.0554 (`R12`) | 0.0950 | **+41.7%** |

All five metrics clear both pooled and per-regime bounds with `17.8%–44.9%` fair headroom (binding axis `Structure` on `R12` at `+17.8%`, squarely inside the `15%–24%` sweet spot).

### Calibration Note
On the first blind pass against `oracle`, `oracle` cleared all integrity/interface checks and achieved `+45.8%` pooled headroom on `Source`, but failed `R09`–`R12` on `Structure`/`Volume`. Post-hoc inspection showed our initial `_make_hrf()` normalized by `sum(abs(h))` with an overly large negative rebound (`c` up to `0.48` over width `4.2`), making the negative undershoot area nearly equal to the positive lobe area and depressing the positive lobe integral to `0.39–0.51`. Correcting `_make_hrf()` to a physiological HRF with unit-integral positive lobe, a genuinely smaller negative rebound lobe (`10%–24%` of peak), and gain in `[0.78, 1.22]` resolved the discrepancy cleanly while preserving 100% rejection across all 6 wrong controls.

## 5. Verdict
`ready_for_c` — Task `bme-271-journalofneu-spec2volcamu-net-a-sp` passes all Role B blind verification, anti-bypass, discrimination, anonymity, resource-hygiene, and native Harbor double-baseline requirements.
