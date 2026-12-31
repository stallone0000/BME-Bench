# Role B Independent Verification Report — `bme-309-medicalimage-phive-a-physics-infor`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `task.toml`, `instruction.md`, `environment/**`, and `PUBLIC-HANDOFF.md`. Zero paper titles, author names, venues, DOIs, arXiv IDs, repository URLs, local usernames, hostnames, internal paths, or mirror URLs found. `environment/LICENSE` retains the anonymous `[Your Name]` placeholder.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU limits (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and works completely offline on CPU.
- **Real-BME-Systems Authenticity**: Confirmed genuine 7T proton brain MRSI (`1H-MRSI`) physics-informed inverse problem anchored in the fixed upstream `core.Decoder` forward model (`lc_met`, `lc_mm`, `model_decoder`, `inputSig`, `process_ens`, 7-metabolite multiplet basis at 298.08 MHz + macromolecule signal + natural cubic B-spline baseline + ensemble uncertainty).
- **Contract Consistency**: Verified every mathematical formula in `CONTRACT.md` (crop indices `301..414`, `L = 114`, spline knots `K in {3, 6, 9, 12}`, physical bounds, all 6 scoring metrics, 12 regimes × 3 patches = 36 graded 16×16 patches, pooled and per-regime limits). Zero ambiguities or contradictions found.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Built independently from `CONTRACT.md` and `environment/` prior to inspecting `solution/`:
- `tests/test.sh`: Executable Harbor 0.28.0 main-container entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, 2-thread BLAS/PyTorch hygiene, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- `tests/fixed/{core.py, interface.py}`: Pristine fixed copies staged alongside `/workspace/{Model.py, engine.py}` in a fresh temporary staging directory (verifying SHA-256 immutability of workspace `core.py` and `interface.py`).
- `tests/worker.py`: Persistent isolated Python 3 worker subprocess communicating over dedicated binary pipe fds (`--in-fd`, `--out-fd`) with captured stdout verified to be 0 bytes, fresh `Engine()` instantiated per call, and anti-bypass instrumentation verifying `issubclass(Model.Encoder_Model, core.Decoder)` and actual instantiation of `Encoder_Model`.
- `tests/grade.py`: Enforces 580s watchdog, `<= 3072 MiB` peak RSS (`VmHWM`), zero spawned child processes (`/proc/<pid>/task/*/children`), clean exit within 10s, 2×2 smoke boundary check, determinism & cross-call statelessness replay check, and all 12 hidden regimes × 3 patches (36 graded 16×16 patches, 128 total checks across 15 families).
- `tests/phantom.py`: Deterministic independent 12-regime 7T MRSI synthetic phantom generator strictly obeying `CONTRACT.md` physical bounds, non-periodic 2D spatial fields (`mode="nearest"`), tissue fractions (`GM`, `focal`, `WM = 1 - GM - focal`), coil sensitivity gain (`[0.7, 1.3]`), smooth spatial + local + focal concentration changes, broad + local `(f, d, p)` field disturbances, shared patch `K in {3, 6, 9, 12}` with adjacent-voxel varying smooth spline baselines, heteroscedastic Gaussian noise, and sparse bilateral gross outlier spikes/bursts.

### Hidden Regimes (12 Regimes × 3 Patches = 36 Graded 16×16 Patches)
| # | Regime | `K` | Primary Clinical / Physical Stress |
|---|---|---:|---|
| 1 | `nominal_gm_wm_k3` | 3 | Healthy cortical/subcortical GM/WM patchwork, moderate B0/phase gradients, 1.5% spikes |
| 2 | `steep_b0_phase_k3` | 3 | Steep B0 shim (`±30 Hz`) & zero-order phase (`±1.05 rad`) with local susceptibility dipoles |
| 3 | `heavy_outliers_k3` | 3 | Heavy sparse gross corruption (3.5% spikes + multi-bin bursts up to ±22σ) + heteroscedastic noise |
| 4 | `labeled_lesion_k6` | 6 | Labeled focal abnormal tissue (`tissue[:,1] > 0`: depressed tNAA, elevated tCho/mIns/MM/decay) |
| 5 | `unlabeled_focal_k6` | 6 | Unlabeled biochemical focal anomaly (`tissue[:,1] == 0`) testing spatial/focal adaptation |
| 6 | `steep_gain_hetero_k6` | 6 | Steep coil sensitivity (`0.72–1.28`) + strongly heteroscedastic `sigma[V]` |
| 7 | `broad_decay_shift_k9` | 9 | Broadened anatomy+position linewidth `d` + `K=9` voxel-varying baseline |
| 8 | `mm_baseline_stress_k9` | 9 | Elevated MM + strong `K=9` voxel-varying baseline testing `B` vs `C` separation |
| 9 | `patch_offset_shift_k9` | 9 | Large unknown patch-level metabolite offsets (`±26%`) + labeled focal contrast |
| 10 | `high_k12_baseline_k12` | 12 | Complex `K=12` multi-lobe voxel-varying baselines + ~2% gross outliers |
| 11 | `compound_pathology_k12` | 12 | Simultaneous labeled lesion + secondary unlabeled focal spot + local field disturbance + `K=12` |
| 12 | `low_tcr_high_contrast_k12` | 12 | Depressed `tCr` + elevated `tCho`/`Tau`/`GSH` + local phase/shift disturbances + `K=12` |

## 3. Wrong-Control Discrimination Matrix (4 Independent Controls)
All control implementations are kept privately in `authoring/bme-309-medicalimage-phive-a-physics-infor/b-controls/`.

| Control | Description | Reward | Checks Passed | Failed Families | Pooled Amp (`<=0.0487`) | Pooled Ratio (`<=0.0600`) | Pooled Field (`<=0.2580`) | Pooled Bg (`<=0.2950`) | Pooled Spec (`<=0.3290`) | Pooled Unc (`<=0.0260`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` (Harbor `nop`) | Untouched starter workspace | **0.0** | 49 / 128 | 14 / 15 | 0.14168 | 0.16713 | 5.13440 | 3.22779 | 6.09312 | 0.09675 |
| `ctrl2_bypass` | Standalone solver bypassing `core.Decoder` / `Encoder_Model` | **0.0** | 48 / 128 | 14 / 15 | 0.12253 | 0.16713 | 5.11576 | 2.91123 | 5.83425 | 0.07783 |
| `ctrl3_pervoxel` | Decoupled per-voxel L2 nonlinear solver (`K=6`, no spatial/robust coupling) | **0.0** | 50 / 128 | 13 / 15 | 0.40991 | 0.44441 | 1.48502 | 2.15583 | 1.48560 | 0.21840 |
| `ctrl4_strong_baseline` | Competent 2-step classical solver (K=12 coarse-to-fine Huber IRLS varpro + AIC across K + tissue regression + 2D Gaussian smoothing + ridge refit + Fisher logvar) | **0.0** | 52 / 128 | 13 / 15 | 0.10467 | 0.13846 | 0.49301 | 0.55026 | 0.49787 | 0.05404 |
| **Harbor `oracle`** | Full joint spatial-spectral Gaussian-process empirical Bayes + robust IRLS + AIC K-selection (`solution/fit.py`, `panel.py`) | **1.0** | **128 / 128** | **0 / 15** | **0.03721** | **0.04698** | **0.19363** | **0.24187** | **0.27523** | **0.01982** |

- `ctrl2_bypass` is additionally rejected by anti-bypass integrity checks (`encoder_model_subclass_of_decoder`, `encoder_model_instantiated`).
- `ctrl4_strong_baseline` passes 100% of integrity and interface/determinism checks, yet fails all 12 hidden regimes and all 6 pooled SLAs (`0.0` overall), confirming strong discrimination against competent 2-step classical heuristics.

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
- **Harbor `oracle`**: `reward = 1.0`, `128/128` passed, `0` Harbor exceptions, verifier runtime `87.64 s` (under concurrent CPU load; `~51–60 s` standalone vs `600 s` `verifier.timeout_sec` -> `6.8×–11.6×` margin, well above `4×`), peak worker RSS `607.8 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `49/128` passed, `0` Harbor exceptions, verifier runtime `5.39 s`, peak worker RSS `529.2 MiB`.

### Oracle Headroom Table
| Metric | Oracle Pooled | Pooled Cap | Pooled Headroom | Oracle Worst Regime | Regime Cap | Worst-Regime Headroom | Worst Regime Name |
|---|---:|---:|---:|---:|---:|---:|---|
| Amplitude | 0.037207 | 0.0487 | **23.6%** | 0.042228 | 0.0530 | **20.3%** | `compound_pathology_k12` |
| Ratio | 0.046984 | 0.0600 | **21.7%** | 0.054163 | 0.0660 | **17.9%** | `low_tcr_high_contrast_k12` |
| Field | 0.193630 | 0.2580 | **24.9%** | 0.222745 | 0.2880 | **22.7%** | `high_k12_baseline_k12` |
| Background | 0.241868 | 0.2950 | **18.0%** | 0.326098 | 0.3580 | **8.9%** | `compound_pathology_k12` |
| Spectrum | 0.275226 | 0.3290 | **16.3%** | 0.322732 | 0.3810 | **15.3%** | `low_tcr_high_contrast_k12` |
| Uncertainty | 0.019817 | 0.0260 | **23.8%** | 0.022354 | 0.0284 | **21.3%** | `compound_pathology_k12` |

All six pooled continuous SLAs lie cleanly in the `16.3%–24.9%` fair oracle headroom band, all 12 regimes pass individually, and all 4 wrong controls fail `0.0`. Status: **`ready_for_c`**.
