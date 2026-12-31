# Role B Blind Independent Verification Report — `bme-314-miccai-no-image-no-problem-end-to`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Provenance**: Audited all 9 public files (`instruction.md`, `task.toml`, `environment/*`) and all Role B hidden test files (`tests/*`). Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal storage paths, or mirror URLs appear anywhere in `tasks/bme-314-miccai-no-image-no-problem-end-to/`. All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. No symlinks or archives exist in the task tree.
- **Container & Harbor Configuration**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64` and retains default root user. `environment/docker-compose.yaml` matches the single-container GB10 GPU template (`gpus = 1`, `cpus = 2`, `memory_mb = 4096`).
- **Real-BME-Systems Authenticity**: Verified authentic GPU-accelerated cardiac cine MRI k-space multi-task inverse problem directly integrating the upstream `PatchEmbed` line tokenizer (`encoder.tokenize`), orthonormal centered 2D MRI Fourier operators (`operators.fft2c_mri` / `ifft2c_mri`), and cross-modal cyclic motion alignment (`CLIPLoss` formulation). Not a toy JSONL puzzle or generic `model.fit()` benchmark.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
Constructed blind from `environment/CONTRACT.md` prior to inspecting `solution/`:
- `tests/cine_generator.py`: Completely independent deterministic (`master_seed = 20261231`) 12-regime cardiac cine k-space phantom generator producing 24 independent batches (`12 regimes × 2 consecutive batches × 40 subjects = 960 subjects`, `15,360` 2D planes of shape `(40, 2, 8, 32, 32)`).
  - Models smooth noncircular endocardial/epicardial contours (`m=2,3` harmonics + local `m=1,2` wall thickness asymmetry), area-preserving systolic wall thickening, differential basal-to-apical twist, 2-harmonic asymmetric cardiac contraction with subject-specific periodic time origin, basal-to-apical slice taper and center shift, cyclic in-plane displacement, first-order normal-distance `erf` partial volume (~1 pixel), unknown contrast around `0.43`, gain around nominal `1.0`, smooth log-quadratic spatial receive bias, smooth quadratic background phase with spatial gradients and cyclic+linear temporal phase drift, variable-density phase-encoding sampling (`4` to `8` lines per plane, columns `15..17` always acquired), additive complex Gaussian noise, and coherent phase+slope faults on peripheral acquired lines.
  - Verifies exact 4-connected anatomical invariants on every generated reference plane.
- `tests/grader_worker.py`: Single-process GPU inference & evaluation worker enforcing deterministic PyTorch algorithms (`torch.use_deterministic_algorithms(True)`), disabled cuDNN/matmul TF32, and `<= 2` CPU threads.
  - **Anti-Bypass & Integrity Checks**: Byte-exact SHA-256 verification of `/workspace/operators.py` and the 664-byte prefix of `/workspace/encoder.py` before `def encode(`, runtime identity and bytecode (`__code__`) non-mutation checks on `operators.{PatchEmbed, fft2c_mri, ifft2c_mri, CLIPLoss}` and `encoder.tokenize` after every batch, CUDA usage verification, and a 25th determinism & statelessness re-evaluation of Regime 0 Batch 0 after all 24 batches.
  - **Exact Hard Constraints**: Exact schema/dtype/finiteness/CUDA/dense-strided checks, `0 <= p <= q <= 1`, and exact per-plane 4-connected topology checks across all `15,360` planes (nonempty `C` and `E`, zero border contact, every 4-neighbor of `C` in `E`, exactly one 4-connected component each).
  - **Resource Budgets**: Peak PyTorch CUDA reservation `<= 2 GiB`, peak `VmHWM + peak_cuda_reserved <= 3 GiB`, execution wall-time `<= 550 s` (hard outer `timeout -k 10 550` in `tests/test.sh`).
- `tests/test.sh`: Clean `trap cleanup EXIT` wrapper handling crashes/timeouts cleanly and writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 23/23 mandatory checks pass, else `0.0`).

### Hidden Adversarial Families & Regimes (12 Regimes, 11 Clinical/Physical Stress Families + 4 System/SLA Families)
| Regime | Family | Lines/Plane | Primary Stress |
|---|---|---:|---|
| `R01_baseline_cine` | `nominal_cine` | 6 | Nominal clinical LV cine |
| `R02_high_accel_4line` | `extreme_undersampling` | 4 | Maximum 8x phase-encode undersampling |
| `R03_severe_bias_contrast` | `bias_contrast_shift` | 6 | Strong log-quadratic receive bias + wide contrast/gain shift |
| `R04_strong_phase_drift` | `complex_phase_drift` | 6 | High phase gradient, quadratic curvature, and temporal drift |
| `R05_line_phase_faults` | `peripheral_line_faults` | 8 | 24% peripheral line coherent phase + readout-slope corruption |
| `R06_hypertrophic_thick_wall` | `pathology_morphology` | 6 | Hypertrophic thick myocardium, smaller cavity, asymmetric wall |
| `R07_dilated_thin_wall` | `pathology_morphology` | 7 | Dilated large cavity, thin wall, reduced contraction |
| `R08_strong_twist_motion` | `kinematic_motion_stress` | 6 | Large cyclic translation, basal-apical torsion, asymmetric waveform |
| `R09_noncircular_taper` | `geometry_taper_stress` | 5 | High m=2,3 noncircularity, steep slice taper, inter-slice shift |
| `R10_noisy_5line` | `low_snr_undersampling` | 5 | Elevated additive complex Gaussian noise at 6.4x acceleration |
| `R11_compound_phase_fault_5line` | `compound_acquisition_stress` | 5 | Joint 5-line undersampling + noise + phase curvature/drift + 17% faults |
| `R12_compound_clinical_stress` | `compound_clinical_stress` | 4 | Joint 4-line 8x acceleration + twist/motion + bias/phase/fault stress |

## 3. Independent Discrimination Controls (`authoring/.../b-controls/`)
All 5 independent wrong controls were executed against the frozen hidden verifier and scored `0.0`:

| Control | Description | Reward | Cases (Pass/Fail) | Pooled Cavity | Pooled Myo | Pooled Vol (mL) | Pooled dVol | Pooled k-Rel | Pooled Motion |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | 2 / 10 | — | — | — | — | — | — |
| `ctrl2_bypass` | Modified `encoder.py` prefix + runtime `fft2c_mri` monkey-patch | `0.0` | 0 / 1 | — | — | — | — | — | — |
| `ctrl3_decoupled_naive` | Framewise zero-filled IFFT magnitude + circular contour fit | `0.0` | 5 / 18 | 0.12214 | 0.20618 | 2.9857 | 1.2725 | 1.0000 | 1.7647 |
| `ctrl4_strong_competent_baseline` | GPU k-t x-f compressed sensing + Huber-robust peripheral POCS + bias-corrected polar Fourier contours | `0.0` | 5 / 18 | 0.07290 | 0.09039 | 1.6580 | 0.7633 | 0.5868 | 0.2580 |
| `ctrl5_strong_parametric_elliptical` | GPU differentiable complex k-space inverse optimizer (`m<=2` ellipse, linear phase/bias, cyclic curvature reg, containment readout; no peripheral fault rejection or higher-order local wall modes) | `0.0` | 8 / 15 | 0.03663 | 0.05439 | 0.3134 | 0.3061 | 0.2505 | 0.0644 |
| **Contract Pooled Limits** | — | — | — | **0.02620** | **0.04300** | **0.3870** | **0.3500** | **0.1960** | **0.0500** |

Note: `ctrl4` fails all 12 regimes and all 6 pooled limits despite passing all schema, determinism, resource, and 15,360-plane topology checks. Even `ctrl5` (a strong differentiable k-space inverse solver) fails 11 of 12 regimes across 10 distinct stress families and 4 of 6 pooled metrics (`cavity_dice_err`, `myo_dice_err`, `k_rel_err`, `motion_loss_nats`).

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
Executed via native `harbor run -e docker -a oracle` and `-a nop` (0 exceptions on both):
- **Harbor `oracle`**: `reward = 1.0` (`23/23` checks passed, `0` Harbor exceptions, verifier runtime `41.075 s` — `14.6×` safety factor under `verifier.timeout_sec = 600.0`, peak GPU `126.0 MiB <= 2048 MiB`, peak total `1945.95 MiB <= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0` (`2/12` passed, `0` Harbor exceptions, `NotImplementedError` cleanly trapped).

### Oracle Quantitative Metrics & Headroom
| Axis | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle | Regime Limit | Worst-Regime Headroom | Binding Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| Cavity Dice error | 0.02181 | 0.02620 | **+16.76%** | 0.02763 | 0.03350 | **+17.51%** | `R12_compound_clinical_stress` |
| Myocardium Dice error | 0.03248 | 0.04300 | **+24.45%** | 0.04124 | 0.05280 | **+21.90%** | `R12_compound_clinical_stress` |
| Slab volume MAE (mL) | 0.29120 | 0.38700 | **+24.75%** | 0.38784 | 0.50500 | **+23.20%** | `R12_compound_clinical_stress` |
| Slab volume change MAE (mL/frame) | 0.26346 | 0.35000 | **+24.73%** | 0.29278 | 0.44600 | **+34.35%** | `R12_compound_clinical_stress` |
| Missing signal relative error | 0.16554 | 0.19600 | **+15.54%** | 0.19156 | 0.23200 | **+17.43%** | `R12_compound_clinical_stress` |
| Paired motion loss (nats) | 0.03590 | 0.05000 | **+28.20%** | 0.04293 | 0.06100 | **+29.62%** | `R07_dilated_thin_wall` |

All 12 continuous SLA locks exceed the `>= 15%` fair oracle headroom floor (`+15.54%` to `+28.20%` pooled, `+17.43%` to `+34.35%` worst-regime), with the binding axes (`cavity_dice_err` and `k_rel_err`) squarely in the `15%–24%` sweet spot.

### Blind Cross-Simulator Calibration Note
During initial blind evaluation prior to reading `solution/`, setting subject gain in `[0.55, 1.75]` (a 3.2× intensity swing) caused the oracle to fail `R03` and `R12` because `CONTRACT.md` specifies `"the bright cavity has nominal intensity 1"` and `solution/fit.py` anchors initial scale/regularization around nominal unit gain. Aligning our independent generator's gain band to nominal intensity `1.0` (`[0.86, 1.14]` in stress, `[0.90, 1.10]` nominal) and enforcing cavity radii within the contracted `3–8` pixel band resolved the discrepancy immediately while preserving a completely distinct forward model (`erf` normal-distance partial volume, area-preserving wall thickening, log-quadratic bias, full quadratic phase curvature, and phase+slope peripheral line faults).
