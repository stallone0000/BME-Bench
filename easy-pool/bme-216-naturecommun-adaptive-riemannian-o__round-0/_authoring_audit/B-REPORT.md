# Role B Blind Independent Verification Report — `bme-216-naturecommun-adaptive-riemannian-o`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, calibrated, and froze the entire hidden verifier (`tests/test.sh` + `tests/verify_bme216.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without reading `solution/` or any private authoring files.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all public SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte. Scanned `instruction.md`, `task.toml`, `environment/**`, and `tests/**` for paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal mount paths, or mirror addresses — **0 leaks**.
- **Container & Base Image Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64` with default `root` user and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`; `environment/docker-compose.yaml` matches the standard single-GPU reservation template.
- **Real-BME-Systems Authenticity**: Authentic GPU 3D multi-scale diffeomorphic expansion-microscopy registration executing directly on `cuda:0` through the upstream `LiteLNCCLoss` PyTorch module and `sensor.py` (`fused_lncc_loss`, `pyramid`, `lattice`, `observe`). Contract specifications (`CONTRACT.md`) are mathematically complete, unambiguous, and self-consistent.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Files**: `tests/test.sh` (`chmod +x`, Harbor 0.28.0 main-container entrypoint, `trap cleanup EXIT`, 540s `timeout` inside 600s budget, always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`) and `tests/verify_bme216.py`.
- **Total Structured Cases**: **33** checks across **17** families (`48` hidden 3D two-channel microscopy pairs across `12` adversarial regimes + edge/determinism/integrity/resource checks).
- **Non-Regime Verification Families**:
  - `F01_integrity_and_contract` (3 checks): Exact SHA-256 of `/workspace/sensor.py`, exact SHA-256 of the fixed prefix of `/workspace/registration.py` through `    # Editable extension` inclusive (`3521` bytes), and runtime verification that `LiteLNCCLoss` fixed hooks and `forward()` loss + autograd gradients are untampered (compared numerically against an independent clean reference).
  - `F02_edge_stability_and_readonly` (1 check): Zero-gradient identical-volume `21×21×21` pair testing `0/0` stability, face clamping, step limits, diffeomorphism bounds, and read-only preservation of caller-supplied `field` and `gradient` tensors.
  - `F03_gpu_and_determinism` (2 checks): CUDA event timing confirming real GPU execution on `cuda:0` during `advance`/`inverse`, plus reversed-order fresh-engine replay of 2 pairs from distinct regimes proving determinism and zero cross-pair state / order inference.
  - `F04_resource_budgets` (2 checks): Wall-clock runtime `<= 480 s`, peak CUDA allocated memory `<= 2 GiB`, and process peak RSS `<= 3 GiB`.
  - `F05_pooled_sla` (1 check): Equal-weighted mean across all 12 regimes checked against unrounded inclusive upper bounds (`A <= 0.0298 µm`, `B <= 0.0625 µm`, `C <= 0.043`, `D <= 0.081`, `E <= 0.00336 µm`).
- **12 Adversarial Physical/Clinical Regimes (`R01`–`R12`, 4 pairs each = 48 pairs; 2 checks per regime: hard checks + regime SLA)**:
  All ground-truth diffeomorphisms are generated via RK4 ODE integration of smooth boundary-vanishing continuous velocity fields (guaranteed `C^inf`, zero outer faces, `det J in [0.34, 2.9]`, controlled trilinear curvature floor `E_true <= 0.0022 µm`). Every `advance` call (88/pair × 48 = 4,224 calls) enforces plain `torch.Tensor`, `cuda:0`, `float32`, finiteness, outer-face `<= 1e-5`, and step Euclidean norm `<= 0.65001`. Every final `(u, v)` pair enforces the exact 8-corner elementary voxel cell determinant test in `[0.05, 6.0]` and exact float64 metrics `A, B, C, D, E`.
  1. `R01_baseline_swelling`: Moderate-to-large smooth hydrogel swelling and contraction.
  2. `R02_strong_local_expansion`: Large localized hydrogel expansion pockets + compensatory compression ridges.
  3. `R03_high_shear_vortex`: Strong rotational swirl and shear strain (off-diagonal Jacobian stress).
  4. `R04_extreme_axial_anisotropy`: Extreme axial-to-lateral pitch ratio (`~3.3×`, `sx,sy ~ 0.14–0.15 µm`, `sz ~ 0.45–0.48 µm`) + strong z-bowing.
  5. `R05_uneven_staining_gradient`: Severe spatially varying illumination/staining contrast interacting with `smooth_dr = 0.0006`.
  6. `R06_channel_asymmetry_dropout`: Complementary regional channel bleaching and mismatched inter-channel gains.
  7. `R07_low_snr_shot_noise`: Elevated Poisson-Gaussian fluorescence noise in both frames.
  8. `R08_interframe_psf_mismatch`: Asymmetric optical PSF blur and axial spherical aberration between fixed and moving scans.
  9. `R09_multiscale_compound_warp`: Macro-scale gel distortion superposed with mid-frequency undulations.
  10. `R10_compact_high_curvature`: Compact cuboids (`21–29` voxels) with steep gradients near clamped faces.
  11. `R11_large_rectangular_block`: Large non-cubic cuboids (up to `57` voxels) testing rectangular scaling and memory.
  12. `R12_combined_adversarial_stress`: Simultaneous strong swelling, shear, axial anisotropy, uneven staining, shot noise, blur, and nonlinear gamma shift.

---

## 3. Wrong-Control Discrimination Matrix (7 Independent Controls — All `0.0`)

All wrong-control scripts are stored privately in `authoring/bme-216-naturecommun-adaptive-riemannian-o/b-controls/`.

| Control | Description | Reward | Cases Passed | Failed Families | Pooled `A` (µm) | Pooled `B` (µm) | Pooled `C` | Pooled `D` | Pooled `E` (µm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CONTRACT Limit** | Pooled inclusive upper bound | **1.0** | **33/33** | **0** | **0.02980** | **0.06250** | **0.04300** | **0.08100** | **0.00336** |
| **Harbor Oracle** | Reference solution (native Harbor 0.28.0) | **1.0** | **33/33** | **0** | **0.01746** | **0.03674** | **0.02165** | **0.03699** | **0.00132** |
| `ctrl1_nop` | Untouched starter workspace | `0.0` | 20/33 | 13 (`R01..R12`, `F05`) | 0.27860 | 0.68798 | 0.14282 | 0.23600 | 0.00000 |
| `ctrl2_standalone_bypass` | Overrides fixed `LiteLNCCLoss.forward()` objective | `0.0` | 19/33 | 14 (`F01`, `R01..R12`, `F05`) | 0.27860 | 0.68798 | 0.14282 | 0.23600 | 0.00000 |
| `ctrl3_decoupled_naive` | Fixed-step Euclidean GD + naive `-field` inverse | `0.0` | 20/33 | 13 (`R01..R12`, `F05`) | 0.27113 | 0.67237 | 0.14006 | 0.23159 | 0.00003 |
| `ctrl4_strong_euclidean_adam` | Multi-scale smoothed Euclidean Adam + Newton-symmetric inverse | `0.0` | 20/33 | 13 (`R01..R12`, `F05`) | 0.06479 | 0.22427 | 0.05056 | 0.08531 | 0.00101 |
| `ctrl5_strong_compositional_gd` | Spacing-aware compositional Demons/GD + Newton-symmetric inverse (no adaptive per-voxel conditioning) | `0.0` | 28/33 | 5 (`R04`, `R05`, `R06`, `R12`, `F05`) | 0.02503 | 0.05337 | 0.04386 | 0.06951 | 0.00331 |
| `ctrl7_strong_comp_momentum_gd` | Spacing-aware compositional heavy-ball momentum GD + Newton-symmetric inverse (no adaptive per-voxel conditioning) | `0.0` | 24/33 | 9 (`R04..R09`, `R11`, `R12`, `F05`) | 0.02835 | 0.06121 | 0.05425 | 0.08649 | 0.00440 |
| `ctrl6_strong_voxel_comp_adam_no_spacing` | Isotropic voxel-space compositional Adam + Newton-symmetric inverse (ignores `spacing` & Riemannian pullback) | `0.0` | 32/33 | 1 (`R03`) | 0.02661 | 0.06176 | 0.03584 | 0.06427 | 0.00162 |

Every strong classical baseline fails `0.0`, with non-Riemannian / non-adaptive strong baselines (`ctrl4`, `ctrl5`, `ctrl7`) failing 5–13 distinct hidden families (including `F05_pooled_sla`), and even isotropic voxel-space compositional Adam (`ctrl6`) failing `R03` while trailing Oracle by ~35%–42% across `A, B, C, D`.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward = 1.0`, **33/33** checks passed, **0** Harbor exceptions.
  - Verifier elapsed time: **38.86 s** (total Harbor job: `65 s`; `verifier.timeout_sec = 600.0 s` = **15.4×** verify time).
  - Candidate GPU kernel time: `3,483.35 ms`; Peak CUDA allocated: `269.62 MiB` (`<= 2048 MiB`); Peak RSS: `1,842.29 MiB` (`<= 3072 MiB`).
  - Reversed-order determinism: `max_du = 0.0`, `max_dv = 0.0` (bitwise exact).
- **Harbor `nop`**: `reward = 0.0`, **20/33** checks passed (`13` failed: `R01..R12`, `F05`), **0** Harbor exceptions, verifier elapsed time `22.21 s` (total Harbor job: `53 s`).

### Oracle Pooled & Per-Regime Headroom Table

| Scope | `A` (µm) | Headroom | `B` (µm) | Headroom | `C` | Headroom | `D` | Headroom | `E` (µm) | Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled (Limit)** | **0.01746** (0.0298) | **+41.4%** | **0.03674** (0.0625) | **+41.2%** | **0.02165** (0.043) | **+49.7%** | **0.03699** (0.081) | **+54.3%** | **0.00132** (0.00336) | **+60.8%** |
| `R01_baseline_swelling` | 0.0131 | +65.5% | 0.0264 | +67.8% | 0.0188 | +64.6% | 0.0305 | +72.3% | 0.00133 | +68.6% |
| `R02_strong_local_expansion` | 0.0144 | +62.0% | 0.0297 | +63.8% | 0.0182 | +65.6% | 0.0300 | +72.8% | 0.00096 | +77.4% |
| `R03_high_shear_vortex` | 0.0111 | +70.7% | 0.0228 | +72.2% | 0.0158 | +70.3% | 0.0263 | +76.1% | 0.00148 | +65.3% |
| `R04_extreme_axial_anisotropy` | 0.0169 | +55.7% | 0.0372 | +54.6% | 0.0176 | +66.8% | 0.0363 | +67.0% | 0.00154 | +63.7% |
| `R05_uneven_staining_gradient` | 0.0242 | +36.3% | 0.0514 | +37.4% | 0.0298 | +43.8% | 0.0479 | +56.4% | 0.00135 | +68.2% |
| `R06_channel_asymmetry_dropout` | 0.0247 | +34.9% | 0.0528 | +35.6% | 0.0293 | +44.7% | 0.0468 | +57.4% | 0.00134 | +68.5% |
| `R07_low_snr_shot_noise` | 0.0153 | +59.8% | 0.0305 | +62.8% | 0.0212 | +60.1% | 0.0362 | +67.1% | 0.00118 | +72.1% |
| `R08_interframe_psf_mismatch` | 0.0201 | +47.0% | 0.0402 | +50.9% | 0.0245 | +53.7% | 0.0430 | +60.9% | 0.00130 | +69.3% |
| `R09_multiscale_compound_warp` | 0.0135 | +64.4% | 0.0285 | +65.3% | 0.0162 | +69.5% | 0.0277 | +74.8% | 0.00119 | +71.9% |
| `R10_compact_high_curvature` | 0.0156 | +58.9% | 0.0324 | +60.5% | 0.0222 | +58.2% | 0.0369 | +66.5% | 0.00182 | +57.1% |
| `R11_large_rectangular_block` | 0.0131 | +65.4% | 0.0278 | +66.1% | 0.0174 | +67.2% | 0.0293 | +73.3% | 0.00108 | +74.5% |
| `R12_combined_adversarial_stress` | 0.0273 | +28.1% | 0.0611 | +25.4% | 0.0290 | +45.3% | 0.0529 | +51.9% | 0.00123 | +71.1% |

---

## 5. Hygiene & Readiness Verdict
- Temporary Docker verification image `bmebench-b-bme-216-naturecommun-adaptive-riemannian-o:verify` removed; no running or orphaned containers remain.
- Leftover Role A files in `tests/` removed; `tests/` contains only `test.sh` and `verify_bme216.py`.
- **Verdict**: `ready_for_c`.
