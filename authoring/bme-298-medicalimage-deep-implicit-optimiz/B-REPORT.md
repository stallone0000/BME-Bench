# Role B Blind Independent Verifier Report — `bme-298-medicalimage-deep-implicit-optimiz`

## Verdict: `ready_for_c`

All blind pre-checks, Day-1 anonymity/provenance scans, SHA-256 public-handoff integrity checks, `CONTRACT.md`–verifier consistency audits, adversarial wrong-control discrimination tests (`6/6` wrong controls fail `reward = 0.0`, including two strong competent baselines), unseen-seed generalization tests (`73/73` pass, `reward = 1.0`), and real native Harbor 0.28.0 double baselines (`oracle = 1.0`, `nop = 0.0`, `0` exceptions) passed completely.

---

## 1. Blind Pre-Check & Hygiene Audit

- **Public handoff SHA-256 verification**: All 11 files in `PUBLIC-HANDOFF.md` (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/models/__init__.py`, `environment/models/lku2d.py`, `environment/smoke.py`, `environment/solver/{__init__,diffeo,sampling,utils}.py`, `instruction.md`, `task.toml`) matched their published SHA-256 digests byte-for-byte.
- **Day-1 anonymity & zero provenance leaks**: Regex scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper titles/authors/venues, DOIs, arXiv IDs, URLs, usernames, hostnames, internal paths, or mirror URLs.
- **Container & runtime hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and runs strictly offline on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
- **Real-BME-Systems authenticity**: Genuine paired short-axis cardiac tagged MR myocardial motion & strain recovery coupled directly to the unmodified upstream two-scale implicit-differentiation registration engine (`solver/diffeo.py`, `solver/sampling.py`, `solver/utils.py`, `models/lku2d.py`).
- **`CONTRACT.md` vs verifier alignment**: Every input/output schema constraint, float64 metric formula, discrete physical bound (`det J(U) >= 0.39`, `||U|| <= 17.0`, finite `U`), resource limit (`<= 480s` extract timeout, `<= 3072 MiB` combined peak RSS, determinism `<= 1e-5` on reversed order), and all 5 pooled + 60 per-regime SLA ceilings in `tests/verify_main.py` match `environment/CONTRACT.md` exactly.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-298-medicalimage-deep-implicit-optimiz/tests/`)

- `tests/test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint; pins 2 CPU threads, cleans temporary directories via `trap cleanup EXIT`, catches abnormal exits, and always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/generate_cases.py`: Deterministic generator producing **12 hidden acquisition regimes × 6 pairs = 72 pairs** (`master_seed = 20261231`), enforcing every `CONTRACT.md` physical invariant on every pair (`mask` nonempty interior annulus away from borders, `pitch in [4, 9]`, `||grad b_j|| < 0.049 < 0.05`, additive complex noise `sigma <= 0.30`, principal amplitude `<= 1.2`, `||u|| < 16.0 < 17.0`, `min det J(u) >= 0.52`, `12 <= K <= 32`, integer wall marks with `<= floor(K/3)` gross outliers, shuffled row order).
- `tests/extract_worker.py`: Isolated separate-process worker running from `/workspace` with access ONLY to input `scan_*.npz` files. Resets Python/NumPy/PyTorch seeds to `0`, instantiates a fresh `FeatureBank().eval()` per pair under `torch.no_grad()`, validates feature schema (`(2, C_0, 48, 48)` & `(2, C_1, 96, 96)`, `2 <= C <= 8`, dense CPU `float32`, finite, `|x| <= 128`), and writes only numeric feature tensors to disk.
- `tests/verify_main.py`: Enforces `models/lku2d.py` modification, byte-identical `solver/*.py` hashes (plus no extra `.py` files under `solver/`), worker timeout (`<= 480s`), combined peak RSS (`<= 3072 MiB`), determinism & call-order independence on reversed subset `[71, 35, 0]` (`max_abs_diff <= 1e-5`), downstream `solver.diffeo.register(features, marks)` execution, per-pair discrete physical guards, 60 per-regime float64 SLAs, and 5 pooled float64 SLAs (**73 total checks across 15 families**).

### 12 Hidden Acquisition Regimes

| Regime | Clinical / Physical Stressors |
|---|---|
| `R01_baseline_systolic_contraction` | Physiological systolic contraction, moderate wrapping, focal motion, mild dropout |
| `R02_large_displacement_multiwrap` | Large multi-period displacement (`11–15.6 px`, 2–3.5 cycles) at short pitch (`4.2–5.6 px`), period-slip outliers |
| `R03_short_anisotropic_pitch` | Strongly anisotropic tag pitch (`4.0–4.6` vs `7.4–9.0 px`, swapped across pairs) |
| `R04_strong_phase_inhomogeneity` | Strong smooth $B_0$/gradient spatial phase offset fields (`||grad b|| in [0.036, 0.046]`) |
| `R05_high_noise_low_snr` | High additive complex thermal noise near ceiling (`sigma_fix in [0.24, 0.295]`, `sigma_mov in [0.22, 0.285]`) |
| `R06_wide_dropout_sector` | Wide transmural dropout sector $W$ (`46°–64°`) with interfering tissue ghost (`C_w ~ 0.30`) inside $W$ |
| `R07_superposed_tissue_interference` | Superposed interfering tissue tag on wall (`C_wall = 0.24`) and inside dropout $W$ (`C_w ~ 0.45`) |
| `R08_adversarial_track_outliers` | Low track count (`K in [12, 18]`) with max `floor(K/3)` coherent-biased & period-slip outliers |
| `R09_strong_torsion_and_thickening` | Hyperdynamic torsion, strong incompressible differential radial thickening (`dA in [145, 240]`), wide area change |
| `R10_regional_dysfunction_asymmetric` | Eccentric/asymmetric LV wall with 4 focal hypokinetic/hypercontractile regional bumps |
| `R11_amplitude_fading_and_background_bleed` | Severe spatial/anisotropic amplitude fading (`0.32–1.18`) + strong conflicting background tags (`0.85–1.18`) |
| `R12_combined_compound_stress` | Simultaneous multi-wrap, anisotropic pitch, B0 drift, noise, dropout+ghosting, background bleed, max outliers |

---

## 3. Wrong-Control Discrimination Matrix & Oracle Verification

All runs evaluated offline on 2 CPUs (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`). Private controls are stored under `authoring/bme-298-medicalimage-deep-implicit-optimiz/b-controls/` (never inside `tasks/`).

| Candidate | Reward | Pass/73 | Wall mm (`<=0.096`) | Area err (`<=0.01545`) | Strain err (`<=0.019`) | Tag mis (`<=0.043`) | Rough px (`<=0.0194`) | Time (s) | RSS (MiB) | Failed Families |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` (Harbor `nop`) | **0.0** | 6/73 | 9.2740 | 0.3714 | 0.5373 | 0.5572 | 0.6737 | 19.89 | 1084.1 | 15/15 (integrity, bounds, all 12 regimes, pooled) |
| `ctrl2_bypass` (tampers `solver/diffeo.py`) | **0.0** | 4/73 | — | — | — | — | — | 72.52 | 1079.4 | 15/15 (`integrity_solver_unchanged` blocks registration) |
| `ctrl3_wrapped_tags` (denoised wrapped cos/sin) | **0.0** | 7/73 | 9.3596 | 0.3331 | 0.5419 | 0.2484 | 0.5887 | 9.61 | 1084.5 | 14/15 (bounds, all 12 regimes, pooled) |
| `ctrl3b_marks_only` (RANSAC + TPS on marks only) | **0.0** | 20/73 | 1.0654 | 0.2393 | 0.2205 | 0.4815 | 0.0234 | 12.18 | 1082.7 | 13/15 (all 12 regimes 4/5 axes, pooled 5/5) |
| `ctrl4_strong_competent` (classical HARP + RANSAC-affine + exact thin-plate biharmonic) | **0.0** | 23/73 | 0.2493 | 0.0631 | 0.0593 | 0.0766 | 0.0326 | 68.12 | 1109.6 | 14/15 (`max_norm=19.24`, pooled 5/5, all 12 regimes 2–5/5 axes) |
| `ctrl5_strong_polar_harp` (`probe_solvable.py`: polar Fourier + $d^2$ + RANSAC-affine + joint IRLS, no spatial ghost confidence / slope reconciliation) | **0.0** | 69/73 | **0.1005** | 0.0145 | **0.0192** | 0.0371 | 0.0162 | 15.62 | 1081.7 | 2/15 (`R07` wall & strain; `pooled_slas` wall & strain) |
| **Harbor `oracle` (`solution/material.py`)** | **1.0** | **73/73** | **0.0746** | **0.0118** | **0.0146** | **0.0331** | **0.0148** | **21.00** | **1082.8** | **0/15 (100% pass)** |
| **Oracle Generalization (`master_seed=98765432`)** | **1.0** | **73/73** | **0.0730** | **0.0116** | **0.0147** | **0.0329** | **0.0148** | — | — | **0/15 (100% pass on unseen random draw)** |

---

## 4. Native Harbor 0.28.0 Runtime, Headroom & Per-Regime Table

- **`harbor run ... -a oracle`**: `reward = 1.0`, `73/73` pass, `0` Harbor exceptions, `20.996s` verifier runtime (`9.620s` extract + `7.682s` register; `51s` total Harbor wall time), `1082.79 MiB` combined peak RSS (`<= 3072 MiB`). Timeout margin: `600.0 / 20.996 = 28.6×` (`>= 4×` required).
- **`harbor run ... -a nop`**: `reward = 0.0`, `6/73` pass, `0` Harbor exceptions, `19.893s` verifier runtime (`46s` total Harbor wall time), `1084.12 MiB` combined peak RSS.

### Continuous SLA Headroom (Pooled & Worst-Regime)

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle | Regime Limit | Worst-Regime Headroom | Worst Regime | Unseen-Seed (`98765432`) Pooled Headroom |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `wall_mm` | 0.074575 | 0.09600 | **22.32%** | 0.139986 | 0.1800 | **22.23%** | `R07_superposed_tissue_interference` | 24.01% |
| `area_err` | 0.011787 | 0.01545 | **23.71%** | 0.015387 | 0.0225 | **31.61%** | `R10_regional_dysfunction_asymmetric` | 24.76% |
| `strain_err` | 0.014551 | 0.01900 | **23.42%** | 0.020103 | 0.0272 | **26.09%** | `R05_high_noise_low_snr` | 22.70% |
| `tag_mis` | 0.033096 | 0.04300 | **23.03%** | 0.061743 | 0.0810 | **23.77%** | `R07_superposed_tissue_interference` | 23.47% |
| `rough` | 0.014771 | 0.01940 | **23.86%** | 0.017026 | 0.0275 | **38.09%** | `R04_strong_phase_inhomogeneity` | 23.89% |

Every pooled continuous SLA sits cleanly inside the `15%–24%` sweet spot (`22.32%–23.86%`), and every worst-regime SLA has `>= 22.23%` headroom.

### Per-Regime Oracle Breakdown (Harbor `oracle`)

| Regime | `wall_mm` (`<=0.180`) | `area_err` (`<=0.0225`) | `strain_err` (`<=0.0272`) | `tag_mis` (`<=0.081`) | `rough` (`<=0.0275`) | `min_detJ` (`>=0.39`) | `max_norm` (`<=17.0`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R01_baseline_systolic_contraction` | 0.05345 | 0.01015 | 0.01155 | 0.02245 | 0.01286 | 0.8320 | 9.373 |
| `R02_large_displacement_multiwrap` | 0.04801 | 0.00837 | 0.01056 | 0.02454 | 0.01480 | 0.7982 | 15.259 |
| `R03_short_anisotropic_pitch` | 0.05836 | 0.00969 | 0.01234 | 0.02443 | 0.01481 | 0.7995 | 13.355 |
| `R04_strong_phase_inhomogeneity` | 0.05846 | 0.00974 | 0.01235 | 0.02502 | 0.01703 | 0.8092 | 14.318 |
| `R05_high_noise_low_snr` | 0.09244 | 0.01532 | 0.02010 | 0.03695 | 0.01674 | 0.8065 | 10.308 |
| `R06_wide_dropout_sector` | 0.07080 | 0.01085 | 0.01362 | 0.02485 | 0.01229 | 0.8289 | 11.355 |
| `R07_superposed_tissue_interference` | 0.13999 | 0.01381 | 0.02006 | 0.06174 | 0.01370 | 0.8983 | 12.551 |
| `R08_adversarial_track_outliers` | 0.05244 | 0.01036 | 0.01174 | 0.02488 | 0.01525 | 0.8853 | 13.368 |
| `R09_strong_torsion_and_thickening` | 0.06361 | 0.01090 | 0.01200 | 0.02890 | 0.01542 | 0.6923 | 12.768 |
| `R10_regional_dysfunction_asymmetric` | 0.07357 | 0.01539 | 0.01721 | 0.03203 | 0.01664 | 0.7101 | 13.274 |
| `R11_amplitude_fading_and_background_bleed` | 0.07320 | 0.01297 | 0.01499 | 0.03456 | 0.01413 | 0.8828 | 12.901 |
| `R12_combined_compound_stress` | 0.11058 | 0.01390 | 0.01809 | 0.05679 | 0.01359 | 0.8107 | 14.816 |

Manual verification Docker image `bmebench-b-bme-298-medicalimage-deep-implicit-optimiz:verify` removed; zero orphaned containers remain.
