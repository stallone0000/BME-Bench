# Role B Blind Independent Verification Report — `bme-313-medicalimage-personalized-predicti`

**Verdict:** `needs_a_repair`

## 1. Blind Pre-Check & Authenticity Audit
1. **Day-1 Anonymity & Zero Provenance Leaks:** Passed. Audited `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` strictly before reading `solution/`. All 8 public SHA-256 hashes match `PUBLIC-HANDOFF.md`. Zero paper title, author, venue, DOI, arXiv, GitHub URL, username, hostname, internal path, or mirror leaks found.
2. **Docker & Runtime Hygiene:** Passed. `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and copies only `*.py` and `CONTRACT.md`.
3. **Real-BME-Systems Authenticity:** Passed. Genuine 3D conservative tissue-weighted Fisher-KPP reaction-diffusion PDE inverse problem with nonlinear multimodal MRI + PET forward physics grounded directly in `glioma.PDE` (`ic`, `pde3d`) and `losses.Losses` (`fseg1loss`, `fseg2loss`).
4. **Contract Clarity & Operator Exactness:** Post-freeze differential check against `solution/` confirmed our completely independent forward operators match the oracle to machine epsilon:
   - `replay_pde` max abs diff: `1.110e-16`
   - `scanner_blur` max abs diff: `3.331e-16`
   - `trilinear_shift` max abs diff: `2.220e-16`

## 2. Independent Blind Hidden Verifier (`tasks/bme-313-medicalimage-personalized-predicti/tests/`)
Designed and frozen strictly from `environment/CONTRACT.md` **before** reading `solution/`:
- `tests/hidden_gen.py`: Independently generates 12 distinct clinical/physical regimes × 24 subjects = **288 subjects** (plus 1 strictly-interior isolated probe subject), deterministically shuffled without group labels. Every subject passes an explicit `validate_subject` gate enforcing 100% of `CONTRACT.md`'s Measurement Domain constraints, and the cohort satisfies `91.7%` (`264/288 >= 75%`) with `mean(P[T]) in [0.48, 0.74]`.
  - **12 hidden regimes:** `G01_baseline_smooth`, `G02_severe_necrotic_void`, `G03_steep_nonlinear_saturation`, `G04_large_scanner_shift`, `G05_high_blur_gain_bg`, `G06_heavy_tail_struct_noise`, `G07_plane_and_voxel_missingness`, `G08_cavity_barrier_asymmetry`, `G09_abrupt_wm_gm_interface`, `G10_extreme_spread_balance`, `G11_low_high_P_and_peripheral`, `G12_combined_multi_artifact`.
  - **Cohort Midpoint Verification:** Every nuisance/physics range in our 288-subject blind cohort is centered **at or strictly easier than** the midpoint of `CONTRACT.md`'s stated intervals:

| Parameter | `CONTRACT.md` Range | Contract Midpoint | Our 288-Subject Cohort Mean |
|---|---|---:|---:|
| `D` (mm²/norm time) | `[5.0, 19.0]` | `12.00` | `11.85` |
| `R` (1/norm time) | `[8.0, 14.0]` | `11.00` | `11.03` |
| `T` fraction (`phi >= 0.5`) | `[0.20, 0.65]` | `0.425` | `0.389` (`[0.275, 0.531]`) |
| `mean(P[T])` | `[0.30, 0.82]` (`>=75%` in `[0.48, 0.74]`) | `0.610` | `0.611` (`91.7%` in `[0.48, 0.74]`) |
| `std(P[T])` | `[0.025, 0.32]` | `0.1725` | `0.1458` (`[0.053, 0.292]`) |
| `sigma` (voxels) | `[0.45, 1.05]` | `0.750` | `0.697` (spec mean `0.701`) |
| `alpha` (void depth) | `[0.00, 0.96]` | `0.480` | `0.480` |
| `p` (void exponent) | `[1.0, 8.0]` | `4.50` | `3.61` |
| `|delta_i|` (shift, voxels) | `[0.0, 0.8)` | `0.400` | `0.316` |
| `||grad||` (gain, /mm) | `[0.0, 0.018]` | `0.0090` | `0.0082` |
| `bg` (background) | `[0.02, 0.17]` | `0.0950` | `0.0769` |
| `s_struct` (MRI noise) | `[0.04, 0.09]` | `0.0650` | `0.0612` |
| `valid` fraction | `[0.70, 1.00]` | `0.850` | `0.913` (min `0.715`, min pos PET `548 >= 70`) |

- `tests/grade.py` & `tests/test.sh`: **91 mandatory checks across 16 families**:
  - `integrity` (4): exact byte-prefix SHA-256 of `glioma.py` and `losses.py` up to `    # Extension point`, exact SHA-256 of `scan.py`, clean workspace import.
  - `probes_and_invariants` (8): `(5, 5, 5)` interface check, isolated interior probe baseline & hook count monitoring (`ic`, `pde3d`, `fseg1loss`, `fseg2loss`), `forecast(theta)` immutability and switched-rate replay (`> 1e-3`, replay diff `<= 1e-7`), 4 separate causal perturbation trials (`ic * 0.5`, `pde3d` `rD*1.35 & rRHO*0.75`, `fseg1loss` `th1-0.08`, `fseg2loss` `th2+0.08`, each `> 1e-4`), and determinism & order invariance (`<= 1e-8`).
  - `group_01` … `group_12` (12 × 6 = 72): per-group 24-subject validity (hooks, bounds, immutability, exact `1e-7` PDE replay) + 5 unrounded float64 group ceilings.
  - `pooled_slas` (5): 5 unrounded float64 pooled ceilings.
  - `resources` (2): peak RSS `<= 3072 MiB` and wall time `<= 590.0 s`.

## 3. Discrimination Controls & Native Harbor 0.28.0 Double Baseline

All four independent wrong controls (stored privately in `authoring/bme-313-medicalimage-personalized-predicti/b-controls-v2/`) scored `0.0` cleanly, and native Harbor 0.28.0 `nop` scored `0.0` (0 exceptions). **Native Harbor 0.28.0 `oracle` ran with 0 exceptions in `48.07 s` (12.5× below the 600 s verifier timeout, 264.5 MiB RSS) and passed all 4 integrity checks, all 8 probes/perturbation/determinism checks, all 288/288 subject replay/hook checks, and all 60/60 group ceilings — YET FAILED `reward = 0.0` (88/91 passed, 3/5 pooled SLAs failed)!**

| Runner / Control | Reward | Pass / Total | Wall (s) | Pooled SB (`<=0.044`) | Pooled ORG (`<=0.0985`) | Pooled ED (`<=0.0258`) | Pooled VIS (`<=0.00888`) | Pooled INF (`<=0.0059`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control 1 / Harbor `nop` | `0.0` | 6 / 13 | 0.01 | n/a | n/a | n/a | n/a | n/a |
| Control 2: `standalone_bypass` (dummy hooks) | `0.0` | 22 / 91 | 3.89 | failed all 4 sensitivity probes + all 65 accuracy checks | — | — | — | — |
| Control 3: `decoupled_mri_only` (genuine hooks, MRI only) | `0.0` | 29 / 91 | 117.01 | 0.31240 (7.10×) | 0.29186 (2.96×) | 0.10855 (4.21×) | 0.01554 (1.75×) | 0.05144 (8.72×) |
| Control 4: `strong_competent_baseline` (genuine hooks + PSF blur + affine gain/bg, no shift/void) | `0.0` | 28 / 91 | 136.07 | 0.33889 (7.70×) | 0.28516 (2.90×) | 0.11781 (4.57×) | 0.01778 (2.00×) | 0.05253 (8.90×) |
| Extra Diagnostic Control 5: `strong_fixed_p4` (exact 16-param Tobit + shift + gain + bg + void `alpha`, fixed `p=4`) | `0.0` | — | 28.0 | 0.11248 (2.56×) | 0.17602 (1.79×) | 0.05636 (2.18×) | 0.01307 (1.47×) | 0.01499 (2.54×) |
| **Harbor `oracle` (`solution/`)** | **`0.0`** | **88 / 91** | **48.07** | **0.04725 (-7.4% FAIL)** | **0.10210 (-3.7% FAIL)** | **0.02396 (+7.1% <15%)** | **0.00814 (+8.3% <15%)** | **0.00595 (-0.9% FAIL)** |

### Oracle 12-Group Breakdown on Blind Cohort (60/60 Group Checks Passed, Max Group Ratio = `0.9026`)

| Group | Spread (`<=0.0755`) | Origin (`<=0.145`) | Early (`<=0.0366`) | Visibility (`<=0.0133`) | Infiltration (`<=0.00962`) |
|---|---:|---:|---:|---:|---:|
| `G01_baseline_smooth` | 0.04796 | 0.08628 | 0.02244 | 0.00687 | 0.00528 |
| `G02_severe_necrotic_void` | 0.04672 | 0.11334 | 0.02721 | 0.00850 | 0.00733 |
| `G03_steep_nonlinear_saturation` | 0.04536 | 0.08716 | 0.02046 | 0.00753 | 0.00451 |
| `G04_large_scanner_shift` | 0.03765 | 0.09587 | 0.02199 | 0.00845 | 0.00518 |
| `G05_high_blur_gain_bg` | 0.06304 | 0.10986 | 0.02642 | 0.00767 | 0.00718 |
| `G06_heavy_tail_struct_noise` | 0.04757 | 0.11724 | 0.02775 | 0.01081 | 0.00737 |
| `G07_plane_and_voxel_missingness` | 0.05079 | 0.09656 | 0.02419 | 0.00790 | 0.00557 |
| `G08_cavity_barrier_asymmetry` | 0.03588 | 0.08597 | 0.01850 | 0.00699 | 0.00470 |
| `G09_abrupt_wm_gm_interface` | 0.03379 | 0.09640 | 0.02260 | 0.00758 | 0.00423 |
| `G10_extreme_spread_balance` | 0.05248 | 0.10182 | 0.02671 | 0.00698 | 0.00609 |
| `G11_low_high_P_and_peripheral` | 0.04342 | 0.11546 | 0.02095 | 0.00791 | 0.00532 |
| `G12_combined_multi_artifact` | 0.06233 | 0.11927 | 0.02828 | 0.01054 | **0.00868 (9.8% headroom)** |
| **Pooled Mean** | **0.04725 (FAIL)** | **0.10210 (FAIL)** | **0.02396 (7.1%)** | **0.00814 (8.3%)** | **0.00595 (FAIL)** |
| **Pooled Ceiling** | **0.04400** | **0.09850** | **0.02580** | **0.00888** | **0.00590** |

## 4. Root-Cause Defect Requiring Role A Repair

### Defect 1 — `POOLED_CEILINGS_OVERFIT_TO_SINGLE_GENERATOR`: `CONTRACT.md` Ceilings Are Too Tight for Independent `CONTRACT.md`-Compliant Cohorts (Oracle Fails 3/5 Pooled SLAs & Lacks `>= 15%` Headroom)
Role A's previous repair fixed all 4 earlier defects (exact Tobit likelihood, 2-stage warmup, genuine `fseg1loss`/`fseg2loss` participation, and explicit `sigma`/`corr_frac`/`P` bounds in `CONTRACT.md`), and the oracle now passes 100% of integrity, hook-perturbation, determinism, exact-replay (`max_err <= 3.3e-16`), and runtime (`48 s`) checks.

However, Role A calibrated the 5 pooled ceilings (`0.044`, `0.0985`, `0.0258`, `0.00888`, `0.0059`) tightly (`15.5%–23.9%` headroom) to the exact single generator implementation from the earlier Role B pass (`tests/dataset_gen.py`), rather than accounting for the natural Bayes-optimal statistical error floor across independent realizations of `CONTRACT.md`'s full Measurement Domain:
1. **Even on clean `G01_baseline_smooth` initialized at exact ground truth (unregularized Tobit MLE):**
   - Oracle MAP/Gauss-Newton achieves `SB = 0.04796`, `ORG = 0.08628`, actually *beating* the truth-initialized unregularized MLE (`SB = 0.05700`, `ORG = 0.11867`) — proving the bottleneck is the irreducible statistical variance of `CONTRACT.md`'s Measurement Domain, not an optimization bug.
2. **Reproducible Single-Factor Sweeps Strictly Inside `CONTRACT.md`:**
   - **Structural noise midpoint (`s_struct = 0.065`, exact midpoint of `[0.04, 0.09]` on mild `G01`):** Oracle gets `ORG = 0.11300 > 0.0985` (+14.7% over pooled ceiling), `INF = 0.00634 > 0.0059` (+7.5% over pooled ceiling), and `VIS = 0.00873` (1.7% headroom). Even at the *minimum* allowed `s_struct = 0.040`, `ORG = 0.08933` (only 9.3% headroom) and `INF = 0.00573` (only 2.9% headroom).
   - **Smaller-tumor kinetic corner (`D in [6, 9], R in [8.5, 10]`, strictly inside `[5, 19] × [8, 14]`, with `flair >= 255 >> 90` and `core >= 123 >> 40`):** Oracle gets `SB = 0.06777` (1.54× pooled ceiling) and `INF = 0.01220` (2.07× pooled ceiling, 1.27× group ceiling).
   - **Individual `G01` clean-interior counterexamples (`tests/hidden_gen.py`, `master_seed=2026123101`):**
     - `G01_S01` (`D=9.45, R=11.29, c=(-0.35,-0.74,0.81), sigma=0.691, n_pos_pet=1305`): Oracle gets `ORG = 0.034 mm` yet `SB = 0.1344` (`D_hat=8.57, R_hat=11.72`).
     - `G01_S15` (`D=7.86, R=9.29, c=(0.24,0.24,-0.41), sigma=0.530, n_pos_pet=883`): Oracle gets `ORG = 0.091 mm` yet `SB = 0.1470` (`D_hat=7.05, R_hat=9.66`).
3. **Full Blind Cohort Result:** On our midpoint-or-easier 288-subject blind cohort, the oracle fails `3/5` pooled ceilings (`SB = 0.04725 > 0.044`, `ORG = 0.10210 > 0.0985`, `INF = 0.00595 > 0.0059`), has `< 15%` headroom on the remaining `2/5` pooled ceilings (`ED = 7.1%`, `VIS = 8.3%`), and has `< 15%` headroom on the binding group ceiling (`G12 INF = 0.00868 <= 0.00962`, `9.8%` headroom).

### Recommended Single-Pass Fix (Exact Oracle vs Strong-Baseline vs Ceiling Table)
Relaxing the `CONTRACT.md` ceilings as below restores `18%–23%` fair oracle headroom across independent blind cohorts while **still failing every wrong control decisively** — including both our Control 4 (`strong_competent_baseline`) AND the ultra-strong 16-parameter `Strong-Fixed-p4` baseline (which still fails **all 5/5 pooled ceilings** by `1.28×–2.03×` and worst-group ceilings by `3.14×–6.10×`, AND fails all 5/5 pooled ceilings on Role A's own cohort as well!):

| Metric | Current Pooled | **Recommended Pooled** | Oracle (Blind Cohort) | Oracle Headroom | `Strong-Fixed-p4` (Blind) | `Strong-Fixed-p4` (Role A) | Current Group | **Recommended Group** | Oracle Worst Group | Group Headroom | `Strong-Fixed-p4` Worst Group |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spread_balance` | 0.0440 | **0.0580** | 0.04725 | **18.5%** | 0.11248 (`1.94×` FAIL) | 0.07991 (`1.38×` FAIL) | 0.0755 | **0.0800** | 0.06304 | **21.2%** | 0.41899 (`5.24×` FAIL) |
| `origin` (mm) | 0.0985 | **0.1250** | 0.10210 | **18.3%** | 0.17602 (`1.41×` FAIL) | 0.13148 (`1.05×` FAIL) | 0.1450 | **0.1550** | 0.11927 | **23.1%** | 0.62424 (`4.03×` FAIL) |
| `early_density` | 0.0258 | **0.0300** | 0.02396 | **20.1%** | 0.05636 (`1.88×` FAIL) | 0.05197 (`1.73×` FAIL) | 0.0366 | **0.0380** | 0.02828 | **25.6%** | 0.19304 (`5.08×` FAIL) |
| `visibility` | 0.00888 | **0.0102** | 0.00814 | **20.2%** | 0.01307 (`1.28×` FAIL) | 0.01062 (`1.04×` FAIL) | 0.0133 | **0.0140** | 0.01081 | **22.8%** | 0.04395 (`3.14×` FAIL) |
| `infiltration` | 0.00590 | **0.0074** | 0.00595 | **19.5%** | 0.01499 (`2.03×` FAIL) | 0.01084 (`1.46×` FAIL) | 0.00962 | **0.0110** | 0.00868 | **21.1%** | 0.06712 (`6.10×` FAIL) |

*(Note: Role A should update `environment/CONTRACT.md` ceilings and `PUBLIC-HANDOFF.md` digests; Role B's `tests/grade.py` mirrors `CONTRACT.md`'s ceiling table directly and will be re-verified via Harbor `oracle`/`nop` once `CONTRACT.md` is updated.)*
