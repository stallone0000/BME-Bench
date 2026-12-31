# Role B Blind Independent Verifier Report — `bme-298-medicalimage-deep-implicit-optimiz`

## Verdict: `needs_a_repair`

The public workspace (`instruction.md`, `task.toml`, `environment/**`) passed all Day-1 anonymity, provenance, SHA-256 digest, Docker, and Real-BME-Systems authenticity checks, and `CONTRACT.md` is unambiguous and internally consistent.

However, under our independently authored, 100% `CONTRACT.md`-compliant 12-regime blind hidden verifier (`73` checks across `15` families), Role A's reference oracle (`tasks/bme-298-medicalimage-deep-implicit-optimiz/solution/material.py`) **failed native Harbor verification (`reward = 0.0`, `57/73` pass, `16` failures)** due to **two genuine, reproducible algorithmic defects** in `solution/material.py` (while a clean general physics reference solver without those two defects passes **`73/73` (`reward = 1.0`)** with `26.7%–58.4%` worst-regime headroom, and all 5 wrong controls fail `reward = 0.0`):

1. **`ORACLE_OVERFIT_LINEAR_RADIAL_BASIS`**: `solution/material.py` hardcodes a linear-only transmural basis `d = (r - 21) / 7`, `basis = [harmonics, harmonics * d]` (plus hardcoded inner taper `np.clip(r / 9, 0, 1)`). Under standard incompressible LV short-axis differential radial thickening $r_{\text{ED}} = \sqrt{r_{\text{ES}}^2 \cdot s + \Delta A}$ (strictly inside `CONTRACT.md` bounds), even the **exact zero-noise, zero-dropout, zero-contamination OLS projection of $u_{\text{true}}$ onto `solution/material.py`'s basis** exceeds `CONTRACT.md`'s `area_err` limits (`0.0309` pooled vs `0.0265`; up to `0.0484` on `R09` vs `0.0307`).
2. **`ORACLE_DROPOUT_CONTAMINATION_LOCKIN`**: `CONTRACT.md` explicitly states that there may be a superposed tag signal from other tissue with different motion and that *"W is defined by the acquisition's dropout region before contamination and noise."* When a coherent interfering tissue signal ($C_w \in [0.25, 0.45]$) overlaps the attenuated dropout sector $W$ (`R06`, `R07`, `R12`), `solution/material.py`'s zero-initialized short-baseline phase-difference stage (`edges`, angular harmonics up to order 10, `strength = min(|cross|, 0.6)`) pulls `coef` inside $W$ toward the interfering tissue's motion, and per-channel phase refinement locks onto that wrong local minimum (`1.55–2.08 mm` wall error inside $W$; `R06/R07/R12` each fail 3/5 axes).

---

## 1. Blind Pre-Check Audit

- **Public handoff SHA-256 verification**: All 11 files listed in `PUBLIC-HANDOFF.md` matched byte-for-byte.
- **Day-1 anonymity & zero provenance leaks**: Regex scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero URLs, DOIs, arXiv IDs, paper titles/authors/venues, usernames, hostnames, internal paths, or mirror URLs.
- **Container hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, and pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems authenticity**: Genuine paired short-axis cardiac tagged MR myocardial motion recovery coupled directly to the upstream multi-scale implicit-differentiation registration engine (`solver/diffeo.py`, `solver/sampling.py`, `solver/utils.py`, `models/lku2d.py`).
- **`CONTRACT.md` clarity**: All input schemas, acquisition physics bounds, output tensor requirements, float64 metric definitions, discrete guards, and pooled/regime ceilings are completely unambiguous.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-298-medicalimage-deep-implicit-optimiz/tests/`)

Designed strictly from `CONTRACT.md` prior to inspecting `solution/` or `A-REPORT.md`:

- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), pins thread env vars to 2, cleans temporary files via `trap cleanup EXIT`, always produces `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/generate_cases.py`: Deterministic generator producing **12 hidden acquisition regimes × 6 pairs = 72 pairs** (`master_seed = 20261231`), asserting every `CONTRACT.md` physical invariant on every pair (`mask` nonempty interior annulus away from border, `pitch in [4, 9]`, `||grad b_j|| < 0.049 < 0.05` analytically everywhere, `sigma <= 0.30`, principal amplitude `<= 1.2`, `||u|| < 16.0 < 17.0`, `min det J(u) >= 0.52`, true roughness in `[0.011, 0.031]`, `12 <= K <= 32`, integer wall marks with `<= floor(K/3)` gross outliers, shuffled row order).
- `tests/extract_worker.py`: Separate-process worker running from `/workspace` with access ONLY to input `scan_*.npz` files (no ground truth on disk). Resets Python/NumPy/PyTorch seeds to `0`, instantiates a fresh `FeatureBank().eval()` per pair under `torch.no_grad()`, validates feature schema (`(2, C_0, 48, 48)` & `(2, C_1, 96, 96)`, `2 <= C <= 8`, dense CPU `float32`, finite, `|x| <= 128`), and writes ONLY numeric feature tensors to disk.
- `tests/verify_main.py`: Enforces `models/lku2d.py` modification, byte-identical `solver/*.py` hashes (plus no extra `.py` files under `solver/`), worker timeout (`<= 480s`), combined peak RSS (`<= 3072 MiB`), determinism & call-order independence (re-running pairs `[71, 35, 0]` in reversed order in a second worker and verifying `max_abs_diff <= 1e-5`), downstream `solver.diffeo.register(features, marks)` execution, per-pair discrete physical guards (`finite U`, `det J(U) >= 0.39` on all of $M$, `||U|| <= 17.0` on all of $M$), 60 per-regime float64 SLAs, and 5 pooled float64 SLAs (**73 total checks across 15 families**).

### 12 Hidden Acquisition Regimes

| Regime | Key Clinical / Physical Stressors |
|---|---|
| `R01_baseline_systolic_contraction` | Physiological systolic contraction, moderate wrapping, focal motion, mild dropout |
| `R02_large_displacement_multiwrap` | Large displacement (`11–15.6 px`, 2–3.5 tag cycles) at short pitch (`4.2–5.6 px`), period-slip outliers |
| `R03_short_anisotropic_pitch` | Strongly anisotropic tag pitch (`4.0–4.6` vs `7.4–9.0 px`, swapped across pairs) |
| `R04_strong_phase_inhomogeneity` | Strong smooth $B_0$/gradient spatial phase offset fields (`||grad b|| in [0.036, 0.046]`) |
| `R05_high_noise_low_snr` | High additive complex thermal noise near ceiling (`sigma_fix in [0.24, 0.295]`, `sigma_mov in [0.22, 0.285]`) |
| `R06_wide_dropout_sector` | Wide transmural dropout sector $W$ (`46°–64°`) with superposed interfering tissue ghost (`C_w ~ 0.30`) inside $W$ |
| `R07_superposed_tissue_interference` | Superposed interfering tissue tag on wall (`C_wall = 0.24`) and inside dropout $W$ (`C_w ~ 0.45`) |
| `R08_adversarial_track_outliers` | Low track count (`K in [12, 18]`) with max `floor(K/3)` coherent-biased & period-slip outliers |
| `R09_strong_torsion_and_thickening` | Hyperdynamic torsion, strong incompressible differential radial thickening (`dA in [145, 240]`), wide area change |
| `R10_regional_dysfunction_asymmetric` | Eccentric/asymmetric LV wall with 4 focal hypokinetic/hypercontractile regional bumps |
| `R11_amplitude_fading_and_background_bleed` | Severe spatial & anisotropic amplitude fading (`0.32–1.18`) + strong conflicting background tags (`0.85–1.18`) |
| `R12_combined_compound_stress` | Simultaneous multi-wrap, anisotropic pitch, B0 drift, elevated noise, dropout+ghosting, background bleed, max outliers |

---

## 3. Master Comparison Table: Controls vs Role A Oracle vs General Solver vs Ceilings

All runs evaluated on the exact 72-pair blind verifier (`73` checks total), offline on 2 CPUs (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`). Private controls are stored under `authoring/bme-298-medicalimage-deep-implicit-optimiz/b-controls/`.

| Candidate | Reward | Pass/73 | Wall mm (`<=0.229`) | Area err (`<=0.0265`) | Strain err (`<=0.044`) | Tag mis (`<=0.083`) | Rough px (`<=0.0375`) | Time (s) | RSS (MiB) | Failed Families |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` (Harbor `nop`) | **0.0** | 6/73 | 9.2740 | 0.3714 | 0.5373 | 0.5572 | 0.6737 | 6.99 | 1084.6 | 15/15 (integrity, bounds, all 12 regimes, pooled) |
| `ctrl2_bypass` (tampers `solver/diffeo.py`) | **0.0** | 4/73 | — | — | — | — | — | 100.30 | 1079.9 | 15/15 (`integrity_solver_unchanged` blocks registration) |
| `ctrl3_wrapped_tags` (denoised wrapped cos/sin) | **0.0** | 7/73 | 9.3596 | 0.3331 | 0.5419 | 0.2484 | 0.5887 | 14.07 | 1083.5 | 14/15 (bounds, all 12 regimes, pooled) |
| `ctrl3b_marks_only` (RANSAC + TPS on marks only) | **0.0** | 21/73 | 1.0654 | 0.2393 | 0.2205 | 0.4815 | 0.0234 | 8.68 | 1082.7 | 13/15 (all 12 regimes 4/5 axes, pooled 4/5) |
| `ctrl4_strong_competent` (classical HARP + RANSAC-affine + exact biharmonic + linear coords) | **0.0** | 41/73 | 0.2493 | 0.0631 | 0.0593 | 0.0766 | 0.0326 | 111.58 | 1109.8 | 14/15 (`max_norm=19.24`, pooled 3/5, all 12 regimes; 7 fail 2–5 axes) |
| **Role A `oracle` (Harbor `oracle`, `solution/material.py`)** | **0.0** | **57/73** | **0.1790** | **0.0387 (FAIL)** | **0.0412** | **0.0553** | **0.0224** | **7.37** | **1085.4** | **10/15 (pooled `area_err`, 9 regimes: R01, R03, R05, R06, R07, R09, R10, R11, R12)** |
| **General Physics Probe (`b-controls/probe_solvable.py`)** | **1.0** | **73/73** | **0.1005** | **0.0145** | **0.0192** | **0.0371** | **0.0162** | **27.20** | **1083.0** | **0/15 (all 73 checks pass; worst-regime headroom 26.7%–58.4%)** |

### Per-Regime Breakdown: Role A Oracle (`solution/material.py`) vs `ctrl4_strong_competent` vs `probe_solvable.py` vs Ceilings

Regime ceilings: `wall_mm <= 0.279`, `area_err <= 0.0307`, `strain_err <= 0.049`, `tag_mis <= 0.090`, `rough <= 0.0435`.

| Regime | Oracle `wall` | Oracle `area` | Oracle `strain` | Oracle `tag` | Oracle `rough` | Oracle Status | `ctrl4` Fail Axes | `probe_solvable` (`wall / area / strain / tag / rough`) |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `R01_baseline_systolic_contraction` | 0.1001 | **0.0327** | 0.0308 | 0.0415 | 0.0174 | FAIL (1/5: area) | 1/5 | 0.0576 / 0.0109 / 0.0131 / 0.0248 / 0.0138 (PASS) |
| `R02_large_displacement_multiwrap` | 0.0939 | 0.0287 | 0.0292 | 0.0495 | 0.0190 | PASS | 1/5 | 0.0569 / 0.0108 / 0.0132 / 0.0268 / 0.0161 (PASS) |
| `R03_short_anisotropic_pitch` | 0.1092 | **0.0366** | 0.0323 | 0.0487 | 0.0212 | FAIL (1/5: area) | 2/5 | 0.0666 / 0.0119 / 0.0147 / 0.0277 / 0.0160 (PASS) |
| `R04_strong_phase_inhomogeneity` | 0.1075 | 0.0287 | 0.0303 | 0.0410 | 0.0209 | PASS | 1/5 | 0.0685 / 0.0111 / 0.0149 / 0.0268 / 0.0174 (PASS) |
| `R05_high_noise_low_snr` | 0.1358 | **0.0341** | 0.0373 | 0.0538 | 0.0215 | FAIL (1/5: area) | 1/5 | 0.1128 / 0.0180 / 0.0250 / 0.0469 / 0.0181 (PASS) |
| `R06_wide_dropout_sector` | **0.4010** | **0.0559** | **0.0697** | 0.0514 | 0.0277 | FAIL (3/5: wall, area, strain) | 3/5 | 0.1706 / 0.0185 / 0.0267 / 0.0295 / 0.0153 (PASS) |
| `R07_superposed_tissue_interference` | **0.3813** | **0.0561** | **0.0719** | 0.0874 | 0.0304 | FAIL (3/5: wall, area, strain) | 4/5 | 0.1986 / 0.0195 / 0.0302 / 0.0660 / 0.0171 (PASS) |
| `R08_adversarial_track_outliers` | 0.1015 | 0.0270 | 0.0290 | 0.0433 | 0.0191 | PASS | 1/5 | 0.0642 / 0.0116 / 0.0143 / 0.0285 / 0.0159 (PASS) |
| `R09_strong_torsion_and_thickening` | 0.1329 | **0.0482** | 0.0368 | 0.0589 | 0.0265 | FAIL (1/5: area) | 5/5 | 0.0720 / 0.0120 / 0.0142 / 0.0315 / 0.0167 (PASS) |
| `R10_regional_dysfunction_asymmetric` | 0.1136 | **0.0331** | 0.0324 | 0.0492 | 0.0196 | FAIL (1/5: area) | 2/5 | 0.0796 / 0.0156 / 0.0184 / 0.0328 / 0.0175 (PASS) |
| `R11_amplitude_fading_and_background_bleed` | 0.1175 | **0.0318** | 0.0325 | 0.0519 | 0.0196 | FAIL (1/5: area) | 3/5 | 0.0905 / 0.0156 / 0.0199 / 0.0411 / 0.0150 (PASS) |
| `R12_combined_compound_stress` | **0.3535** | **0.0512** | **0.0617** | 0.0875 | 0.0265 | FAIL (3/5: wall, area, strain) | 4/5 | 0.1685 / 0.0185 / 0.0261 / 0.0630 / 0.0158 (PASS) |
| **Pooled (12 regimes)** | 0.1790 | **0.0387** | 0.0412 | 0.0553 | 0.0224 | **FAIL (pooled area)** | **FAIL (3/5 + max_norm)** | **0.1005 / 0.0145 / 0.0192 / 0.0371 / 0.0162 (PASS)** |

---

## 4. Exact Counterexamples & Actionable One-Pass Repair Guidance for Role A

### Defect 1: Linear-only radial basis (`solution/material.py` lines 37–41 & 79)
- **Root cause**: `solution/material.py` defines `d = (r - 21) / 7` and `basis = np.stack(harmonics + [h * d for h in harmonics[:11]], -1)`, restricting radial dependence to strictly linear functions of $r$ with hardcoded radius `21` and scale `7`, and applies hardcoded inner taper `disp *= np.clip(r[..., None] / 9, 0, 1)`.
- **Exact counterexample**: Projecting exact noise-free incompressible radial thickening $r_{\text{ED}} = \sqrt{r_{\text{ES}}^2 \cdot s + \Delta A}$ (`R09_strong_torsion_and_thickening` with `dA in [145, 240]`, `true_rough = 0.0138 px`, `min_detJ = 0.802`) directly onto `solution/material.py`'s basis via noiseless OLS yields `area_err = 0.0484` (> `0.0307` limit by +58%) purely from basis truncation! Even clean `R01` has a noiseless basis floor of `area_err = 0.0285` (> `0.0265` pooled limit).
- **One-pass fix**:
  1. Compute `r0 = r[m].mean()`, `r_scale = max(r[m].std(), 2.5)`, `d = (r - r0) / (2 * r_scale)` dynamically from `mask` (instead of hardcoded `(r - 21) / 7`), and taper strictly inside the blood pool below `0.7 * r[m].min()` (instead of hardcoded `r / 9`).
  2. Include quadratic transmural radial modes `[h * (d * d) for h in harmonics[:5]]` (with appropriate smoothness regularization) so nonlinear incompressible radial thickening is faithfully represented without overfitting noise.

### Defect 2: Dropout-sector interference lock-in (`solution/material.py` lines 48–75)
- **Root cause**: When coherent superposed interfering tissue tags ($C_w \in [0.25, 0.45]$) overlap the attenuated dropout sector $W$ (`R06`, `R07`, `R12` — explicitly anticipated by `CONTRACT.md`), `solution/material.py` initializes from `coef = 0` using short-baseline phase differences (`cross = z * shift(z).conj()`, `strength = min(|cross|, 0.6)`) with high-order angular harmonics (up to order 10). The coherent interfering tag inside $W$ pulls `coef` inside $W$ toward the interfering tissue's motion; subsequently, per-channel refinement `weights = min(1, (amp/0.8)**2) / (1 + (phase/1.15)**4)` locks onto that false minimum, yielding `1.55–2.08 mm` error inside $W$ while $M \setminus W$ stays `0.08–0.16 mm`.
- **One-pass fix**:
  1. Initialize `coef` from a globally robust RANSAC / IRLS fit to `marks` (before incorporating dense tag observations), or strongly regularize high angular orders during initialization so a single contaminated sector cannot bend the initial field onto wrong tissue.
  2. In circular-innovation refinement, use **joint cross-channel** robust phase-residual weighting (e.g., `1 / (1 + (sum((phase / p_scale)**2))**2)`) so pixels inside $W$ carrying inconsistent interfering-tissue phase in either direction are cleanly rejected rather than locked in.
  3. Normalize masked Gaussian smoothing (`smooth(fixed * m, sigma) / max(smooth(m, sigma), 1e-4)`) to prevent boundary amplitude drop-off near endocardial/epicardial borders.

### Native Harbor Verification Summary
- `harbor run ... -a oracle`: `reward = 0.0` (`57/73` pass, `0` Harbor exceptions, `7.37s` verify / `22s` total, `1085.4 MiB` RSS).
- `harbor run ... -a nop`: `reward = 0.0` (`6/73` pass, `0` Harbor exceptions, `6.99s` verify / `23s` total, `1084.6 MiB` RSS).
- Manual Docker image `bmebench-b-bme-298-medicalimage-deep-implicit-optimiz:verify` removed; zero orphaned containers.
