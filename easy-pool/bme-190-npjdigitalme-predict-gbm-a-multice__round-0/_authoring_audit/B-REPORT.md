# Role B Blind Independent Verification Report — `bme-190-npjdigitalme-predict-gbm-a-multice`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero leaks of paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirrors. Upstream Apache 2.0 `LICENCE` intact.
- **Container & Runtime Contract**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user (Harbor Codex compatible), pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, CPU-only (`gpus = 0`), `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Confirmed genuine two-stage biomedical systems pipeline adapted from the upstream longitudinal brain radiotherapy recurrence evaluation codebase (`preprocessing/norm_ss_coregistration.py`, `evaluation/evaluate.py`, `evaluation/metrics.py`, `pipeline.py`), requiring inverse-consistent diffeomorphic 3D nonlinear bimodal (T1c/T2) MRI registration under surgical resection cavity collapse, receive-field bias, intensity drift, ghosting, slice attenuation, and additive noise, coupled in-memory with exact physical-space anisotropic radiotherapy target planning (15 mm Euclidean CTV margin, equal-volume iso-volumetric top-K plan with full-grid distance-fade fallback and deterministic C-order flat-index tie-breaking) and fractional recurrence coverage quantification.
- **Contract Clarity**: `environment/CONTRACT.md` has zero ambiguity, contradiction, or undocumented tie-breaks.

## 2. Independent Blind Hidden Verifier Architecture (`tasks/.../tests/`)
Designed and written strictly from `environment/CONTRACT.md` before inspecting `solution/` or Role A private files. Harbor 0.28.0 copies `tests/` into `/tests/` inside the main container and runs `/tests/test.sh` offline (`allow_internet = false`) in a fresh isolated Python 3 interpreter with `trap cleanup EXIT`, 2-thread caps, and 585s timeout guard.

Files:
- `tests/test.sh`: Executable wrapper configuring thread limits, isolated temp cleanup, timeout/crash handling, and guaranteed `/logs/verifier/results.json` + `/logs/verifier/reward.txt` emission.
- `tests/b_metrics.py`: Independent float64 implementations of trilinear clamped sampling (`order=1, mode='nearest'`), centred/one-sided physical Jacobian determinant `det(I + Du)`, two-direction physical round-trip RMS, exact physical Plan 0 (15 mm EDT) and Plan 1 (top-K with full-grid `D` distance-fade fallback in `float32(1-d/D)` and larger C-order flat-index tie-breaking), recurrence transport L1 error, and exact `(2, 2)` fractional coverage.
- `tests/b_phantom_gen.py`: Independent 3D longitudinal skull-stripped T1c/T2 brain MRI digital phantom generator with lobulated cortex, bilateral CSF ventricles, folded cortical gyri/sulci, deep gray nuclei, baseline necrosis/edema/enhancing tumor bed, global affine + smooth centimetre-scale residual + radial reverse-direction surgical cavity expansion `g*`, exact numerical trilinear inverse `f*`, exact `order=3` prefiltered spline clean follow-up generation, perturbed follow-up skull support, surgical resection cavity (label 4) + peri-cavitary/satellite recurrence + follow-up edema, acquisition artifacts, and biased infiltration risk scores across **12 hidden regimes × 6 independent pairs = 72 graded pairs** plus **3 dedicated planning-geometry unit edge cases**.
- `tests/b_grader.py`: Enforces 8 verification families (**144 total mandatory checks**, conjunctive `reward = 1.0` iff 144/144 pass).

### Verification Families (8 Families, 144 Checks)
1. `integrity_and_antibypass` (11 checks): Exact SHA-256 preservation of `pipeline.py`, `evaluation/metrics.py`, `evaluation/__init__.py`, `preprocessing/__init__.py`; mandatory modification of `preprocessing/norm_ss_coregistration.py` and `evaluation/evaluate.py`; ordinary Python function & module checks for all 5 contracted functions; module-global call-interception wrappers verified on every case; read-only (`writeable=False`) NumPy input arrays.
2. `planning_geometry_unit_edge_cases` (3 checks):
   - `U1_aniso_margin_and_score_ties`: Anisotropic `(3.0, 5.0, 6.0)` mm 15 mm margin + score tie plateau verifying larger C-order flat-index selection.
   - `U2_fade_fallback_fullgrid_D_and_ties`: Offset brain with exterior padding verifying `D` is computed over the *entire* grid (not just `brain`) with anisotropic spacing `(3.0, 4.0, 5.0)` mm and exact float32 fade tie-breaking.
   - `U3_zero_recurrence_denominator`: Verifies `coverage == 1.0` cleanly when recurrence mass vanishes.
3. `per_pair_safeguards_and_exact_plans` (72 checks): For every pair across all 12 regimes, verifies schema/dtype/finiteness, all 5 module-global hooks invoked, exact binary match of Plan 0 and Plan 1, coverage agreement `<= 1e-7` against recomputed `f`, `max(|f|, |g|) <= 25.0` mm, `0.30 <= det(I + Du) <= 2.85` at every voxel including exterior, round-trip RMS `<= 0.085` mm, and `max |C(P, R) - C(P, R*)| <= 0.04`.
4. `causality_determinism_statelessness` (4 checks): Re-runs cached subjects after all 72 pairs to verify deterministic stateless outputs (`plans` bit-exact, `f, g` within `1e-6`), and perturbs follow-up `post, follow, parameters` while holding baseline inputs fixed to prove zero follow-up leakage into target plans.
5. `pooled_registration_and_transport_slas` (4 checks): Pooled arithmetic means over all 72 pairs against `CONTRACT.md` limits (`0.174 mm`, `0.175 mm`, `0.0189`, `0.0427`).
6. `per_regime_low_noise_slas` (28 checks = 7 regimes × 4 axes): Separate means within each low-noise regime (`sigma <= 0.008`: `R01` clean anisotropic, `R02` strong cavity collapse, `R03` affine misalignment, `R04` slice attenuation, `R05` displaced ghosting, `R06` multifocal pathology, `R07` fallback + score ties + extreme `[28,48]` / `[3,6] mm` geometry) against low-noise limits (`0.183 mm`, `0.189 mm`, `0.0191`, `0.044`).
7. `per_regime_high_noise_slas` (20 checks = 5 regimes × 4 axes): Separate means within each higher-noise regime (`sigma > 0.008`: `R08` high-noise standard, `R09` strong coil bias, `R10` intensity drift, `R11` high-noise cavity + multifocal pathology, `R12` compound multi-artifact stress + fallback/ties) against higher-noise limits (`0.270 mm`, `0.322 mm`, `0.028`, `0.074`).
8. `resource_and_budget_checks` (2 checks): Peak RSS `<= 3072 MiB` (3 GiB) and total elapsed wall time `<= 600 s`.

## 3. Discrimination Matrix (5 Independent Wrong Controls vs Oracle)
All private control scripts live strictly under `authoring/bme-190-npjdigitalme-predict-gbm-a-multice/b-controls/`. Every control was evaluated inside Docker (`--cpus=2`, 2-thread caps) against the exact frozen `/tests/test.sh`:

| Candidate | Reward | Pass / Total | Per-Regime SLAs Failed | Pooled Disp (mm) `<=0.174` | Pooled Target (mm) `<=0.175` | Pooled LogVol `<=0.0189` | Pooled Transport `<=0.0427` | Primary Rejection Modes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` (starter untouched) | **0.0** | 15 / 144 | 48 / 48 | 3.1579 | 3.0316 | 0.03926 | 0.5268 | Both files unmodified; unit-voxel planning fails 3/3 unit & 72/72 pairs; all 52 SLAs fail |
| `ctrl2_bypass` (inlined logic, bypasses module globals) | **0.0** | 13 / 140 | 48 / 48 | n/a | n/a | n/a | n/a | Missing module-global hook invocations (`affine_pre_to_post_mm`, `create_standard_plan`, `topk_plan`) on all unit & graded cases |
| `ctrl3_decoupled` (exact planning + naive uncoupled optical flow) | **0.0** | 67 / 144 | 48 / 48 | 3.0205 | 2.9177 | 0.03888 | 0.5125 | All 4 pooled & 48/48 regime SLAs fail; per-pair coverage safeguards fail |
| `ctrl4_strong_demons` (exact planning + 2-ch GN affine + multi-scale active Demons + exact trilinear inverse) | **0.0** | 82 / 144 | 48 / 48 | 0.4667 | 0.6951 | 0.03223 | 0.1602 | Passes integrity, unit planning, causality, J & round-trip; fails 10/72 coverage safeguards, 4/4 pooled & 48/48 regime SLAs |
| `ctrl4b_strong_lbfgs_ffd` (exact planning + PyTorch multi-res 3D FFD + joint gain + Huber + L-BFGS + exact trilinear inverse) | **0.0** | 88 / 144 | 45 / 48 | 0.4582 | 0.5693 | 0.02617 | 0.1369 | Passes integrity, unit planning, causality, J & round-trip; fails 7/72 coverage safeguards, 4/4 pooled & 45/48 regime SLAs |
| **Harbor `oracle`** | **1.0** | **144 / 144** | **0 / 48** | **0.1243** | **0.1347** | **0.01526** | **0.0332** | All 8 families & 144/144 checks pass |

## 4. Native Harbor 0.28.0 Double Baseline Results & Oracle Headroom
Executed via native `harbor run -e docker`:
- **`harbor -a oracle`**: `reward = 1.0`, `0` exceptions, **144/144 passed**, verifier runtime **41.06 s** (**14.6×** below `verifier.timeout_sec = 600.0 s`), peak RSS **163.56 MiB** (<= 3072 MiB).
- **`harbor -a nop`**: `reward = 0.0`, `0` exceptions, **15/144 passed** (129 failed), verifier runtime **23.35 s**.

### Oracle Pooled & Per-Regime Continuous SLA Headroom
Every continuous SLA (4 pooled + 48 per-regime = 52 axes) passes with **>= 16.55%** fair headroom (minimum across all 52 axes: `R12_high_noise_compound_stress_log_vol` at **16.55%**):

| Scope / Regime | Tier | Disp (mm) | Limit (Hdrm) | Target (mm) | Limit (Hdrm) | LogVol | Limit (Hdrm) | Transport | Limit (Hdrm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled (72 pairs)** | pooled | **0.12434** | 0.174 (**28.5%**) | **0.13474** | 0.175 (**23.0%**) | **0.01526** | 0.0189 (**19.2%**) | **0.03324** | 0.0427 (**22.2%**) |
| `R01_baseline_clean_aniso` | low | 0.07180 | 0.183 (60.8%) | 0.06556 | 0.189 (65.3%) | 0.00999 | 0.0191 (47.7%) | 0.01641 | 0.044 (62.7%) |
| `R02_strong_cavity_collapse` | low | 0.07617 | 0.183 (58.4%) | 0.06488 | 0.189 (65.7%) | 0.01025 | 0.0191 (46.4%) | 0.01532 | 0.044 (65.2%) |
| `R03_affine_misalignment` | low | 0.08796 | 0.183 (51.9%) | 0.08312 | 0.189 (56.0%) | 0.01237 | 0.0191 (35.3%) | 0.02209 | 0.044 (49.8%) |
| `R04_slice_attenuation` | low | 0.11276 | 0.183 (38.4%) | 0.09764 | 0.189 (48.3%) | 0.01279 | 0.0191 (33.0%) | 0.02726 | 0.044 (38.0%) |
| `R05_displaced_ghosting` | low | 0.11295 | 0.183 (38.3%) | 0.12824 | 0.189 (32.2%) | 0.01266 | 0.0191 (33.7%) | 0.02934 | 0.044 (33.3%) |
| `R06_multifocal_pathology` | low | 0.09171 | 0.183 (49.9%) | 0.09756 | 0.189 (48.4%) | 0.01123 | 0.0191 (41.2%) | 0.02165 | 0.044 (50.8%) |
| `R07_fallback_ties_extreme_geom` | low | 0.09519 | 0.183 (48.0%) | 0.09602 | 0.189 (49.2%) | 0.01287 | 0.0191 (32.6%) | 0.02728 | 0.044 (38.0%) |
| `R08_high_noise_standard` | high | 0.14182 | 0.270 (47.5%) | 0.13788 | 0.322 (57.2%) | 0.01715 | 0.0280 (38.8%) | 0.02806 | 0.074 (62.1%) |
| `R09_strong_coil_bias` | high | 0.16855 | 0.270 (37.6%) | 0.17058 | 0.322 (47.0%) | 0.02286 | 0.0280 (18.4%) | 0.04209 | 0.074 (43.1%) |
| `R10_intensity_drift` | high | 0.15002 | 0.270 (44.4%) | 0.18124 | 0.322 (43.7%) | 0.01956 | 0.0280 (30.2%) | 0.05734 | 0.074 (22.5%) |
| `R11_high_noise_cavity_path` | high | 0.16712 | 0.270 (38.1%) | 0.26247 | 0.322 (18.5%) | 0.01810 | 0.0280 (35.4%) | 0.05812 | 0.074 (21.5%) |
| `R12_high_noise_compound_stress` | high | 0.21605 | 0.270 (20.0%) | 0.23164 | 0.322 (28.1%) | 0.02337 | 0.0280 (16.6%) | 0.05394 | 0.074 (27.1%) |

### Per-Pair Safeguards Across All 72 Pairs (Oracle)
- Worst round-trip RMS: `0.02161 mm <= 0.085 mm`
- Jacobian determinant range (full grid including exterior): `[0.7121, 1.3955]` inside `[0.30, 2.85]`
- Max displacement component magnitude: `21.943 mm <= 25.0 mm`
- Worst absolute coverage error vs ground truth: `0.01905 <= 0.04`
- Exact binary Plan 0 & Plan 1 match: `72/72` (+ `3/3` unit edge cases)

## 5. Verdict
`ready_for_c`. Temporary verification image `bmebench-b-bme-190-npjdigitalme-predict-gbm-a-multice:verify` has been removed and zero stray containers remain.
