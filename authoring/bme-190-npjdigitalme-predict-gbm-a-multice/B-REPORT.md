# Role B Blind Independent Verifier Report — `bme-190-npjdigitalme-predict-gbm-a-multice` (Round 2)

## 1. Pre-Check, Authenticity & Day-1 Anonymity Audit

- **Blind Independence**: The entire hidden verifier suite (`tests/test.sh`, `tests/phantom_gen.py`, `tests/metrics_verifier.py`, `tests/run_verifier.py`) was independently designed and implemented strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before inspecting `solution/`.
- **SHA-256 Manifest Verification**: All 12 solver-visible files under `tasks/bme-190-npjdigitalme-predict-gbm-a-multice/` match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**` (only standard Apache 2.0 URLs in `environment/LICENCE`).
- **Base Image & User**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, and enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Confirmed. The task integrates directly through the upstream-derived longitudinal registration (`preprocessing/norm_ss_coregistration.py`) and radiotherapy target coverage (`evaluation/evaluate.py`, `evaluation/metrics.py`) modules via the immutable `pipeline.evaluate` entry point, with coupled MRI acquisition physics, diffeomorphic invariants, conservative two-way mass transport, and causal target freezing.

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container architecture (no `tests/Dockerfile`):

- `tests/test.sh` (`chmod +x`): sets 2-thread CPU caps, cleans temp directory via `trap cleanup EXIT`, invokes `timeout -k 10 585 python3 /tests/run_verifier.py /logs/verifier/results.json /logs/verifier/reward.txt`, and writes valid fallback failure JSON + `0.0` reward on crash/timeout.
- `tests/phantom_gen.py`: deterministic, seed-salted synthetic longitudinal brain MRI & multi-artifact acquisition generator strictly implementing every equation and parameter bound in `CONTRACT.md` (anisotropic grids `S in [28,32]^3`, `spacing in [3.4,5.4]` mm, multi-scale brain anatomy with WM/GM/gyri/sulci/ventricles/lesion, reverse affine + smooth residual + ~18 mm cavity expansion `g*`, exact trilinear numerical inverse `f*`, independently perturbed follow-up support, zero-sum 4-packet rigid motions `t[m,k]`/`omega[m,k]` and gains `a[m,k]`, shared opposing phase distortion `B` with Jacobian intensity modulation `1 + s D_0 B`, pathology replacement on `follow != 0`, per-channel smooth receive bias/scale/offset, interior axial slice attenuation & shifted axial ghosts, ordered slice-history readout `rho=0.28` (+axis 2) / `rho=0.34` (-axis 1), and Gaussian readout noise).
- `tests/metrics_verifier.py`: independent reference implementation of physical-mm Plan 0 / top-K Plan 1 (with anisotropic `float32(1-d/D)` fallback and larger C-order flat index tie-breaking), trilinear occupancy & conservative clamped mass deposit, centered/one-sided Jacobian `J(u)` and trace-free Green-Lagrange strain `S(u)`, vectorized 6-tetrahedra-per-cell strict orientation check, two-way round-trip residual, adjoint duality (`1e-9`), and joint patient risk bound.
- `tests/run_verifier.py`: executes **8 hidden test families** (**45 structured checks**, **160 independent interleaved longitudinal pairs**):
  1. `F1_integrity_and_contract`: immutable file SHA-256 verification, required edits on both target modules, ordinary Python function checks, runtime module-global call-hook observation (`register_recurrence` 1× with `affine_pre_to_post_mm` >= 1×; `evaluate_tumor_model` 3× with `create_standard_plan` & `topk_plan` >= 3× per pair), read-only input immutability, and external-process blocking during calls.
  2. `F2_direct_evaluator_unit`: 4 standalone unit tests of `evaluate_tumor_model` covering anisotropic physical 15 mm margin + unclipped mass (`>1`), exact score tie-breaking + empty recurrence (`1.0`), sparse scores (`<K` positive) with anisotropic off-brain `D` fallback, and fully positive grid.
  3. `F3_regime_motion` (40 pairs): upper-range packet translation/rotation/gain stress + all 5 Motion ceilings & per-pair safeguards.
  4. `F4_regime_distortion` (40 pairs): coherent + smooth opposing phase distortion `B` (up to `±4 mm`, `|D_0 B| <= 0.56`) & signal compression `(1 + s D_0 B)` stress + all 5 Distortion ceilings & safeguards.
  5. `F5_regime_resection` (40 pairs): extensive resection cavity (`follow == 4`), reverse expansion (~18 mm), and satellite recurrence foci + all 5 Resection ceilings & safeguards.
  6. `F6_regime_compound` (40 pairs): coexisting strong packet motion, strong phase distortion, resection, axial slice attenuation, axial ghosts, receive bias, and readout recurrence + all 5 Compound ceilings & safeguards.
  7. `F7_pooled_cohort_and_safeguards`: all 5 Pooled cohort ceilings across 160 pairs, 160/160 safeguard summary, wall budget (`<= 585 s`), and peak RSS budget (`<= 3072 MiB`).
  8. `F8_determinism_and_causal_invariance`: exact replay across all 4 regimes (identical plans, `max |Δf|, |Δg| <= 1e-6 mm`) + causal invariance under strongly perturbed follow-up intensities, labels, and affine translations (identical plans).

## 3. Wrong-Control Discrimination Matrix (5 Controls, All Failed `0.0`)

Private control implementations are stored in `authoring/bme-190-npjdigitalme-predict-gbm-a-multice/b-controls-r2/` (and `a-controls/r1_winner/` for Control 5), never inside `tasks/`.

| Run | Reward | Checks Passed | Failed Families (of 8) | Safeguards (of 160) | Pooled Disp (mm) | Pooled Target (mm) | Pooled Log J | Pooled Strain | Pooled Transport | Wall (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor Oracle** | **1.0** | **45/45** | **0/8** | **160/160** | **0.11583** | **0.09186** | **0.01230** | **0.01501** | **0.01906** | **69.50** | **138.6** |
| Ctrl 1: Harbor `nop` | 0.0 | 11/45 | 7/8 (`F1..F7`) | 0/160 | 3.39219 | 3.33730 | 0.10793 | 0.09927 | 0.56592 | 25.11 | 120.2 |
| Ctrl 2: `standalone-bypass` | 0.0 | 11/45 | 7/8 (`F1..F7`) | 0/160 | 3.39219 | 3.33730 | 0.10793 | 0.09927 | 0.56592 | 24.81 | 117.9 |
| Ctrl 3: `decoupled-static` | 0.0 | 16/45 | 5/8 (`F3..F7`) | 0/160 | 2.34202 | 2.58432 | 0.09440 | 0.08517 | 0.45255 | 35.16 | 132.1 |
| Ctrl 4: `strong-competent-baseline` | 0.0 | 28/45 | 3/8 (`F4,F6,F7`) | 146/160 | 0.18443 | 0.17185 | 0.01762 | 0.02082 | 0.03472 | 56.42 | 138.9 |
| Ctrl 5: Archived `r1-winner` | 0.0 | 16/45 | 5/8 (`F3..F7`) | 0/160 | 0.92232 | 0.75178 | 0.07496 | 0.06592 | 0.14191 | 128.01 | 382.3 |

### Strong Competent Baseline (`Ctrl 4`) Regime Failure Breakdown

`Ctrl 4` implements exact physical evaluation (`F1`, `F2`, `F8` all pass), exact directional slice-history inversion (`rho=0.28/0.34`), `follow != 0` masking, cavity expansion prior, multiresolution joint L-BFGS-B optimization over 3D DCT displacement, smooth receive bias, zero-sum 3D packet rotations/translations/gains, shared phase `B`, Huber robust loss, and exact trilinear inverse `f` — omitting only nonlinear warp composition `p = q + g(q)` and phase Jacobian density `(1 + s D_0 B)`. It fails **3/8 families** (`F4_regime_distortion`, `F6_regime_compound`, `F7_pooled_cohort_and_safeguards`), **15/25 continuous ceilings**, and **14/160 per-patient safeguards**:

- `F4_regime_distortion`: `35/40` safeguards, disp `0.2260 > 0.182`, target `0.2328 > 0.167`, logJ `0.02172 > 0.01795`, strain `0.02509 > 0.022`, transport `0.04995 > 0.0291` (5/5 ceilings failed).
- `F6_regime_compound`: `31/40` safeguards, disp `0.2557 > 0.194`, target `0.2506 > 0.206`, logJ `0.02485 > 0.01752`, strain `0.02764 > 0.02242`, transport `0.04666 > 0.0357` (5/5 ceilings failed).
- `F7_pooled_cohort_and_safeguards`: `146/160` safeguards, disp `0.18443 > 0.162`, target `0.17185 > 0.166`, logJ `0.01762 > 0.01598`, strain `0.02082 > 0.01942`, transport `0.03472 > 0.02887` (5/5 ceilings failed).

### Archived Round 1 Winner (`Ctrl 5`) Failure Breakdown

The archived Round 1 winning strategy fails **5/8 families** (`F3..F7`), **25/25 continuous ceilings**, and **160/160 per-patient safeguards** (pooled disp `0.92232 mm`, transport `0.14191`).

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

- **Harbor `oracle`**: `reward.txt = 1.0`, `0` Harbor exceptions, verifier runtime `69.50 s` (`verifier.timeout_sec = 600.0 s` = **8.63×** oracle verify time >= 4×), peak RSS `138.6 MiB` (<= `3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` Harbor exceptions, verifier runtime `25.11 s`, peak RSS `120.2 MiB`.
- **Oracle Continuous Headroom**: Strictly **>= 15.22%** on all 25 continuous ceilings (minimum `+15.22%` on `Compound:log_volume_change`).

| Scope | Axis | Ceiling | Oracle Mean | Strong Baseline | Headroom | Status |
|---|---|---:|---:|---:|---:|---|
| Pooled | Displacement (mm) | 0.162 | 0.11583 | 0.18443 | +28.50% | PASS |
| Pooled | Target disp (mm) | 0.166 | 0.09186 | 0.17185 | +44.67% | PASS |
| Pooled | Log volume change | 0.01598 | 0.01230 | 0.01762 | +23.02% | PASS |
| Pooled | Shape strain | 0.01942 | 0.01501 | 0.02082 | +22.72% | PASS |
| Pooled | Two-way transport | 0.02887 | 0.01906 | 0.03472 | +33.97% | PASS |
| Motion | Displacement (mm) | 0.139 | 0.10760 | 0.12520 | +22.59% | PASS |
| Motion | Target disp (mm) | 0.135 | 0.07928 | 0.09630 | +41.28% | PASS |
| Motion | Log volume change | 0.0147 | 0.01137 | 0.01200 | +22.63% | PASS |
| Motion | Shape strain | 0.0172 | 0.01444 | 0.01542 | +16.04% | PASS |
| Motion | Two-way transport | 0.02535 | 0.01797 | 0.02091 | +29.12% | PASS |
| Distortion | Displacement (mm) | 0.182 | 0.10429 | 0.22600 | +42.70% | PASS |
| Distortion | Target disp (mm) | 0.167 | 0.08744 | 0.23280 | +47.64% | PASS |
| Distortion | Log volume change | 0.01795 | 0.01163 | 0.02172 | +35.20% | PASS |
| Distortion | Shape strain | 0.022 | 0.01464 | 0.02509 | +33.47% | PASS |
| Distortion | Two-way transport | 0.0291 | 0.01866 | 0.04995 | +35.86% | PASS |
| Resection | Displacement (mm) | 0.142 | 0.11670 | 0.13080 | +17.82% | PASS |
| Resection | Target disp (mm) | 0.157 | 0.09559 | 0.10760 | +39.12% | PASS |
| Resection | Log volume change | 0.01425 | 0.01135 | 0.01193 | +20.38% | PASS |
| Resection | Shape strain | 0.01725 | 0.01419 | 0.01513 | +17.72% | PASS |
| Resection | Two-way transport | 0.02635 | 0.01875 | 0.02138 | +28.84% | PASS |
| Compound | Displacement (mm) | 0.194 | 0.13472 | 0.25570 | +30.56% | PASS |
| Compound | Target disp (mm) | 0.206 | 0.10512 | 0.25060 | +48.97% | PASS |
| Compound | Log volume change | 0.01752 | 0.01485 | 0.02485 | +15.22% | PASS |
| Compound | Shape strain | 0.02242 | 0.01676 | 0.02764 | +25.24% | PASS |
| Compound | Two-way transport | 0.0357 | 0.02087 | 0.04666 | +41.53% | PASS |

## 5. Verdict

All pre-checks, independent hidden verifier tests (8 families, 45 checks, 160 pairs), wrong-control discrimination gates (5/5 failed `0.0`, including `strong-competent-baseline` and archived `r1-winner`), native Harbor 0.28.0 double baselines (`oracle=1.0`, `nop=0.0`, 0 exceptions), runtime margin (`8.63×`), memory budget (`138.6 MiB <= 3072 MiB`), and continuous headroom (`>= +15.22%` on all 25 axes) are verified. Task is **`ready_for_c`**.
