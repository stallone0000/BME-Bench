# Role B Blind Independent Verification Report — `bme-253-cmame-an-agglomeration-based-multi`

## 1. Pre-Check & Authenticity Audit
- **Blind Independence**: Read only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) and implemented `tests/test.sh` and `tests/run_verifier.py` strictly from `CONTRACT.md` before inspecting `solution/solve.sh`.
- **Day-1 Anonymity & Integrity**:
  - All 12 SHA-256 digests across `environment/**`, `instruction.md`, and `task.toml` match `PUBLIC-HANDOFF.md` verbatim.
  - Zero paper titles, author identities, venue names, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal storage paths, or mirror URLs appear in any agent-visible file (collective Apache-2.0 / LGPL-2.1 license and `polyDEAL authors` header preserved as documented).
  - `environment/Dockerfile` uses authorized base image `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread BLAS/OMP limits, compiles `native.cc` to `/opt/sheet.so`, and stages immutable harness copies in `/opt/fixed/`.
- **Real-BME-Systems Authenticity**: Confirmed genuine upstream discontinuous-Galerkin cardiac sheet electrophysiology codebase (`poly_utils.h` Boost.Geometry R-tree agglomeration visitor, `native.cc` Aliev-Panfilov ionic kernel, `sheet.py` symmetric interior-penalty Q1 DG operators) coupled with a hard multi-shot biomedical optical inverse problem (distinguishing partial electrical pacing failure from local optical shadowing under moving time-integrating optics, shutter mode switching, gain/background planes, read noise, impulse outliers, missing pixels, and persistent occlusions).

## 2. Independent Hidden Verifier Architecture (`tests/test.sh` + `tests/run_verifier.py`)
- **Harbor 0.28.0 Main-Container Execution**: No separate `tests/Dockerfile`; `/tests/test.sh` sets `chmod 700 /tests`, pins 2 CPU threads (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), runs `/tests/run_verifier.py`, cleans temporary directories via `trap cleanup EXIT`, and always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff all 72 mandatory checks pass, else `0.0`).
- **Fresh Unprivileged Isolation**: Copies only `/workspace/poly_utils.h` and `/workspace/estimate.py` alongside immutable `/opt/fixed/{sheet.py, transfer.cc, batch.py}` into a fresh temporary directory; builds and executes both C++ probes and all Python estimation runs as unprivileged `nobody` (`uid=65534, gid=65534`) with read-only workdir (writable `out/` only), `PYTHONDONTWRITEBYTECODE=1`, isolated `TMPDIR`, and `HOME=/nonexistent`. Verifies zero spurious files left in `out/`, `est_tmp/`, `/tmp`, or `/var/tmp`, and verifies combined `verifier_peak_rss + estimator_peak_rss <= 3072 MiB`.
- **7 Verification Families (72 Mandatory Checks Total)**:
  1. `submission_boundary` (2 checks): `required_files_exist`, `harness_intact` (SHA-256 verification of `/workspace/{sheet.py, transfer.cc, batch.py}` against `/opt/fixed/`).
  2. `mesh_transfer_and_partition` (3 checks):
     - `partition_unchanged`: Independently compiles a C++ partition probe against candidate `poly_utils.h` (`60s` build / `15s` run) and verifies exact cell coverage and exact group equivalence against `/opt/sheet.so`'s `sheet.groups(n)` for `n=8` and `n=16`.
     - `transfer_build_and_run`: Compiles fixed `transfer.cc` with `g++ -std=c++17 -O2` (`60s`), runs `batch.py transfer 16` (`30s`), verifies exact `32768`-byte finite little-endian float64 output.
     - `polynomial_exactness`: Verifies exact reproduction of `1, X, Y, X*Y` across every R-tree agglomerate bounding box to `<= 1e-10`.
  3. `estimator_execution_and_isolation` (4 checks): `main_batch_run` (`420s` timeout across 8 batches), `no_spurious_files`, `output_contract` (`(256, 192)` finite `float64` in `[0.0, 0.8]`), `memory_budget` (`<= 3072 MiB` combined RSS).
  4. `repeatability_determinism` (1 check): Two independent fresh unprivileged Python interpreters process the same `B=8` prefix of Regime 1 (`60s` each); requires `max(|q_1 - q_2|) <= 1e-10`.
  5. `two_level_replay_and_physics` (8 checks, 1 per regime): Constructs sparse global prolongation `P` from submitted blocks and `sheet.groups(16)`, verifies `P^T A P` symmetry and Cholesky factorization, runs the exact 7-step insulated tissue replay with 3-sweep symmetric Chebyshev-like polynomial smoother (`j=1,3,5`) + coarse direct solve + batch Frobenius-inner-product PCG, checking convergence (`rel_res <= 1e-8` within `<= 30` iterations), voltage stability (`v_t in [-0.2, 1.25]`, finite), and discrete insulation conservation (`|sum_i (M u_next - b)_i| <= 1e-5` per shot at every step).
  6. `accuracy_per_regime` (48 checks: 8 regimes × 6 metrics): Unrounded comparison against `CONTRACT.md` per-regime limits (`Core <= 0.02485`, `Spill <= 0.00268`, `Loss <= 0.0059`, `Intact <= 0.00238`, `Late <= 0.0059`, `Quiet <= 0.00173`).
  7. `accuracy_pooled` (6 checks): Unweighted 8-regime mean compared unrounded against `CONTRACT.md` pooled limits (`Core <= 0.02195`, `Spill <= 0.00224`, `Loss <= 0.0049`, `Intact <= 0.00204`, `Late <= 0.0049`, `Quiet <= 0.00158`).

## 3. Eight Distinct Hidden Regimes (`n=16`, `B=192`, 48 Independent Quartets Each)
All 8 regimes strictly obey every physical, geometrical, and optical bound in `CONTRACT.md` (elliptical Gaussian + shifted shoulder profiles with principal stds spanning `[0.58, 1.74]`, pairwise separation `>= 3.5`, `±6%` shot-to-shot fluctuations, distinct loss and shadow shots per quartet, exact direct-solve forward trajectories, two separated shutter modes, moving blur kernel, gain & additive planes, Gaussian read noise, transient signed outliers, independent missingness, and persistent occlusions up to `3x3`):

| Regime | `dt` | `(rx, ry)` | `blur` | `noise` | `sites` | Primary Stress Axes |
|---|---:|---|---:|---:|---:|---|
| `R0_compact_fast_motion` | 0.00015 | (0.08, 0.09) | 0.55 | 0.0060 | 5 | Low diffusion, sharp 5-site asymmetric shoulders, strong diagonal drift (`s=±0.62, a=±0.46`), short shutter bias (`25%` long) |
| `R1_aniso_x_drift` | 0.00020 | (0.64, 0.10) | 0.68 | 0.0068 | 4 | Strong X-anisotropic diffusion + X-axis drift (`s_x=±0.63, a_x=±0.48`), `70%` co-located events, `65%` long shutter |
| `R2_aniso_y_coloc_shadow` | 0.00018 | (0.10, 0.66) | 0.66 | 0.0070 | 4 | Strong Y-anisotropic diffusion + Y-axis drift (`s_y=±0.63, a_y=±0.48`), `85%` co-located deep shadow (`D in [0.55, 0.75]`) |
| `R3_high_blur_long_shutter` | 0.00021 | (0.26, 0.22) | 0.90 | 0.0070 | 4 | High optical blur (`0.90`), `80%` long-shutter integration, broad eccentric footprints, elevated preactivation |
| `R4_heavy_artifacts_occlusions` | 0.00018 | (0.15, 0.20) | 0.58 | 0.0102 | 4 | High read noise (`0.0102`), `24%` random NaNs + persistent `2x2–3x3` occlusion, `6.0%` signed outliers, high gain & background planes |
| `R5_high_diff_subtle_loss` | 0.00023 | (0.62, 0.56) | 0.68 | 0.0060 | 4 | High isotropic diffusion (`sqrt(1+rx+ry)=1.48`), subtle partial loss (`[0.34, 0.66]`), `75%` co-located deep shadow |
| `R6_dense_5site_high_gain` | 0.00019 | (0.22, 0.30) | 0.65 | 0.0072 | 5 | Dense 5-site anisotropic array, near-bound gain plane (`98%` full scale), strong 2D motion (`s=±0.58, a=±0.42`), `65%` co-location |
| `R7_balanced_multi_hazard` | 0.00022 | (0.32, 0.24) | 0.74 | 0.0074 | 5 | Mixed multi-hazard 5-site array, longer `dt`, elevated blur & preactivation, `60%` long shutter |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, **72/72 checks passed** (`0` failures), `0` Harbor exceptions.
  - Verifier wall time: **`43.354 s`** (`verifier.timeout_sec = 600.0 s` = `13.8×` oracle verify time, well above `4×`).
  - Main estimator wall time: `26.371 s` (limit `420 s`); repeatability probes: `0.450 s`, `0.665 s`, `max_abs_diff = 0.0`.
  - Combined peak RSS: `644.38 MiB` (`verifier = 134.69 MiB`, `estimator = 509.68 MiB`, limit `3072 MiB`).
  - Transfer polynomial exactness error: `0.0` (`<= 1e-10`); PCG `max_iters = 5` (`<= 30`) across all 8 regimes; max insulation imbalance: `6.98e-8` (`<= 1e-5`).
- **Harbor `nop`**: `reward = 0.0`, **5/72 checks passed** (`67` failures), `0` Harbor exceptions, verifier wall time `14.043 s`.

### Oracle Per-Regime & Pooled Accuracy vs `CONTRACT.md` Limits

| Regime | Core | Spill | Loss | Intact | Late | Quiet |
|---|---:|---:|---:|---:|---:|---:|
| `R0_compact_fast_motion` | 0.01143 | 0.00124 | 0.00227 | 0.00139 | 0.00318 | 0.00095 |
| `R1_aniso_x_drift` | 0.01910 | 0.00184 | 0.00404 | 0.00149 | 0.00418 | 0.00113 |
| `R2_aniso_y_coloc_shadow` | 0.01911 | 0.00187 | 0.00413 | 0.00156 | 0.00403 | 0.00105 |
| `R3_high_blur_long_shutter` | 0.01934 | 0.00185 | 0.00393 | 0.00153 | 0.00440 | 0.00105 |
| `R4_heavy_artifacts_occlusions` | 0.01860 | 0.00189 | 0.00476 | 0.00183 | 0.00472 | 0.00121 |
| `R5_high_diff_subtle_loss` | 0.02063 | 0.00199 | 0.00449 | 0.00163 | 0.00375 | 0.00117 |
| `R6_dense_5site_high_gain` | 0.01681 | 0.00186 | 0.00349 | 0.00146 | 0.00348 | 0.00106 |
| `R7_balanced_multi_hazard` | 0.01668 | 0.00196 | 0.00385 | 0.00166 | 0.00392 | 0.00123 |
| **Regime Limit** | **0.02485** | **0.00268** | **0.00590** | **0.00238** | **0.00590** | **0.00173** |
| **Min Regime Headroom** | **17.0%** | **25.6%** | **19.3%** | **22.9%** | **20.0%** | **28.8%** |
| **Oracle Pooled Mean** | **0.01771** | **0.00181** | **0.00387** | **0.00157** | **0.00396** | **0.00111** |
| **Pooled Limit** | **0.02195** | **0.00224** | **0.00490** | **0.00204** | **0.00490** | **0.00158** |
| **Pooled Headroom** | **19.3%** | **19.0%** | **21.0%** | **23.1%** | **19.2%** | **29.9%** |

Every single one of the 54 continuous SLAs achieves `>= 17.0%` fair oracle headroom, with 5 of 6 pooled binding axes sitting right in the `19.0%–23.1%` sweet spot.

## 5. Independent Discrimination Controls (`b-controls/r2/`)
All 6 independent wrong controls were executed privately inside the exact task Docker image against the frozen `/tests/test.sh` (with `--cpus=2` and 2-thread BLAS/OMP limits). All 6 failed with `reward = 0.0`:

| Control | Description | Reward | Passed / Total | Failed Families | Pooled Metrics (Core / Spill / Loss / Intact / Late / Quiet) |
|---|---|---:|---:|---|---|
| `r2_c1_nop` | Untouched starter workspace | `0.0` | `5 / 72` | Transfer, Estimator, Repeatability, Replay, Regime, Pooled | N/A (`NotImplementedError`) |
| `r2_c2_standalone_bypass` | Alters `partition(n)` + constant 0.25 transfer blocks + median-frame bypass | `0.0` | `8 / 72` | Transfer (`partition_unchanged`, `polynomial_exactness`), Replay (`0/8`), Regime, Pooled | N/A (replay failed) |
| `r2_c3_decoupled_static` | Exact transfer + per-shot Huber-FISTA static deconvolution (ignores motion, shutter, shadow, quartet coupling) | `0.0` | `18 / 72` | Regime (`0/48`), Pooled (`0/6`) | `0.11493 / 0.03330 / 0.06759 / 0.04383 / 0.04634 / 0.03281` |
| `r2_c4_strong_clamped_intact` | Strong competent full joint nonlinear-PDE + moving/shutter/gain/shadow solver with shared elliptical Gaussians, clamping intact shots to shared nominal amplitude | `0.0` | `67 / 72` | Regime (`45/48`), Pooled (`4/6` — fails `Intact` & `Quiet`) | `0.01922 / 0.00187 / 0.00473 / `**`0.00210`**` / 0.00440 / `**`0.00166`** |
| `r2_c5_strong_unconstrained_amps` | Strong competent full joint nonlinear-PDE + moving/shutter/gain/shadow solver with shared elliptical Gaussians, free per-shot amplitudes without intact-shot cross-coupling shrinkage | `0.0` | `50 / 72` | Regime (`30/48`), Pooled (`2/6` — fails `Loss`, `Intact`, `Late`, `Quiet`) | `0.02141 / 0.00188 / `**`0.00519`**` / `**`0.00341`**` / `**`0.00549`**` / `**`0.00199`** |
| `r2_c6_r1_winner_archived` | Archived Round 1 `gpt-6.2-sol medium` winning solution (`a-controls/r1_winner/`) | `0.0` | `23 / 72` | Regime (`5/48`), Pooled (`0/6` — fails all 6 pooled limits) | **`0.06905 / 0.00436 / 0.02021 / 0.01175 / 0.01968 / 0.00175`** |
| **Harbor Oracle** | Reference solution (`solution/solve.sh`) | **`1.0`** | **`72 / 72`** | None | `0.01771 / 0.00181 / 0.00387 / 0.00157 / 0.00396 / 0.00111` |

## 6. Conclusion
All pre-checks, blind verifier requirements, physical/numerical invariants, discrimination controls (6/6 failed, including both strong competent baselines and the archived Round 1 winning strategy), and native Harbor 0.28.0 double baselines (`oracle=1.0`, `nop=0.0`, `0` exceptions, `>= 17.0%` headroom across all 54 SLAs, `13.8×` timeout margin) passed cleanly. Status: **`ready_for_c`**.
