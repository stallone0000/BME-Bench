# Role B Blind Independent Grader & Verification Report

- **Task ID**: `bme-188-neurips-more-brain-routed-mixture`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 cores, 4096 MiB container / 3072 MiB working limit)
- **Status**: `ready_for_c`

---

## 1. Pre-Check & Authenticity Audit

1. **Blind Independence**: All hidden test fixtures, 12-regime phantom generator (`tests/phantoms.py`), isolated worker harness (`tests/worker_runner.py`), and grader (`tests/run_verifier.py`, `tests/test.sh`) were designed and written solely from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without reading `solution/` or prior `tests/`.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Whole-tree scan of `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks. No archives, binaries, or symlinks are included.
3. **Environment & Base Image**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, preserves default root user, sets 2-thread BLAS/OMP/Torch caps, and freezes immutable reference copies under `/opt/frozen/`.
4. **Real-BME-Systems Authenticity**: Confirmed genuine upstream visual fMRI / MoE neural encoder architecture (`BrainMoEMulti`, `ExpertRouter`, `DiffuseRouter`, `DiffuseTimeRouterAttn`, `DiffuseSpaceRouterCrossAttn`, `RidgeRegression`, `BrainNetwork`, `prf.create_prf_matrix`). Solving `CONTRACT.md` requires coupled spatiotemporal GLS (exact irregular-gap AR(1) temporal whitening + nuisance projection + low-rank physiological spatial mode precision), unmarked 24-voxel acquisition-slab fault isolation, discrete cross-run gaze-origin registration (`O [R, B]`), exact pRF retinotopic mapping (`M [J, V, 128]`), and multi-run Gaussian-prior MAP reconstruction (`X [N, 128]`) evaluated directly through the frozen 4-level hierarchical MoE probe (`C [4, N, 32]`).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container architecture (no `tests/Dockerfile`):
- `tests/test.sh`: Creates `/logs/verifier`, configures 2-thread BLAS/OMP/Torch limits, cleans up temp files via `trap cleanup EXIT`, runs `python3 -u /tests/run_verifier.py`, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crash/timeout.
- `tests/worker_runner.py`: Isolated child subprocess (`PYTHONPATH=/workspace`) communicating over a binary-framed pipe (with stdout redirected to stderr) so candidate code never sees ground truth in memory and cannot tamper with the parent's `/opt/frozen` reference probe.
- `tests/phantoms.py`: Deterministic, offline (`allow_internet = false`) 12-regime × 2-subject = 24-subject research phantom generator plus shape-only smoke fixture (`V=6, J=1, R=1, N=4, B=1, K=F=1`).
- `tests/run_verifier.py`: Parent process importing ONLY `/opt/frozen` and `/tests`, evaluating **40 mandatory checks across 7 families**.

### Hidden Verification Families (7 Families, 40 Checks)

| Family | Checks | What Is Verified |
|---|---:|---|
| `F1_integrity_and_ast` | 2 | Exact AST match of `/workspace/{brain_moe_encoder,routers,base_encoders,prf}.py` vs `/opt/frozen/` excluding ONLY the bodies of `BrainMoEMulti.calibrate`, `ExpertRouter.subject_maps`, and `BrainMoEMulti.recover`; bit-for-bit frozen probe state_dict & `eval()` mode check. |
| `F2_interface_and_contract_guards` | 4 | Shape-only smoke interface (`B=1, K=F=1`); read-only input immutability (`writeable=False` + SHA-256 pre/post check); component isolation & anti-bypass (`subject_maps` exact to `1e-9` on arbitrary probe `W`, `recover(scan, -maps)` sign-flip symmetry proving genuine map consumption); full-process determinism & statelessness (`max_abs_diff <= 1e-12` re-running subject 0 after all 24 subjects); peak memory budget (`parent + worker VmHWM <= 3072 MiB`). |
| `F3_hard_invariants_and_registration` | 24 | Per-subject (12 regimes × 2 subjects): exact shapes, C-contiguous native `float64`/`int64` ndarrays, finite values, `|W| <= 2`, `|X| <= 8`, `max(|M - M_exact(W)|) <= 1e-9`, `max(|C - C_frozen(X)|) <= 1e-8`, zero input mutation, and exact discrete gaze-origin registration `O == O_true` (0 tolerance). |
| `F4_calibration_accuracy_W` | 2 | Pooled relative L2 error on `W` `<= 0.0265` and max regime mean `<= 0.0355`. |
| `F5_field_and_gradient_recovery_X_dX` | 4 | Pooled `X <= 0.232`, max regime `X <= 0.268`; pooled spatial diffs `dX <= 0.369`, max regime `dX <= 0.441`. |
| `F6_clean_test_bold_consistency` | 2 | Pooled clean test BOLD `<= 0.0653`, max regime `<= 0.0759` (retained rows across all 3 test runs and 384 voxels before nuisance/noise). |
| `F7_frozen_probe_conditioning_C` | 2 | Pooled frozen probe `C <= 0.150`, max regime `<= 0.175`. |

### 12 Adversarial Biomedical Regimes (2 Subjects Each = 24 Scored Subjects)

1. `R01_baseline_balanced`: Nominal visual fMRI (`rho=0.30`, `L=6` modes, `3.5%` slab faults, `5%` censoring, `0.90°` gaze step).
2. `R02_high_ar1_censoring`: High AR(1) temporal autocorrelation (`rho=0.66`) + heavy contiguous burst censoring (`16%` dropped volumes).
3. `R03_heavy_slice_faults`: Elevated unmarked 24-voxel slab faults (`8.2%` rate, `1.85` pp std) in localizer and test runs.
4. `R04_strong_physio_modes`: Dominant physiological spatial modes (`L=10`, `1.35` pp RMS, ~`7×` thermal noise).
5. `R05_tight_gaze_shifts`: Tightly spaced candidate tracker origins (`0.52°` step) with unbalanced epoch split (`16 + 32` events).
6. `R06_rapid_hrf_overlap`: Rapid event-related ISI (`1.35s`) with wide vascular HRF delay heterogeneity across `G=3` classes.
7. `R07_cross_channel_aniso`: Strong anti-correlated cross-channel & anisotropic oriented spatial prior `cov` (`r_ch=-0.65`, `aniso=1.45`).
8. `R08_broad_prf_deconv`: Broad extrastriate-like pRFs (`sigma 0.61–0.95°`) + multi-scale covariance stressing high-frequency `dX` deconvolution.
9. `R09_asymmetric_coverage`: Hemifield-biased voxel `xy` distribution requiring large gaze excursions (`1.10°` step) to cover the display.
10. `R10_severe_nuisance_hetero`: Extreme temporal nuisance amplitudes (`gamma_sd=9.0` pp) + heteroscedastic surface-coil `noise[V]` (`0.108–0.255` pp).
11. `R11_compound_faults_modes`: Simultaneous severe spatial modes (`L=10, 1.30` pp) + heavy slab faults (`7.8%`, `1.85` pp) causing naive spatial whitening to smear slab faults brain-wide.
12. `R12_compound_all_stresses`: Compound worst-case regime (`rho=0.60`, `11%` censoring, `6.8%` slab faults, `L=8` strong modes, `r_ch=-0.55` anisotropic multi-scale `cov`, unbalanced `30 + 18` epoch split, slow vascular spread).

---

## 3. Discrimination Control Matrix (All Stored Privately in `authoring/.../b-controls/`)

All 5 wrong controls were run in Docker (`--cpus=2`, 2-thread caps) against the exact final frozen `tests/test.sh`:

| Control | Description | Pass / 40 | Exact O | Pooled `W` (<=0.0265) | Pooled `X` (<=0.232) | Pooled `dX` (<=0.369) | Pooled `BOLD` (<=0.0653) | Pooled `C` (<=0.150) | Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | 3 / 40 | 0 / 24 | — | — | — | — | — | **0.0** |
| `ctrl2_standalone_bypass` | Bypasses `forward`/`condition` & ignores `maps` | 4 / 40 | 0 / 24 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | **0.0** |
| `ctrl3_decoupled_naive` | AST-compliant OLS `W`, `O=0`, isotropic ridge `X` | 6 / 40 | 0 / 24 | 0.10172 | 0.77461 | 1.06404 | 0.53976 | 0.79339 | **0.0** |
| `ctrl4a_strong_no_modes` | Competent full pipeline: exact `M`, exact irregular AR(1) `rho`, exact `z` projection, Huber IRLS, 25-way gaze registration, true `cov^-1` PCG MAP — omits spatial `modes` | 29 / 40 | 23 / 24 | 0.09766 (FAIL) | 0.38372 (FAIL) | 0.55394 (FAIL) | 0.19641 (FAIL) | 0.26032 (FAIL) | **0.0** |
| `ctrl4b_strong_no_faults` | Competent full spatiotemporal GLS: exact `M`, exact `Sigma_space^-1` (with `modes`), exact AR(1) `rho`, exact `cov^-1` PCG MAP, 25-way gaze registration — omits 24-voxel slab-fault isolation | 29 / 40 | 23 / 24 | 0.03707 (FAIL) | 0.29590 (FAIL) | 0.48196 (FAIL) | 0.10297 (FAIL) | 0.18014 (FAIL) | **0.0** |

Both strong competent baselines (`ctrl4a` and `ctrl4b`) fail all 10 quantitative SLA limits decisively (`-20.1%` to `-343.0%` past limits across all 5 metrics and both pooled/max-regime columns).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle` job**: `reward.txt = 1.0`, `40/40` checks passed, `0` Harbor exceptions, verifier runtime **`24.45s`** (total Harbor job `40s`), peak RSS **`1269.2 MiB`** (`<= 3072 MiB`), `verifier.timeout_sec = 600s` = **`24.5×`** oracle verify time (`>= 4×` requirement satisfied).
- **`nop` job**: `reward.txt = 0.0`, `3/40` checks passed, `0` Harbor exceptions, verifier runtime **`5.68s`** (total Harbor job `20s`).

### Oracle Accuracy & Headroom Table (12 Regimes, 24/24 Exact Registration)

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Max-Regime Oracle | Max-Regime Limit | Max-Regime Headroom | Binding Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| `W` | 0.02052 | 0.0265 | **+22.6%** | 0.02429 | 0.0355 | **+31.6%** | `R02_high_ar1_censoring` |
| `X` | 0.17030 | 0.2320 | **+26.6%** | 0.18524 | 0.2680 | **+30.9%** | `R06_rapid_hrf_overlap` |
| `dX` | 0.29799 | 0.3690 | **+19.2%** | 0.31873 | 0.4410 | **+27.7%** | `R08_broad_prf_deconv` |
| `BOLD` | 0.05228 | 0.0653 | **+19.9%** | 0.05864 | 0.0759 | **+22.7%** | `R02_high_ar1_censoring` |
| `C` | 0.11256 | 0.1500 | **+25.0%** | 0.12396 | 0.1750 | **+29.2%** | `R05_tight_gaze_shifts` |

Every single one of the 10 continuous SLAs achieves fair `>= 19.2%` headroom on the unseen oracle (binding axes `19.2%–25.0%`), with `24/24` exact discrete gaze registration and `0` exceptions.
