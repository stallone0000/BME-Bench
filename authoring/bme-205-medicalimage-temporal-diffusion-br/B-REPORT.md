# Role B Blind Independent Verification Report — `bme-205-medicalimage-temporal-diffusion-br`

## 1. Pre-Check Audit (Strictly Blind)
- **Public SHA-256 verification**: All 8 files listed in `PUBLIC-HANDOFF.md` (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/bolus_simulation.py`, `environment/inference.py`, `environment/smoke.py`, `instruction.md`, `task.toml`) matched their published SHA-256 digests byte for byte.
- **Protected prefix verification**: `bolus_simulation.py` (4266 bytes up to `# === extension ===`) and `inference.py` (1544 bytes up to `# === extension ===`) match the pinned SHA-256 hashes in `tests/ref_ops.py`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper titles, authors, venues, DOIs, arXiv IDs, repository URLs, local usernames, hostnames, private paths, or mirror URLs present (only standard GPL-3.0 header text in `environment/LICENSE` and the task ID in `tests/run_verifier.py`).
- **Container & Runtime Contract**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, keeps default `root` user, pins 2 CPU threads (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and matches `task.toml` (`cpus=2, memory_mb=4096, storage_mb=8192, gpus=0, verifier.timeout_sec=600.0`).
- **Real-BME-Systems Authenticity**: Verified authentic coupled dynamic coronary angiography inverse problem built directly on the upstream bolus transport and sequence rendering modules (`bolus_simulation.py` & `inference.py`). No toy/Kaggle regression.
- **Contract Clarity**: `CONTRACT.md` is unambiguous, self-consistent, and matches `tests/run_verifier.py` ceilings on every axis (unrounded float64).

## 2. Independent Hidden Verifier Architecture (`tasks/bme-205-medicalimage-temporal-diffusion-br/tests/`)
Frozen strictly from `CONTRACT.md` prior to inspecting `solution/`:
- `tests/test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint, creates `/logs/verifier`, pins 2 CPU threads, cleans temporary directories via `trap cleanup EXIT`, handles crashes cleanly, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/ref_ops.py`: Independent reference copy of all protected forward operators (`GammaVariate`, `VesselNode`, `compute_contrast_dynamics`, `propagate`, `_residual_from_pair`, `response`, `fields`, `render`) and SHA-256 digests of the protected prefixes up to `# === extension ===`.
- `tests/synth_regimes.py`: Deterministic fixed-seed generator (`205000 + 100*r + s`) producing the exact smoke case plus **12 distinct clinical/physical adversarial regimes × 5 studies = 60 graded studies** (`T=24, H=W=80, N=106, G=15`):
  1. `R01_nominal_coronary` — baseline coronary flow, moderate respiratory+cardiac motion, mild scatter, 1 crossing guidewire
  2. `R02_strong_nonrigid_warp` — large respiratory translation + strong 2nd-harmonic non-rigid warp (`u, v, uv, cos*cos`) + high-contrast ribs & stationary wire in `ref`
  3. `R03_large_vessel_shift` — large independent cardiac+respiratory vessel layer translation decoupled from anatomy warp
  4. `R04_abrupt_vessel_jumps` — multiple abrupt short-interval phase-independent vessel jumps (1–3 frames, 1.2–2.4 px) + higher jitter
  5. `R05_severe_scatter_drift` — strong spatiotemporally correlated bidirectional scatter (RMS 10–15 gray levels)
  6. `R06_dense_crossing_devices` — 2–3 moving dark curved/tapering device shadows (width 0.80–1.45 px, depth 28–46 gray levels) crossing tree and ribs
  7. `R07_low_dose_high_noise` — elevated detector noise (`sigma ~ 2.25–2.55`) over darker mediastinal background (`ref ~ 116–130`) amplifying `(128/clip(I,96,255))**0.85`
  8. `R08_stenosis_heterogeneous_flow` — focal luminal narrowing + asymmetric daughter diameters + wide branch velocity multipliers (`q_log_sd = 0.34`)
  9. `R09_high_dispersion_late_bolus` — high dispersion gain (`0.30–0.48`), slower bolus (`beta ~ 0.130–0.175`), late distal peaks
  10. `R10_early_arrival_fast_bolus` — pre-trigger early arrival (`start < time[0]`, zero contrast-free frames) + rapid bolus (`beta ~ 0.068–0.095`)
  11. `R11_overlapping_invisible_tips` — crossing 3D branches overlapping in 2D projection at distinct `z`, duplicate sparse `(pixel, node)` response entries, and 2 distal leaves with zero direct detector response
  12. `R12_combined_clinical_stress` — simultaneous multi-disturbance stress across all nuisance and motion axes
- `tests/run_verifier.py` (**82 total mandatory checks** across **18 families**):
  - `F_integrity` (2 checks): exact byte-for-byte protected prefix match + runtime forward-operator agreement `<= 1e-12`
  - `F_api_antibypass` (5 checks): smoke case via `predict_sequence`, direct `estimate(case, spy_fit)` on smoke and graded cases, dynamic `bolus_simulation.fit` invocation verified on all 60 studies (catches never-called `fit` and import-time caching), byte-for-byte input immutability
  - `F_determinism_independence` (2 checks): immediate repeat `<= 1e-9` and cross-case repeat after 5 intervening studies `<= 1e-9`
  - `F_physical_bounds` (1 aggregate check across all 60 studies): exact zero-tolerance inclusive bounds on `q`, `warp`, `shift`, strict `t0[child] > t0[parent]`, `U in [0, 1+1e-10]`, `B, V in [0, 255]`, `render` agreement `<= 1e-9`
  - `R01..R12` (60 per-study structural/validity checks)
  - `F_quantitative_slas` (10 checks): pooled mean and worst-regime mean across the 12 regimes rebuilt strictly via protected `ref_ops.render`, compared unrounded in float64 against `CONTRACT.md` ceilings
  - `F_resources` (2 checks): peak RSS `<= 3.0 GiB` and total wall time `<= 600.0 s`

## 3. Independent Wrong-Control Discrimination Matrix
All 4 private wrong controls (stored outside the task in `authoring/bme-205-medicalimage-temporal-diffusion-br/b-controls/`) were executed inside isolated Docker containers (`--rm --cpus=2`, 2 BLAS/OMP threads) against the frozen verifier:

| Control | Description | Pass / Total | Reward | Elapsed | Failure Mode |
|---|---|---:|---:|---:|---|
| `c1_nop` | Untouched starter workspace (`NotImplementedError`) | 4 / 81 | `0.0` | 7.12 s | Fails smoke, all 60 studies, anti-bypass, determinism, SLAs |
| `c2_standalone_bypass` | Returns bounded dummy state without invoking supplied `fit` | 8 / 82 | `0.0` | 6.60 s | Caught by `F_api_antibypass` (`fit` never called) + fails all 10 SLAs |
| `c3_decoupled_naive` | Translation-only warp, zero shift, uniform `q[:G]=1`, calls `fit` | 72 / 82 | `0.0` | 22.94 s | Passes all 72 structural/API checks; fails all 10 quantitative SLAs (`14×–88×` over ceiling) |
| `c4_strong_competent_baseline` | Full 10-param Huber IRLS warp + 6-term quadratic scatter + harmonic vessel shift + 18-param nonlinear TRF branch transport fit (classical 2-step without outer joint coupling / abrupt-jump & wire-polish refinement) | 72 / 82 | `0.0` | 112.99 s | Passes all 72 structural/API checks; **fails all 5 quantitative axes (10/10 SLA checks)** by `3.5×–27.2×` |

All 4 wrong controls failed with `reward = 0.0`. Temporary verification image `bmebench-b-bme-205-medicalimage-temporal-diffusion-br:verify` was removed cleanly after control execution.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`) & Headroom Table
Executed via native `harbor run -e docker`:
- **Harbor `nop`**: `reward = 0.0`, `0` Harbor exceptions, `4/81` checks passed, verifier elapsed `8.09 s`, peak RSS `0.303 GiB`, total Harbor job runtime `24 s`.
- **Harbor `oracle`**: `reward = 1.0`, `0` Harbor exceptions, **`82/82` checks passed**, verifier elapsed `70.63 s` (`8.5×` below `600.0 s` `verifier.timeout_sec`), peak RSS `0.407 GiB` (`<= 3.0 GiB`), total Harbor job runtime `1m 35s`.

### Quantitative Comparison: Oracle vs Strong Baseline vs Contract Ceilings

| Metric Axis | Mode | Ceiling | Strong Baseline (`c4`) | Harbor Oracle | Oracle Headroom | Status |
|---|---|---:|---:|---:|---:|---|
| Anatomy RMSE (gray) | Pooled | `0.0800` | `0.27933` (`-249.2%`, FAIL) | `0.06331` | **+20.9%** | PASS |
| Anatomy RMSE (gray) | Worst | `0.1164` | `0.43688` (`-275.3%`, FAIL) | `0.09552` (`R07`) | **+17.9%** | PASS |
| Vessel density `R(V,v)` | Pooled | `0.0140` | `0.31589` (`-2156.3%`, FAIL) | `0.01102` | **+21.3%** | PASS |
| Vessel density `R(V,v)` | Worst | `0.0180` | `0.49046` (`-2624.8%`, FAIL) | `0.01394` (`R07`) | **+22.6%** | PASS |
| Temporal change `R(DV,Dv)` | Pooled | `0.0378` | `0.55283` (`-1362.5%`, FAIL) | `0.03023` | **+20.0%** | PASS |
| Temporal change `R(DV,Dv)` | Worst | `0.0494` | `0.77162` (`-1462.0%`, FAIL) | `0.04190` (`R07`) | **+15.2%** | PASS |
| Distal enhancement `R(UL,ul)` | Pooled | `0.0258` | `0.20790` (`-705.8%`, FAIL) | `0.02099` | **+18.6%** | PASS |
| Distal enhancement `R(UL,ul)` | Worst | `0.0398` | `0.37117` (`-832.6%`, FAIL) | `0.03116` (`R06`) | **+21.7%** | PASS |
| Mask Dice loss | Pooled | `0.0084` | `0.18517` (`-2104.4%`, FAIL) | `0.00670` | **+20.2%** | PASS |
| Mask Dice loss | Worst | `0.0112` | `0.29915` (`-2571.0%`, FAIL) | `0.00918` (`R04`) | **+18.1%** | PASS |

Every continuous SLA axis sits squarely in the `15.2%–22.6%` oracle headroom sweet spot (`>= 15%`), while cleanly rejecting `c4_strong_competent_baseline` across all 10 SLA checks.

### Harbor Oracle Per-Regime Breakdown (All 12 Regimes Passing)

| Regime | Anatomy RMSE | Vessel Density | Temporal Change | Distal Enhancement | Mask Dice Loss |
|---|---:|---:|---:|---:|---:|
| `R01_nominal_coronary` | 0.05438 | 0.00929 | 0.02862 | 0.01990 | 0.00481 |
| `R02_strong_nonrigid_warp` | 0.05772 | 0.01019 | 0.02900 | 0.01743 | 0.00749 |
| `R03_large_vessel_shift` | 0.05979 | 0.00920 | 0.02138 | 0.02069 | 0.00523 |
| `R04_abrupt_vessel_jumps` | 0.05935 | 0.01303 | 0.03125 | 0.02216 | 0.00918 |
| `R05_severe_scatter_drift` | 0.05662 | 0.00966 | 0.03138 | 0.01421 | 0.00575 |
| `R06_dense_crossing_devices` | 0.06338 | 0.01154 | 0.03154 | 0.03116 | 0.00653 |
| `R07_low_dose_high_noise` | 0.09552 | 0.01394 | 0.04190 | 0.02450 | 0.00768 |
| `R08_stenosis_heterogeneous_flow` | 0.05957 | 0.01209 | 0.03099 | 0.02023 | 0.00834 |
| `R09_high_dispersion_late_bolus` | 0.05793 | 0.01017 | 0.02969 | 0.01599 | 0.00632 |
| `R10_early_arrival_fast_bolus` | 0.06418 | 0.01090 | 0.03076 | 0.01383 | 0.00684 |
| `R11_overlapping_invisible_tips` | 0.06249 | 0.00995 | 0.02779 | 0.02253 | 0.00588 |
| `R12_combined_clinical_stress` | 0.06874 | 0.01225 | 0.02851 | 0.02926 | 0.00633 |

## 5. Post-Freeze Oracle Audit & Verdict
After freezing `tests/` and completing Harbor `oracle` + `nop`, `solution/transport.py` and `solution/reconstruction.py` were audited:
- Both Round 1 defects (`ORACLE_INIT_DIVERGENCE_EARLY_FAST_BOLUS` and `ORACLE_FALSE_ABRUPT_JUMP_ON_FAINT_ONSET`) were resolved cleanly and generally via global `(start, beta, gain)` cross-correlation profiling (`Transport.initialize()` + `calibrate()`), distance-aware abrupt-jump evidence gating (`jump_penalty()`), heteroscedastic detector precision weighting, curved-wire cubic normal-width polishing, and overlapping-terminal dispersion kink resolution (`resolve_terminals()`).
- Zero hardcoding, zero verifier introspection, and full compliance with protected forward operators and `bolus_simulation.fit` invocation.

**Verdict: `ready_for_c`**.
