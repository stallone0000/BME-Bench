# Role B Blind Independent Verifier Report — `bme-261-physicsinmed-a-fullwave-model-of-t`

## 1. Pre-Check & Authenticity Audit

- **Blind Independence**: The complete hidden verifier ([test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/tests/test.sh), [verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/tests/verify.py), [worker_runner.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/tests/worker_runner.py), [regimes.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/tests/regimes.py)) was independently designed, implemented, and tested against independent wrong controls strictly from [instruction.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/instruction.md), [task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/task.toml), [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/CONTRACT.md), and [relaxation_parameters.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/relaxation_parameters.py) prior to inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Regex scan over the entire task tree excluding `solution/` (`instruction.md`, `task.toml`, `environment/**`, `tests/**`) confirmed zero source paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. Standard LGPL/GPL license notices remain intact.
- **Container & Configuration**: [Dockerfile](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/Dockerfile) uses the authorized `bmebench-base-imaging-gpu:arm64` base image with default root user preserved and `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Verified genuine biomedical physics inverse-problem engineering grounded in the upstream four-pole viscoelastic acoustic relaxation transfer module (`scale_relaxation_attenuation`, `transfer_relaxation_params_to_sound_speed`, `transfer_relaxation_params_to_band`, `band_scaled_sound_speed`, `spectral_bank`, `reconstruct`). No regression to a toy stdin/stdout puzzle or generic `model.fit()` benchmark.

---

## 2. Independent Hidden Verifier Architecture

The verifier runs natively inside the Harbor 0.28.0 `main` container (`/tests/test.sh`) with zero internet access, single-thread BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`), automatic temporary directory cleanup (`trap cleanup EXIT`), and isolated Python worker execution (`540s` worker timeout, `3072 MiB` peak RSS limit):

- **15 Verification Families, 89 Mandatory Cases (`reward.txt = 1.0` iff 89/89 pass)**:
  1. `integrity_and_antibypass` (5 cases): exact SHA-256 (`c2597942...`) and byte-length (`14664`) verification of the original prefix up through `# Append your implementation below this line.\n`; non-empty appended source; isolated module execution confirming all 12 original library symbols remain unmodified; call-tracking proxy proving `spectral_bank` is invoked through `reconstruct` on every scan; and a material-swap spectral sensitivity anti-bypass check (`max_abs_diff > 0.05` when constituent 1 and 2 calibration rows are swapped on identical data).
  2. `interface_invariants_and_edge_cases` (6 cases): variable grid `N=6` (`36` cells) shape inference; full missing path (`sigma == 0`) + zero-length reference path + valid measured `0.0` with positive `sigma`; high-offset pure-background (`U == 0`) stability; determinism and scan-independence (`max_abs_diff <= 1e-10` on repeated scan after intervening scan); peak RSS `<= 3072 MiB`; total worker runtime `<= 540 s`.
  3. **12 Independent Acquisition Regimes** (`regime_01` through `regime_12`, 32 independent phantoms each = 384 scans total, 6 axes per regime = 72 cases):
     - `regime_01_nominal_full_angle`: `V=18`, full `[0, pi)`, `2.0–12.0 MHz`, baseline drift/echoes/slips.
     - `regime_02_limited_views_sparse`: `V=12`, full `[0, pi)`, `1.5–11.5 MHz`, sparse-view aliasing stress.
     - `regime_03_limited_angle_wedge`: `V=14`, `0.85*pi` angular wedge, `2.0–13.0 MHz`, limited-angle streak & probe-extrapolation stress.
     - `regime_04_heavy_instrument_drift`: `V=16`, `1.8x` superposed view+detector offsets (`~8–9x` read noise), `2.0–14.0 MHz`.
     - `regime_05_heavy_multipath_echoes`: `V=16`, `10%` interior paths with coherent delayed echoes across bands (correlated gain + onset shift), `1.8–12.2 MHz`.
     - `regime_06_heavy_phase_slips`: `V=16`, `10%` delay samples with signed whole-cycle `±1e9/f` ns unwrapping slips, `2.0–14.0 MHz`.
     - `regime_07_heavy_missing_paths`: `V=15`, `8%` full missing paths + `7%` random sample dropouts, `2.5–13.5 MHz`.
     - `regime_08_low_band_dispersion`: `V=16`, `1.2–8.4 MHz` cross-band extrapolation to `1.5–14.0 MHz` probe.
     - `regime_09_high_band_attenuation`: `V=16`, `4.5–14.5 MHz` steep attenuation & short slip periods (`69–222 ns`).
     - `regime_10_close_spectra_crosstalk`: `V=17`, closer tissue speed/attenuation spectra + `50%` overlapping inclusions, `1.5–13.5 MHz`.
     - `regime_11_heteroscedastic_noisy`: `V=17`, strongly ray- and frequency-dependent read noise variance, `2.0–13.0 MHz`.
     - `regime_12_compound_stress`: `V=13`, simultaneous elevated drift, multipath echoes (`7%`), phase slips (`6%`), missing paths (`5%`), overlapping inclusions, and stronger sloped background (`1.8–13.8 MHz`).
  4. `pooled_384_sla` (6 cases): exact `CONTRACT.md` float64 pooled RMSE limits across all 384 scans on quiet tissue, inclusion strength, cross-talk, spatial detail, probe loss (dB), and probe phase delay (ns).

> **Note on Offset Calibration**: On the initial blind Harbor oracle run, the oracle passed 10/12 regimes and all integrity/edge checks (`83/89`, 12.8 s) and failed only `regime_04` and `regime_12` where our initial blind offset std had been set to `22–33×` read noise (far above `CONTRACT.md`'s specification *"Offsets vary across scans and can be several times the read noise"*). Aligning the offset scale to `~4–9×` read noise per `CONTRACT.md` resolved the discrepancy while keeping all five wrong controls failing `0.0` by large margins across all 12 regimes.

---

## 3. Independent Wrong-Control Discrimination Matrix

All control scripts are kept privately in `authoring/bme-261-physicsinmed-a-fullwave-model-of-t/b-controls/` (never inside `tasks/`):

| Control | Description | Reward | Cases Passed | Regimes Failed | Pooled Quiet (`<=0.0153`) | Pooled Incl (`<=0.059`) | Pooled Xtalk (`<=0.0159`) | Pooled Detail (`<=0.0368`) | Pooled Loss dB (`<=0.139`) | Pooled Delay ns (`<=3.44`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `1/2` | — | — | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Heuristic loss backprojection ignoring `spectra` | `0.0` | `10/89` | `12/12` | `0.0440` | `0.5014` | `0.0565` | `0.1062` | `2.0522` | `30.5794` |
| `ctrl3_decoupled_static` | Loss-only weighted L2 Tikhonov + simplex (no delay, drift, or outlier handling) | `0.0` | `10/89` | `12/12` | `0.2972` | `0.3249` | `0.2911` | `0.2967` | `6.0337` | `86.8252` |
| `ctrl4_strong_competent_baseline` | Joint loss+delay, inverse-variance weighting, exact Schur-complement view+detector drift elimination, sample-wise Huber IRLS, L2-gradient smoothness, simplex ADMM | `0.0` | `32/89` | `12/12` | `0.0490` | `0.0538` | `0.0502` | `0.0456` | `0.2605` | `15.0197` |
| `ctrl5_strong_tv_huber` | Upgraded `ctrl4` with edge-preserving **Huber-TV IRLS** + exact Schur-complement drift + sample-wise Huber IRLS + simplex ADMM (without whole-cycle unwrapping & path-level multipath rejection) | `0.0` | `39/89` | `12/12` | `0.0384` | `0.0501` | `0.0419` | `0.0387` | `0.2107` | `11.6653` |

Both `ctrl4_strong_competent_baseline` and `ctrl5_strong_tv_huber` pass `5/5` integrity checks, `6/6` edge/invariance/budget checks, and pooled `inclusion`, yet fail **12/12 regimes** and **5/6 pooled axes** (`1.05×`–`4.37×` over limit), proving strong discrimination against high-caliber classical solvers.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward = 1.0`, `89/89` cases passed, `0` exceptions, total verifier time **`13.69 s`** (`verifier.timeout_sec = 600.0 s` = `43.8×` verify time, well above `4×` minimum), peak worker RSS **`73.38 MiB`** (`<< 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `1/2` cases passed, `0` exceptions, total job time `14 s`.

### Oracle Accuracy & Headroom Table (384 Graded Scans across 12 Independent Regimes)

| Axis | Pooled Oracle RMSE | Pooled Limit | Pooled Ratio | Pooled Headroom | Worst-Regime Oracle RMSE (Regime) | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---|---:|---:|
| Quiet tissue fraction | `0.007843` | `0.0153` | `0.513` | `48.7%` | `0.011733` (`regime_01_nominal_full_angle`) | `0.0172` | `31.8%` |
| Inclusion strength fraction | `0.022838` | `0.0590` | `0.387` | `61.3%` | `0.034810` (`regime_05_heavy_multipath_echoes`) | `0.0793` | `56.1%` |
| Cross-talk fraction | `0.008745` | `0.0159` | `0.550` | `45.0%` | `0.010501` (`regime_11_heteroscedastic_noisy`) | `0.0181` | `42.0%` |
| Detail (neighbor diff) | `0.009931` | `0.0368` | `0.270` | `73.0%` | `0.012693` (`regime_05_heavy_multipath_echoes`) | `0.0450` | `71.8%` |
| Probe loss (dB) | `0.089398` | `0.1390` | `0.643` | `35.7%` | `0.111508` (`regime_08_low_band_dispersion`) | `0.1750` | `36.3%` |
| Probe delay (ns) | `1.717385` | `3.4400` | `0.499` | `50.1%` | `2.037249` (`regime_06_heavy_phase_slips`) | `4.0700` | `49.9%` |

---

## 5. Verdict

All Role B verification requirements are satisfied (`oracle = 1.0`, `nop = 0.0`, `5/5` independent wrong controls failed `0.0`, `>= 15%` oracle headroom on all pooled and per-regime continuous axes, `0` Harbor exceptions, `0` anonymity leaks, temporary Docker verification image cleaned up). Task status: **`ready_for_c`**.
