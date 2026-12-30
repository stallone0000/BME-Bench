# Role B Blind Independent Verification Report — `bme-206-neurips-brainpro-process-condition`

## 1. Pre-Check & Real-BME-Systems Audit
- **Blind Independence Protocol**: Designed, calibrated, implemented, and froze `tasks/bme-206-neurips-brainpro-process-condition/tests/` strictly from public files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/` or any Role A private files prior to running the Harbor double baseline.
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`; confirmed zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal shared paths, or mirror URLs. Institutional license (`LICENSE-CBCR`) preserved unchanged.
- **Base Image & Root User**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` with default `root` user and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""`.
- **Real-BME-Systems Authenticity**: Verified authentic integration with the upstream PyTorch `SpatialLearner` coarse-to-fine EEG spatial filter architecture (`spatial.py`), 60-channel 10-10 montage grouping (`channels.py`), and 100 ms packet masking (`window.py`). No regression to toy/Kaggle puzzles.
- **Contract Clarity**: `environment/CONTRACT.md` is unambiguous and complete across API signatures, units, coordinate conventions, metric formulas, 12-regime × 36-window aggregation, and unrounded float64 inclusive ceilings.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-206-neurips-brainpro-process-condition/tests/`)
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces 2-thread CPU limits, 580 s guard inside 600 s verifier timeout, `trap cleanup EXIT`, crash/timeout fallback ensuring `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written.
- `tests/hidden_gen.py`: Deterministic, fixed-seed (`MASTER_SEED = 20261230` via `SeedSequence`) 12-regime × 36-window (432-window) hidden synthetic EEG phantom generator covering all 3 protocols (`affective`, `motor`, `residual`), shuffled `C ∈ [30, 48]` montages, fine+coarse spatial banks with controlled Shared/Selected overlap, narrowband time-varying AR(2) dynamics (`Z[-2]=Z[-1]=0`), colored drift + blink + 50/60 Hz common reference `r[t]`, constrained zero-sum affine gain drift `g[c, j] = 1 + u[c] + v[c]*tau[j]`, spatially/temporally varying ~50% packet visibility via `MaskedWindow`, unflagged packet-level contact faults (decaying offsets, attenuation, channel bridging/mixing, excess broadband noise), and heteroscedastic Gaussian readout noise `sigma[C]`.
- `tests/run_verifier.py`: Runs **36 structured hidden checks across 7 verification families**:
  1. `integrity_and_antibypass` (3 cases): frozen SHA-256 verification of `channels.py`, `window.py`, and `spatial.py` prefix through `# Extension point`; anti-bypass live-parameter coupling across two independent `SpatialLearner` instances; read-only input/weight immutability.
  2. `calibration_adjoint_exactness` (6 cases): exact black-box basis verification (`<= 1e-10`) via PyTorch `register_forward_pre_hook` on `SpatialLearner.activation_fine` and `activation_coarse` across 6 adversarial montage geometries (60-lead canonical affective, 30-lead permuted motor, all-midline + 1 grouped lead residual, unbalanced region counts, small/large bank scales).
  3. `boundary_determinism_and_resources` (5 cases): deterministic repeatability (`<= 1e-12`), cross-case independence (`A -> B -> A`), boundary visibility + received exact `0.0` samples vs omitted packets, all-window contract/dtype/finiteness/1000 µV amplitude cap check across all 432 windows, and peak RSS `<= 3072 MiB`.
  4. `sla_affective_regimes` (4 cases, 144 windows): `aff_01_nominal`, `aff_02_gain_ref`, `aff_03_collinear`, `aff_04_heavy_faults`.
  5. `sla_motor_regimes` (4 cases, 144 windows): `mot_05_sparse_vis`, `mot_06_nonstat_chirp`, `mot_07_bridge_offset`, `mot_08_low_channels`.
  6. `sla_residual_regimes` (4 cases, 144 windows): `res_09_full_weight`, `res_10_heterosced`, `res_11_highfreq_inc`, `res_12_compound`.
  7. `sla_pooled_and_worst_ceilings` (10 cases): 5 pooled ceilings + 5 worst-regime ceilings across all 432 windows.

## 3. Discrimination Wrong-Control Matrix (`b-controls/`, private)
All 5 wrong controls were evaluated inside isolated Docker containers against the final frozen `/tests/test.sh` (plus a blind independent reference sanity check `ctrl0_blind_ref`):

| Control | Description | Pass / Total | Reward | Combined (Pool/Worst) | Shared (Pool/Worst) | Selected (Pool/Worst) | Increment (Pool/Worst) | Features (Pool/Worst) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | 2 / 36 | `0.0` | N/A | N/A | N/A | N/A | N/A |
| `ctrl2_standalone_bypass` | Ignores `coarse_grade_spatial_filters` + pinv bypass | 6 / 36 | `0.0` | N/A (adjoint fails) | N/A | N/A | N/A | N/A |
| `ctrl3_decoupled_no_gain_no_fault` | Exact adjoint + exact AR(2) RTS, ignores gains & faults | 14 / 36 | `0.0` | 8.483 / 10.996 | 7.027 / 9.240 | 7.088 / 9.197 | 1.868 / 2.118 | 0.510 / 0.582 |
| `ctrl4_strong_static_gain` | Strong classical baseline: exact adjoint + packet fault rejection + static gain `u[c]` + exact AR(2) RTS (omits drift `v[c]`) | 15 / 36 | `0.0` | 2.898 / 3.659 | 2.156 / 2.637 | 2.178 / 2.578 | 0.881 / 0.956 | 0.198 / 0.229 |
| `ctrl5_strong_no_rts` | Strong classical baseline: exact adjoint + full affine gain + packet faults + per-sample ridge WLS (omits AR(2) RTS) | 14 / 36 | `0.0` | 5.306 / 6.204 | 3.900 / 4.482 | 4.039 / 4.655 | 2.868 / 3.130 | 0.366 / 0.405 |
| `ctrl0_blind_ref` *(positive cross-check)* | Blind independent full coupled solver written purely from `CONTRACT.md` | 36 / 36 | `1.0` | 1.191 / 1.445 | 0.867 / 1.051 | 0.916 / 1.075 | 0.685 / 0.735 | 0.0825 / 0.0914 |

All 5 wrong controls fail decisively (`reward = 0.0`), including both strong competent classical baselines (`ctrl4_strong_static_gain` fails 4/5 pooled axes & 4/5 worst-regime axes across all 12 regimes; `ctrl5_strong_no_rts` fails all 5 axes across all 12 regimes).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `36/36` cases passed, `0` Harbor exceptions, `total_verify_sec = 42.863 s` (`candidate_sec = 34.951 s`, `verifier.timeout_sec = 600.0 s` = **14.0×** headroom, well above 4× requirement), `peak_rss_mib = 548.30 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `2/36` passed / `34/36` failed, `0` Harbor exceptions, `total_verify_sec = 0.037 s`, `peak_rss_mib = 508.35 MiB`.

### Oracle Quantitative SLA & Headroom Table (432 Windows, 12 Regimes)
| Axis | Unit | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Regime Oracle | Worst-Regime Ceiling | Worst-Regime Headroom |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | µV | 1.1578 | 1.380 | **+16.10%** | 1.4035 | 1.790 | **+21.59%** |
| Shared | µV | 0.8501 | 1.110 | **+23.42%** | 1.0424 | 1.395 | **+25.28%** |
| Selected | µV | 0.8950 | 1.190 | **+24.79%** | 1.0516 | 1.395 | **+24.61%** |
| Increment | µV/sample | 0.6680 | 0.860 | **+22.33%** | 0.7031 | 0.980 | **+28.26%** |
| Features | dimensionless | 0.0788 | 0.099 | **+20.44%** | 0.0888 | 0.129 | **+31.17%** |

Every continuous SLA has fair oracle headroom `>= 15%` (`+16.10%` to `+24.79%` on pooled axes, `+21.59%` to `+31.17%` on worst-regime axes).

## 5. Verdict
`ready_for_c` — All blind verification, authenticity, anonymity, discrimination control, and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` requirements are satisfied.
