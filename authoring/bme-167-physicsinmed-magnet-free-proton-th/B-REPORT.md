# Role B Blind Independent Verification Report — `bme-167-physicsinmed-magnet-free-proton-th` (Round 2)

## 1. Pre-Check & Real-BME-Systems Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were inspected blind before inspecting `tests/` or running the oracle (and `solution/` was never read):

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified exact SHA-256 match for all 11 participant-surface files against `PUBLIC-HANDOFF.md`; regex scan confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks in `instruction.md`, `task.toml`, or `environment/**`. Original copyright notice is retained only in `tests/LICENSE`.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default root user (Harbor Codex compatible), and sets single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`).
- **Real-BME-Systems Authenticity**: Integrates directly into the upstream 4D proton therapy engine (`TimeCalculation/SVB.py`, `Simulations/SimuPT.py`, `Simulations/lookup_tables.py`, `Simulations/beam.dat`, `WeightOptimisation/Optimisation.py`, fixed `worker.py`). Requires coupled physical modeling of HU-to-RSP calibration, moving-compartment water-equivalent depth ray-tracing with entrance wedges, centered-difference volume factor, 3-point Simpson temporal exposure integration, Bragg-peak Gaussian pencil-beam transport, 3-pass non-anticipative respiratory feedback trees, nonlinear range-shifter thermal decay (`tau = 28000 ms`) with heat-dependent upstream transmission (`exp(-beta * h)`), exact pathwise integer charge-packet conservation (`q/8`, `Q <= capacity` before extraction, `Q >= 0`, exact `Q == 0` terminal), and clinical DVH/OAR safety limits.
- **Contract Clarity**: Cross-checked every equation in `CONTRACT.md` against `worker.py` and `Optimisation.hard_radiation_criterion`; zero ambiguities or contradictions.

## 2. Independent Physics Cross-Check & Hidden Verifier Design

An independent binary64 physics engine was written strictly from `CONTRACT.md` and cross-checked against `tests/physics_ref.py` across all 3 probes and all 12 hidden acceptance regimes:
- Timing points (`coords`): max absolute difference `0.000e+00`.
- Calibrated unit columns (`beams`): max absolute difference `1.78e-14` to `5.51e-14` Gy (binary64 machine precision, `> 6` orders of magnitude tighter than the `2e-7` Gy tolerance).
- Nonlinear thermal + charge replay (`C[2]`, `H_max`, `Target/Motion/Distal/Interim RMS`, `charge_ok`): exact agreement (`<= 1.31e-13` Gy dose, `0.0` heat, identical boolean charge legality).

The hardened hidden verifier (`tests/test.sh`, `tests/verifier.py`, `tests/physics_ref.py`, `tests/hidden_cases.py`) evaluates **29 mandatory hidden checks across 10 families** (`reward.txt = 1.0` iff `29/29` pass, else `0.0`):

| Family | Checks | Scope & Invariants Verified |
| --- | ---: | --- |
| `family_01_integrity` | 3 | Exact SHA-256 of 6 untouched workspace files & 3 editable prefixes; no `sitecustomize`/`usercustomize`/`.pth` hooks; `smoke.py` interface; read-only array immutability & repeatability (`<= 1e-12`). |
| `family_02_antibypass_calibration` | 3 | Anti-bypass transport probes (`lookup_ID * 1.37` + `generate_beam * 0.91` with call-count assertion; `HU_to_RSP[:,1] * 1.04`) and `2.5x` scaled optimizer integration probe (`mean_target in [9, 11]` Gy). |
| `family_03_physics_invariants` | 3 | CT edge clamping (`X` outside `[-40, +40]`, `z in {1,33,36,98}`, extreme HU, `dwell=0`, ties); steep fixed wedge + non-unit volume factor + sharp Simpson inflection + `live=0` counterfactual columns; high-`beta` (`<= 0.35`) 3-pass thermal/charge physics probe. |
| `family_04_regime_1_drift_wedge` | 2 | `r1_a`, `r1_b`: steep opposing entrance wedges (`±280 HU`), 1-2-4 tree, `N=105`, `K=3150`. |
| `family_05_regime_2_phase_delay` | 2 | `r2_a`, `r2_b`: non-monotone range-switching delays, large respiratory amplitude (`9.0–10.2 mm`), 1-2-3 tree, `N=96`, `K=2880`. |
| `family_06_regime_3_thermal_bottleneck` | 2 | `r3_a`, `r3_b`: compressed origin spacing (`3620 ms`), short pass gap (`4200 ms`), steep `loss_slope=1.28`, 1-2-4 tree, `N=105`, `K=3150`. |
| `family_07_regime_4_distal_oar` | 2 | `r4_a`, `r4_b`: strong mobile heterogeneity (`±155 HU`), 4 gates, 1-3-6 tree, `N=150`, `K=3600`. |
| `family_08_regime_5_amp_surge` | 2 | `r5_a`, `r5_b`: inter-pass amplitude surge (`6.8 -> 11.2 mm`), 1-2-6 tree, `N=135`, `K=4050`. |
| `family_09_regime_6_compound` | 2 | `r6_a`, `r6_b`: simultaneous steep wedge, high center HU, tight timing, 1-3-6 / 1-2-6 trees (`K=3600 / 4050`). |
| `family_10_pooled_and_resource` | 8 | Pooled 12-case & worst-regime ceilings on all 5 continuous axes (`target`, `motion`, `distal`, `interim`, `heat`), peak worker RSS `<= 3072 MiB`, full-scale acceptance-case determinism (`r1_a` repeat `<= 1e-12`), and zero workspace mutation during verification. |

## 3. Discrimination Control Matrix (6 Independent Wrong Controls)

All 6 wrong controls were executed in isolated Docker containers (`--rm --cpus=2`, single/capped BLAS threads) against the frozen hidden verifier (`authoring/.../b-controls/r2/`). All 6 failed with `reward = 0.0`:

| Control | Description | Pass / Total | Reward | Binding Failure Modes |
| --- | --- | ---: | ---: | --- |
| `c1_nop` | Untouched starter workspace | 2 / 25 | `0.0` | Fails all functional families (`NotImplementedError`). |
| `c2_standalone_bypass` | Re-implements beam table & `HU_to_RSP` directly, bypassing `self.generate_beam` | 12 / 29 | `0.0` | Caught by `family_02_antibypass_calibration` (`1/3`, failing both calibration probes) + all 6 regimes (`0/12`). |
| `c3_decoupled_static` | Exact timing/transport + decoupled pass-by-pass NNLS ignoring thermal attenuation & inter-pass charge tree | 14 / 29 | `0.0` | Passes integrity/calibration/physics (`9/9`); fails `0/12` regimes, charge conservation, Target (`2.127 > 0.475`), Motion (`0.416 > 0.083`), Interim (`1.003 > 0.387`). |
| `c4_r1_winner` | Archived Round 1 `gpt-6.2-sol medium` winning solution | 14 / 29 | `0.0` | Passes integrity/calibration/physics (`9/9`); fails `0/12` regimes, charge conservation, Target (`1.770 > 0.475`), Motion (`0.103 > 0.083`), Interim (`0.851 > 0.387`). |
| `c5_strong_competent_baseline` | Exact timing/transport + 2-step heuristic + iterated thermal L-BFGS-B + exact largest-remainder charge quantization + 4-sweep nonlinear coordinate/swap/carryover search | 13 / 29 | `0.0` | Passes `9/9` probes, `12/12` `charge_ok`, `12/12` `safety_ok`, Distal (`4.124 <= 4.82`), determinism (`0.0`); fails `0/12` regimes and **4 axes**: Target (`0.805 > 0.475`), Motion (`0.118 > 0.083`), Interim (`0.734 > 0.387`), Heat regmax (`4.026 > 3.97`). |
| `c6_strong_allk_qp_swap` | Exact timing/transport + all-`K` continuous L-BFGS-B relaxation with continuous carryovers + 3-iter exact thermal refinement + exact quantization + 3-sweep nonlinear coordinate/swap search | 14 / 29 | `0.0` | Passes `9/9` probes, `12/12` `charge_ok`, `12/12` `safety_ok`, Distal (`3.868 <= 4.82`), Heat (`3.623 <= 3.84`, regmax `3.813 <= 3.97`), determinism (`0.0`); fails `0/12` regimes and **3 competing axes**: Target (`0.571 > 0.475`, `-20.3%`; regmax `0.659 > 0.494`), Motion (`0.101 > 0.083`, `-22.2%`; regmax `0.128 > 0.087`), Interim (`0.490 > 0.387`, `-26.7%`; regmax `0.737 > 0.402`). |

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed native `harbor run -e docker` for both `oracle` and `nop`:

- **`oracle`**: `reward.txt = 1.0`, `29/29` passed, `0` Harbor exceptions, verifier elapsed **`107.91 s`** (`5.56×` below `verifier.timeout_sec = 600.0 s`), max single worker `11.37 s` (`<= 60 s`), peak worker RSS `953.1 MiB` (`<= 3072 MiB`), full-case determinism diff `0.0`, zero workspace mutation.
- **`nop`**: `reward.txt = 0.0`, `2/25` passed, `0` Harbor exceptions, verifier elapsed `4.84 s`.

### Oracle vs Strong Baseline (`c6`) vs Contract Ceilings

| Continuous Metric | Oracle Pooled | Pooled Ceiling | Oracle Pooled Headroom | Oracle RegMax | RegMax Ceiling | Oracle RegMax Headroom | Strong `c6` Pooled (RegMax) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target RMS (Gy) | `0.3826` | `0.475` | **`19.45%`** | `0.4092` | `0.494` | **`17.17%`** | `0.5712` (`0.6585`) FAIL |
| Motion RMS (Gy) | `0.0688` | `0.083` | **`17.16%`** | `0.0722` | `0.087` | **`16.98%`** | `0.1014` (`0.1277`) FAIL |
| Distal RMS (Gy) | `3.9045` | `4.820` | **`18.99%`** | `4.1052` | `5.020` | **`18.22%`** | `3.8683` (`4.3065`) PASS |
| Interim RMS (Gy) | `0.3148` | `0.387` | **`18.65%`** | `0.3389` | `0.402` | **`15.69%`** | `0.4903` (`0.7366`) FAIL |
| Peak Heat | `3.1341` | `3.840` | **`18.38%`** | `3.3477` | `3.970` | **`15.67%`** | `3.6233` (`3.8129`) PASS |

### Oracle Clinical Safety Margins (Worst Across All 72 Acceptance Scenarios)

| Safety Metric | Oracle Worst | Contract Limit | Headroom |
| --- | ---: | ---: | ---: |
| Target max (Gy) | `10.90` | `<= 13.30` | `18.0%` |
| Entrance max (Gy) | `7.59` | `<= 9.20` | `17.5%` |
| Distal max (Gy) | `7.96` | `<= 9.85` | `19.2%` |
| Target D95 (Gy) | `9.15` | `>= 7.65` | `19.6%` |
| Target V95 (%) | `79.2%` | `>= 65.0%` | `21.8%` |

Every continuous SLA sits inside the `15%–24%` fair headroom band (`15.67%–19.45%`), all 6 wrong controls (including the archived Round 1 winning strategy and two strong Round-2 optimization baselines) fail decisively (`0.0`), and native Harbor `oracle=1.0` / `nop=0.0` completes cleanly with zero exceptions. Task is **ready for Role C**.
