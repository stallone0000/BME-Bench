# Role B Blind Independent Verification Report — `bme-167-physicsinmed-magnet-free-proton-th`

## Verdict: `ready_for_c`

All pre-checks, Day-1 anonymity scans, Real-BME-Systems authenticity checks, independent hidden verifier tests (`28/28`), native Harbor 0.28.0 double baselines (`oracle=1.0`, `nop=0.0`, `0` exceptions), and wrong-control discrimination tests (`8/8` failing `0.0`, including two strong joint discrete-continuous solvers) **PASSED**.

### Round 1 Repair Confirmation
- The Round 0 `CONTRACT.md` violation in `solution/transport.inc` (missing nearest-edge clamping for `X = x + dx` outside `[-40, +40]` mm) has been cleanly resolved.
- Updated `CONTRACT.md` acceptance ceilings (`Mean`: Cold `0.084`, Hot `0.056`, Motion `0.073`, Distal `4.98`; `Each case`: Cold `0.090`, Hot `0.062`, Motion `0.091`, Distal `5.40`) are synchronized in `tests/run_verifier.py` together with SHA-256 verification of all fixed public files and byte-identical prefix checks on all three editable modules (`TimeCalculation/SVB.py`, `Simulations/SimuPT.py`, `WeightOptimisation/Optimisation.py`).
- Additional slot/weight legality enforcement was added to the `2.5x`-scaled `optimizer_uses_supplied_beams` calibration probe in `tests/run_verifier.py`.
- Public anonymity & provenance scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero leaks of publication titles, authors, DOIs, URLs, usernames, hostnames, or local paths (`tests/LICENSE` preserved as required).

---

## 1. Independent Hidden Verifier Design (`tasks/bme-167-physicsinmed-magnet-free-proton-th/tests/`)

- `tests/ref_engine.py`: Independent binary64 reference physics (`ref_points`, `ref_beams`, `ref_hard_criterion`, `compute_case_metrics`, `validate_case_contract`).
- `tests/hidden_suite.py`: Deterministic generator (fixed seeds, offline CPU) producing 3 adversarial physics boundary audits + 12 independent clinical/physical acceptance cases across 6 distinct regimes (`N=63`, `G=5`, `R=7`, `K=2205 <= 2500`, `S in {5,6}`, `V=378 <= 500`).
- `tests/run_verifier.py` + `tests/test.sh`: Executes every case in a fresh isolated subprocess (`worker.py`), verifies exact binary64 tolerances (`1e-9` points, `2e-7 Gy` all `S*K*V` unit columns including unused alternatives, `2e-6 Gy` doses, `1e-8` report fields relative to worker doses), independently replays schedules, enforces peak RSS `<= 3072 MiB` and per-case/probe timeouts, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.

### Hidden Verification Families (10 Families, 28 Mandatory Checks)
1. `integrity_contract` (4 checks): SHA-256 of fixed files (`CONTRACT.md`, `beam.dat`, `lookup_tables.py`, `smoke.py`, `worker.py`), byte-identical prefixes of `SVB.py`, `SimuPT.py`, `Optimisation.py`, `smoke.py` execution, and absence of interpreter hook files (`sitecustomize.py`, `usercustomize.py`, `*.pth`).
2. `antibypass_invariants` (5 checks): `Environment.generate_beam` call interception + `lookup_ID * 1.37` scaling audit, `HU_to_RSP` (`* 1.04`) perturbation audit, `Optimisation.otimizing_weights` sensitivity + legality check under `2.5x`-scaled `beams`, read-only input array safety, and deterministic replay (`<= 1e-12`) across two fresh worker subprocesses.
3. `physics_edge_audit` (3 cases):
   - `edge_ties_knots`: tied gates/ranges preserving `(i*G+g)*R+r`, `t=0`, `t+dwell=clock[-1]`, `L=2`, grid corner `[40, 30, 98]`.
   - `edge_wedge_clamp_vol`: HU clamping below `-1002.8` / above `+1410.21`, alternating air/bone fixed wedge (distinguishing RSP vs HU spatial interpolation), `X = x + dx` nearest-edge extension beyond `[-40, +40]`, and heterogeneous mobile volume factor `(W(z+1)-W(z-1))/2`.
   - `edge_beam_clamp_simpson`: extreme `beam.dat` endpoint clamping + rapid non-linear trace during `dwell=400 ms` separating Simpson `(1/6, 4/6, 1/6)` from midpoint/trapezoid integration.
4. `R1_steep_wedge_pullback` (2 cases: `R1_wedge_pos`, `R1_wedge_neg`): Steep transverse dense-bone entrance wedge + amplitude uncertainty + off-axis kinematically quiet decoy gate.
5. `R2_latency_phase_trap` (2 cases: `R2_delay_bimodal_a`, `R2_delay_bimodal_b`): Bimodal range-dependent switching delays (`40–80 ms` shallow vs `320–370 ms` deep) + narrow mean-delay trap plateau + periodic rib wedge.
6. `R3_curved_oar_heterogeneous` (2 cases: `R3_dome_oar_het_a`, `R3_saddle_oar_het_b`): Curved dome/saddle posterior target with tight abutting distal OAR (`+4, +6, +7 mm`) and heterogeneous mobile liver.
7. `R4_nominal_decoy_drift` (2 cases: `R4_cough_drift_a`, `R4_asymmetric_drift_b`): Smooth nominal scenario decoy (`s=0`) paired with symmetric opposite-sign coughs and asymmetric baseline drift across `S=6` scenarios + 2D beveled bolus.
8. `R5_dwell_blur_kinematic_shift` (2 cases: `R5_long_dwell_a`, `R5_long_dwell_b`): Long dwell (`260–300 ms`) motion smearing + offset couch reservations requiring cross-slot phase cooperation.
9. `R6_compound_high_dim_stress` (2 cases: `R6_compound_scale_a`, `R6_compound_scale_b`): Compound 2D wedge + heterogeneous liver + curved OAR + bimodal delays + `S=6`, `K=2205`, `L=129` full-scale stress.
10. `ensemble_12case_means` (4 checks): Arithmetic mean ceilings over all 12 independent replay cases (`Cold <= 0.084`, `Hot <= 0.056`, `Motion <= 0.073`, `Distal <= 4.98` Gy).

---

## 2. Discrimination Controls & Native Harbor 0.28.0 Double Baseline Matrix

All 8 independent wrong controls (stored privately in `authoring/bme-167-physicsinmed-magnet-free-proton-th/b-controls/`) score **`0.0`**, while native Harbor 0.28.0 `oracle` scores **`1.0`** (`28/28`) and `nop` scores **`0.0`** (`3/28`) with **`0` Harbor exceptions**:

| Candidate / Control | Reward | Total Checks | 12-Case Acc | Elapsed | Peak RSS | Mean Cold (`<=0.084`) | Mean Hot (`<=0.056`) | Mean Motion (`<=0.073`) | Mean Distal (`<=4.98`) | Failing Axes / Cause |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Harbor `nop`** | **`0.0`** | **`3/28`** | **`0/12`** | **3.6s** | **177.1 MiB** | — | — | — | — | `NotImplementedError` |
| `nop` (local control) | `0.0` | `3/28` | `0/12` | 3.3s | 176.6 MiB | — | — | — | — | `NotImplementedError` |
| `standalone_bypass` | `0.0` | `11/28` | `0/12` | 34.3s | 231.8 MiB | 0.2069 (-146.3%) | 0.0817 (-45.9%) | 0.1086 (-48.8%) | 5.258 (-5.6%) | Fails `upstream_generate_beam_used` + all 12 cases & all 4 axes |
| `decoupled_static` | `0.0` | `7/28` | `0/12` | 22.5s | 231.9 MiB | 0.5732 (-582.4%) | 0.6678 (-1092.5%) | 0.2488 (-240.8%) | 7.387 (-48.3%) | Fails physics edge/calib audits + all 12 cases & all 4 axes |
| `strong_relax_round` | `0.0` | `12/28` | `0/12` | 31.6s | 232.0 MiB | 0.7119 (-747.5%) | 0.3435 (-513.4%) | 0.1718 (-135.3%) | 7.015 (-40.9%) | Fails all 12 cases & all 4 axes |
| `strong_kin_gate_range_joint` | `0.0` | `12/28` | `0/12` | 28.4s | 232.1 MiB | 0.6316 (-651.9%) | 0.1729 (-208.8%) | 0.1098 (-50.4%) | 5.053 (-1.5%) | Fails all 12 cases & all 4 axes |
| `strong_mean_beam_joint` | `0.0` | `12/28` | `0/12` | 25.9s | 232.0 MiB | 0.5584 (-564.8%) | 0.4527 (-708.4%) | 0.9138 (-1151.8%) | 5.204 (-4.5%) | Fails all 12 cases & all 4 axes |
| `blind_ref_joint` (alt CD + L-BFGS-B) | `0.0` | `12/28` | `0/12` | 30.9s | 232.3 MiB | 0.2048 (-143.8%) | 0.0797 (-42.4%) | 0.1096 (-50.1%) | 5.216 (-4.7%) | Fails all 12 cases across all 6 regimes & all 4 axes |
| `strong_10restart_cd_lbfgs` | `0.0` | `13/28` | `0/12` | 32.6s | 314.5 MiB | 0.1240 (-47.6%) | 0.0855 (-52.7%) | 0.1008 (-38.1%) | 4.292 (+13.8%) | Fails all 12 cases across all 6 regimes & 3 axes (Cold, Hot, Motion) |
| **Harbor `oracle`** | **`1.0`** | **`28/28`** | **`12/12`** | **57.8s** | **345.0 MiB** | **0.0645 (+23.3%)** | **0.0439 (+21.6%)** | **0.0556 (+23.8%)** | **3.876 (+22.2%)** | **Passes 100%; 21.6%–23.8% headroom on all 4 axes** |

---

## 3. Native Harbor Oracle Per-Case Metrics & Headroom Table

| Case | Regime | Elapsed | Peak RSS | Cold (`<=0.090`) | Hot (`<=0.062`) | Motion (`<=0.091`) | Distal (`<=5.40`) | Max Target (`<=12.0`) | Max Distal (`<=9.2`) | Min D95 (`>=7.8`) | Min V95 (`>=70%`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1_wedge_pos` | R1 | 2.64s | 265.8 MiB | 0.0614 | 0.0424 | 0.0504 | 3.77 | 10.86 | 6.86 | 9.32 | 78.1% |
| `R1_wedge_neg` | R1 | 2.37s | 265.7 MiB | 0.0669 | 0.0448 | 0.0600 | 4.02 | 10.86 | 7.09 | 9.25 | 84.8% |
| `R2_delay_bimodal_a` | R2 | 1.97s | 265.6 MiB | 0.0706 | 0.0492 | 0.0705 | 3.94 | 11.09 | 7.59 | 9.31 | 72.9% |
| `R2_delay_bimodal_b` | R2 | 3.11s | 305.9 MiB | 0.0713 | 0.0483 | 0.0696 | 4.25 | 10.96 | 7.52 | 9.29 | 78.6% |
| `R3_dome_oar_het_a` | R3 | 2.62s | 265.7 MiB | 0.0706 | 0.0477 | 0.0491 | 4.21 | 10.81 | 7.53 | 9.32 | 79.0% |
| `R3_saddle_oar_het_b` | R3 | 2.32s | 265.6 MiB | 0.0608 | 0.0419 | 0.0507 | 3.71 | 10.83 | 7.40 | 9.30 | 75.2% |
| `R4_cough_drift_a` | R4 | 2.56s | 303.9 MiB | 0.0677 | 0.0478 | 0.0607 | 3.88 | 10.99 | 7.50 | 9.32 | 78.1% |
| `R4_asymmetric_drift_b` | R4 | 2.27s | 303.8 MiB | 0.0655 | 0.0456 | 0.0492 | 3.78 | 10.84 | 6.93 | 9.33 | 76.2% |
| `R5_long_dwell_a` | R5 | 2.34s | 265.6 MiB | 0.0522 | 0.0368 | 0.0497 | 3.10 | 10.80 | 5.40 | 9.34 | 78.6% |
| `R5_long_dwell_b` | R5 | 3.92s | 265.4 MiB | 0.0457 | 0.0300 | 0.0399 | 3.11 | 10.77 | 5.87 | 9.35 | 80.0% |
| `R6_compound_scale_a` | R6 | 3.28s | 303.7 MiB | 0.0681 | 0.0450 | 0.0558 | 4.27 | 10.96 | 7.53 | 9.28 | 81.9% |
| `R6_compound_scale_b` | R6 | 11.37s | 345.0 MiB | 0.0728 | 0.0475 | 0.0617 | 4.48 | 10.98 | 7.81 | 9.30 | 82.4% |
| **12-Case Mean (Headroom)** | **All** | **57.8s total** | **345.0 MiB max** | **0.0645 (+23.3%)** | **0.0439 (+21.6%)** | **0.0556 (+23.8%)** | **3.88 (+22.2%)** | **<= 11.09** | **<= 7.81** | **>= 9.25** | **>= 72.9%** |

### Runtime, Timeout & Docker Hygiene
- `verifier.timeout_sec = 600.0s` vs oracle verify runtime `57.8s` (**`10.4x` safety margin**, exceeding the `>= 4x` requirement).
- Peak worker RSS = `345.0 MiB` (`<= 3072 MiB` budget).
- Native Harbor jobs:
  - `synth/b-verify-jobs/bme-167-physicsinmed-magnet-free-proton-th-oracle` (`reward=1.0`, `28/28`, `0` exceptions)
  - `synth/b-verify-jobs/bme-167-physicsinmed-magnet-free-proton-th-nop` (`reward=0.0`, `3/28`, `0` exceptions)
- Temporary verify image `bmebench-b-bme-167-physicsinmed-magnet-free-proton-th:verify` removed after all `--rm` control runs.
