# Role B Independent Blind Verification Report — `bme-270-ieeetbme-pulse-a-dl-assisted-physi`

## Verdict: `ready_for_c`

Role A's repaired task (`CONTRACT.md`, `environment/`, and `solution/`) **PASSES** all blind pre-checks, all 140 mandatory hidden verification checks in native Harbor 0.28.0 (`oracle = 1.0`, `nop = 0.0`, `0` exceptions), out-of-sample fresh-seed generalization (`seed + 260000 = 991000`, `10/10` SLAs pass with `+16.0%` to `+22.7%` headroom), and strict discrimination against all **6 independent wrong controls** (including two strong competent classical/nonlinear baselines, both scoring `0.0`).

---

## 0. Pre-Check Summary (Strict Blind Audit)
- **Day-1 Anonymity & Zero Provenance Leaks**: PASS. Automated scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/*.py` / `tests/test.sh` confirmed zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Docker Base & User Hygiene**: PASS. `environment/Dockerfile` uses `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: PASS. Uses real 490-node epicardial sock recordings (`beat00..16.npy`, `points.npy`), real `(192, 490)` BEM torso-tank transfer operators (`op00..31.npy`), and the authentic fixed physics-guided inverse pipeline (`DFBlock -> Denoiser -> DFBlock`) in `engine.py`.
- **Contract Clarity**: PASS. `CONTRACT.md` specifies unambiguous interfaces, array shapes/conventions, validity bounds, exact formulas for all 5 losses, and all 10 unrounded pooled/worst-regime acceptance ceilings (`0.105 / 0.148`, `0.086 / 0.116`, `0.234 / 0.292`, `0.408 / 0.538`, `0.0151 / 0.019`).

---

## 1. Independent Blind Hidden Verifier Architecture (`tests/`)
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), `trap cleanup EXIT`, bounded threads (`=2`), crash/timeout resilient, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/fixtures.py`: Deterministic generator producing **12 distinct clinical/physical adversarial regimes × 10 records = 120 hidden records** (seeds `731000 + 100*r + k`), cycling across all 17 experimental beats (`T in [125, 159]`) and all 4 BEM operator pairs (`op{g}0` / `op{g}1`), verified to satisfy every `CONTRACT.md` invariant (`reference` zero on `[:25]` and `[-25:]`; `X` and `Y` exact zero on `[:6]` and `[-6:]`, spatially mean-referenced; `max(|X|) <= 80 mV`; strictly positive denominators):
  1. `R01_global_shift_scale`: Beat-wide time shift (`±10 ms`) + amplitude scaling (`0.74–1.30`) + regional/morph/conductor mismatch + drift/noise/spikes.
  2. `R02_conduction_stretch`: Beat-wide conduction stretch/compression (`0.85–1.15`) + AR(1) colored noise (`rho=0.60`).
  3. `R03_regional_timing`: Strong smooth regional advances/delays (`5.8 ms`) + regional amplitude gradient (`±18%`).
  4. `R04_focal_slowing`: Localized focal conduction slowing (`+7.2 ms`, `sigma=15–22 mm`) + focal attenuation (`-26%`).
  5. `R05_within_beat_warp`: Non-linear within-beat temporal warp (`±2.3 ms`) + stretch + regional timing.
  6. `R06_waveform_morph`: Waveform shape/morphology deviations (`morph=0.115`, smooth spatio-temporal + derivative perturbations).
  7. `R07_static_conductor`: Elevated static volume-conductor mismatch (`w in [0.40, 0.62]` between `op{g}0` and `op{g}1`).
  8. `R08_timevar_conductor`: Time-varying volume conductor during the beat (`w(t)` sweeping `0.10 -> 0.62`).
  9. `R09_heavy_drift_cm`: Heavy per-lead drift (`0.95*rms` DC/linear + quadratic wander) + strong time-varying common-mode (`1.6*rms`).
  10. `R10_spikes_bursts`: Heavy intermittent electrode artifacts (50 impulsive spikes across all samples including quiet ends + 12 multi-sample bursts).
  11. `R11_bad_leads_noise`: 6 unflagged bad leads (intermittent 15–35 ms dropouts, mid-beat step discontinuities, loose high-noise leads) + elevated colored noise (`0.060`).
  12. `R12_coupled_stress`: Simultaneous multi-mechanism combination of regional + focal slowing + within-beat warp + morphology + time-varying volume conductor + nonlinear drift + common-mode + spikes/bursts + bad leads.
- `tests/verifier.py`: Runs **140 mandatory checks across 15 families**:
  - `integrity` (5 checks): SHA-256 byte-exact `engine.py`, byte-exact prefix through `# Extension boundary` + AST redefinition checks on `model_utils.py` and `models.py`, `no_import_shadowing` (blocking `numpy`/`scipy`/`torch`/`threadpoolctl`/`sitecustomize`/`usercustomize` overrides), and runtime anti-bypass instrumentation verifying `condition` (1×), `DFBlock` (3×), `normalize_by_axis` (1×), `denormalize` (1×), `Denoiser.forward` (1×), `Denoiser.restore` (1×), threads `<= 2`, and zero stray stdout.
  - `invariants` (5 checks): `zero_span_edge_t125` (`y=0`, `span=0`, `T=125`), `zero_span_edge_t159` (`y=0`, `span=0`, `T=159`), `determinism_order_independence` (same-process `[0,1,2]` vs `[2,0,1]` + fresh-process repeat `<= 1e-10`), `interface_side_channel_isolation` (standalone `Denoiser.forward` vs paired vs interleaved `condition(other)` `<= 1e-10`), and `resource_memory_and_runtime_budget` (`<= 3072 MiB` RSS, `<= 550 s`).
  - `R01..R12` (120 checks): Persistent single-worker execution through `/workspace/engine.py` checking all phantom validity bounds (`float64`, finite, `(490, T)`, `max(|P|) <= 100 mV`, `max(|P.mean(0)|) <= 1e-8 mV`) on all 120 records.
  - `contract_sla` (10 checks): All 10 unrounded inclusive `<=` comparisons from `CONTRACT.md`.

---

## 2. Wrong-Control Discrimination Matrix & Harbor Double Baseline

All controls stored privately under `authoring/bme-270-ieeetbme-pulse-a-dl-assisted-physi/b-controls/` (never under `tasks/`).

| Candidate | Pass / Total | Reward | Runtime (s) | Peak RSS (MiB) | Pooled (T / S / Sl / Act / Fwd) | Worst Regime (T / S / Sl / Act / Fwd) | Outcome Summary |
|---|---:|---:|---:|---:|---|---|---|
| `CONTRACT.md` Ceilings | 140/140 | 1.0 | `<= 550` | `<= 3072` | `0.105 / 0.086 / 0.234 / 0.408 / 0.0151` | `0.148 / 0.116 / 0.292 / 0.538 / 0.019` | All 140 checks mandatory |
| **Control 1: `nop`** | 10 / 140 | **0.0** | 35.6 | 546.2 | `inf` (120 validity fails) | `inf` | Unconditioned noise/drift violates `\|P\| <= 100 mV` + all 10 SLAs |
| **Control 2: `standalone_bypass`** | 128 / 140 | **0.0** | 10.2 | 533.7 | `0.4020 / 0.3448 / 0.9997 / 3.130 / 0.2447` | `0.4627 / 0.4003 / 1.1005 / 3.807 / 0.2827` | Caught by `engine_py_intact`, `runtime_pipeline_antibypass`, + 10 SLAs |
| **Control 3: `decoupled_static`** | 130 / 140 | **0.0** | 43.4 | 551.0 | `0.3521 / 0.3238 / 1.0012 / 3.060 / 0.0341` | `0.4062 / 0.3718 / 1.0926 / 3.739 / 0.0374` | Fails all 10/10 SLA checks |
| **Control 4: `strong_competent_baseline`** | 130 / 140 | **0.0** | 46.5 | 600.6 | `0.1664 / 0.1544 / 0.5549 / 1.125 / 0.0186` | `0.2051 / 0.1903 / 0.6863 / 1.470 / 0.0236` | Fails all 10/10 SLAs (`-23.3%` to `-175.8%`) |
| **Control 5: `side_channel_cheat`** | 9 / 140 | **0.0** | 25.6 | 549.7 | `inf` | `inf` | Caught by `interface_side_channel_isolation` + validity/SLAs |
| **Control 6: `strong_nonlinear_reg`** | 131 / 140 | **0.0** | 63.2 | 597.2 | `0.1254 / 0.1114 / 0.4131 / 0.758 / 0.0169` | `0.1383 / 0.1269 / 0.5004 / 0.929 / 0.0225` | Full IRLS + coarse search + L-BFGS smooth spatial timing/amp + Laplacian residual still fails **9/10 SLAs** across all 5 metric axes (`-9.4%` to `-85.8%`) |
| **Native Harbor `oracle` (`solution/`)** | **140 / 140** | **1.0** | **60.4** | **601.0** | `0.0842 / 0.0690 / 0.1895 / 0.333 / 0.0121` | `0.1147 / 0.0918 / 0.2341 / 0.442 / 0.0158` | **PASSES ALL 140/140** (`+17.0%` to `+22.5%` headroom; `0` Harbor exceptions) |
| **Native Harbor `nop`** | **10 / 140** | **0.0** | 28.9 | 551.4 | `inf` | `inf` | `0` Harbor exceptions, clean `0.0` |
| **Oracle on Unseen Fresh Seeds (`991000`)** | **10 / 10 SLAs** | **1.0** | 23.0 | — | `0.0820 / 0.0679 / 0.1850 / 0.322 / 0.0120` | `0.1165 / 0.0897 / 0.2452 / 0.451 / 0.0147` | **PASSES ALL 10/10 SLAs** (`+16.0%` to `+22.7%` headroom; proves zero seed overfitting) |

---

## 3. Oracle SLA Headroom & Budget Table (Native Harbor 0.28.0)

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime | Worst Ceiling | Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Temporal relative error | `0.084229` | `0.105` | **`+19.78%`** | `0.114651` | `0.148` | **`+22.53%`** |
| Spatial map distance | `0.068981` | `0.086` | **`+19.79%`** | `0.091754` | `0.116` | **`+20.90%`** |
| Slope error | `0.189490` | `0.234` | **`+19.02%`** | `0.234112` | `0.292` | **`+19.82%`** |
| Activation error (ms) | `0.333061` | `0.408` | **`+18.37%`** | `0.442245` | `0.538` | **`+17.80%`** |
| Forward error | `0.012093` | `0.0151` | **`+19.91%`** | `0.015771` | `0.019` | **`+17.00%`** |

- **Verifier timeout ratio**: `verifier.timeout_sec = 600.0 s` vs oracle verify runtime `60.36 s` (`9.94× >= 4×` required).
- **Peak memory**: `600.97 MiB` vs `3072 MiB` budget (`19.6%` of budget).
- **Post-freeze solution audit**: `solution/condition.py` and `solution/restore.inc` implement clean, deterministic, physics-based signal conditioning (curvature-weighted lead precision, joint `[U, 1]` leverage-adjusted Huber IRLS, mode-dependent DCT smoothing) and physics-coupled spatio-temporal registration (exact 2-step `DFBlock` singular-response inversion, spectral conductor reweighting, coarse global search, inverse-covariance spatial kernel + within-beat clock warp with coarse-to-fine derivative-coupled L-BFGS-B, plus Laplacian-regularized morphology residual). Zero case IDs, lookup tables, seed tuning, or side channels.

---

## 4. Per-Regime Comparison Table (Harbor Oracle vs Strong Baselines)

| Regime | Native Harbor Oracle (T / S / Sl / Act / Fwd) | Control 4 Strong Classical (T / S / Sl / Act / Fwd) | Control 6 Strong Nonlinear Reg (T / S / Sl / Act / Fwd) |
|---|---|---|---|
| `R01_global_shift_scale` | `0.0746 / 0.0619 / 0.1662 / 0.269 / 0.0107` | `0.1569 / 0.1412 / 0.5160 / 0.965 / 0.0160` | `0.1123 / 0.0991 / 0.3612 / 0.619 / 0.0142` |
| `R02_conduction_stretch` | `0.0747 / 0.0614 / 0.1633 / 0.316 / 0.0118` | `0.1462 / 0.1312 / 0.4915 / 0.970 / 0.0167` | `0.1070 / 0.0950 / 0.3515 / 0.636 / 0.0155` |
| `R03_regional_timing` | `0.0615 / 0.0512 / 0.1544 / 0.264 / 0.0104` | `0.2051 / 0.1903 / 0.6863 / 1.470 / 0.0189` | `0.1236 / 0.1111 / 0.4313 / 0.794 / 0.0155` |
| `R04_focal_slowing` | `0.0903 / 0.0771 / 0.2210 / 0.442 / 0.0104` | `0.1866 / 0.1805 / 0.5890 / 1.325 / 0.0170` | `0.1373 / 0.1224 / 0.4348 / 0.887 / 0.0147` |
| `R05_within_beat_warp` | `0.0677 / 0.0594 / 0.1734 / 0.305 / 0.0103` | `0.1640 / 0.1677 / 0.5886 / 1.262 / 0.0154` | `0.1303 / 0.1269 / 0.4718 / 0.929 / 0.0140` |
| `R06_waveform_morph` | `0.0906 / 0.0756 / 0.2341 / 0.412 / 0.0110` | `0.1636 / 0.1442 / 0.5210 / 1.049 / 0.0165` | `0.1286 / 0.1049 / 0.4024 / 0.724 / 0.0147` |
| `R07_static_conductor` | `0.1147 / 0.0918 / 0.2191 / 0.392 / 0.0141` | `0.1556 / 0.1338 / 0.5036 / 0.964 / 0.0210` | `0.1352 / 0.1130 / 0.4175 / 0.780 / 0.0196` |
| `R08_timevar_conductor` | `0.1071 / 0.0797 / 0.1925 / 0.297 / 0.0140` | `0.1822 / 0.1621 / 0.5432 / 1.142 / 0.0197` | `0.1301 / 0.1100 / 0.3469 / 0.646 / 0.0174` |
| `R09_heavy_drift_cm` | `0.0846 / 0.0723 / 0.1868 / 0.319 / 0.0158` | `0.1514 / 0.1475 / 0.4963 / 1.033 / 0.0185` | `0.1210 / 0.1121 / 0.3858 / 0.738 / 0.0175` |
| `R10_spikes_bursts` | `0.0756 / 0.0593 / 0.1736 / 0.309 / 0.0115` | `0.1535 / 0.1566 / 0.5718 / 1.111 / 0.0208` | `0.1221 / 0.1142 / 0.4653 / 0.794 / 0.0195` |
| `R11_bad_leads_noise` | `0.0754 / 0.0594 / 0.1715 / 0.270 / 0.0124` | `0.1696 / 0.1481 / 0.5475 / 1.091 / 0.0193` | `0.1193 / 0.1035 / 0.3884 / 0.663 / 0.0175` |
| `R12_coupled_stress` | `0.0940 / 0.0787 / 0.2181 / 0.401 / 0.0128` | `0.1624 / 0.1499 / 0.6036 / 1.123 / 0.0236` | `0.1383 / 0.1252 / 0.5004 / 0.885 / 0.0225` |
| **Pooled / Ceiling** | `0.0842 / 0.0690 / 0.1895 / 0.333 / 0.0121` | `0.1664 / 0.1544 / 0.5549 / 1.125 / 0.0186` | `0.1254 / 0.1114 / 0.4131 / 0.758 / 0.0169` |
| **Worst / Ceiling** | `0.1147 / 0.0918 / 0.2341 / 0.442 / 0.0158` | `0.2051 / 0.1903 / 0.6863 / 1.470 / 0.0236` | `0.1383 / 0.1269 / 0.5004 / 0.929 / 0.0225` |
