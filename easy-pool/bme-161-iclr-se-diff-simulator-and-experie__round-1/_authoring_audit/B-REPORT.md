# Role B Blind Independent Verifier Report (`bme-161-iclr-se-diff-simulator-and-experie`)

## 1. Blind Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Provenance**: All agent-visible files (`instruction.md`, `task.toml`, `environment/**`) match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte with zero publication, author, venue, DOI, arXiv, GitHub, username, hostname, or internal path leaks.
- **Container & Harbor Hygiene**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded numeric env vars (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), and runs strictly offline (`allow_internet = false`).
- **Real-BME-Systems Authenticity**: Verified genuine biomedical signal processing & physics-informed neural simulator task using the upstream 12-lead ECG dynamical ODE plant (`utils/plant.py`), frontal Einthoven/Goldberger lead projection (`utils/frontal.py`), diffusion latent decoder (`vae/vae_model.py` `MiniDecoderMSE`), and causal longitudinal calibration under limb terminal permutations, Wilson Central Terminal chest reference bias, unknown drifting causal IIR front-end low-pass/high-pass filters, per-beat trigger jitter, AR(1) colored noise, abrupt step + burst motion artifacts, and full/partial precordial dropouts.
- **Contract Clarity**: `environment/CONTRACT.md` is mathematically unambiguous across every input key, physical state mapping, hard bound, acquisition-chain equation, training objective, gradient tolerance (`2e-8 + 2e-7 * |ref|`), and binary score ceiling.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Built independently from `CONTRACT.md` in three files (no `tests/Dockerfile`; runs natively inside the Harbor 0.28.0 main container):
- `tests/test.sh` (`21364958a529...`): creates `/logs/verifier`, cleans temporary directory via `trap cleanup EXIT`, enforces single-threaded numeric env vars, executes `/tests/run_verifier.py`, and guarantees valid `results.json` + `reward.txt` (`0.0` fallback) on any crash.
- `tests/workloads.py` (`21ad7e828636...`): independent deterministic generator (fixed `SeedSequence` seeds) producing all **980 hidden visits** (`4 regimes × 48 subjects × 5 visits = 960 visits` + `4 extreme-corner adversarial boundary subjects × 5 visits = 20 visits`), all validated against 100% of `CONTRACT.md` invariants.
- `tests/run_verifier.py` (`870d3d315fc5...`): 2-worker spawned multiprocessing harness (`OMP/OPENBLAS/MKL/torch threads = 1`) enforcing **8 distinct hidden families (40 mandatory checks)**:
  1. `integrity_and_training_probe` (3 checks): SHA-256 verification of all 6 immutable files (`engine.py`, `utils/{__init__,frontal,plant}.py`, `vae/{__init__,vae_model}.py`), module imports, and standalone 4-probe training audit verifying `MiniDecoderMSE` forward pre-hook (call count `== 1`, clean latent input `x0_pred` within `atol=rtol=1e-12`), read-only preservation of weights/schedule/inputs, and exact value + full autograd gradient match (`2e-8 + 2e-7 * |ref|`) across dynamical, Einthoven-violating frontal, and 16-pair log-spectral losses.
  2. `causality_determinism_and_resources` (3 checks): strict visit-by-visit causal handoff (`previous` + `memory` copies only), `A -> B -> A` cross-subject replay determinism (`atol = 1e-12` on `eta` and `memory`) with read-only input mutation checks, per-visit return contract + physical bounds + withheld query `|V| <= 5 mV` + per-visit training probe audit across all 960 regime visits, and combined peak RSS (`parent + worker0 + worker1 <= 3072 MiB`).
  3. `regime_cable_reseat` (6 checks): 48 subjects × 5 visits, 90% follow-up non-identity limb terminal permutations across all 5 swaps of $S_3$ + larger WCT chest reference `bias`.
  4. `regime_slow_front_end` (6 checks): 48 subjects × 5 visits, heavy low-pass pole `p in [0.56, 0.72]` with `|p - dial|` up to `0.114` and stronger high-pass distortion `hp in [0.945, 0.976]`.
  5. `regime_motion_dropout` (6 checks): 48 subjects × 5 visits, elevated abrupt step rate (44% on follow-up, `0.16–0.64 mV`) + 78% burst noise (`4–13` samples, `0.06–0.19 mV`) + 3 full chest outages (72%) + single-sign chest dropouts.
  6. `regime_axis_excursion` (6 checks): 48 subjects × 5 visits, amplified 4-mode correlated physiological drift (`load *= 1.32`) + wider HR (`48–102 bpm`) and trigger jitter (`<= 0.070 rad`).
  7. `pooled_regime_sla` (6 checks): unweighted arithmetic mean of the 4 regime means vs all 6 `CONTRACT.md` Pooled ceilings (unrounded float64 inclusive `<=`).
  8. `adversarial_boundary_stress` (4 checks): 4 extreme-corner subjects (20 visits) explicitly exercising all 6 $S_3$ limb permutations, boundary poles `p = 0.22` and `p = 0.72` with `|p - dial| = 0.115`, extreme HRs (`45.2` and `104.8 bpm`), max jitter (`0.08 rad`), max step (`0.64 mV`) + 13-sample `0.19 mV` burst, tight wave widths/gaps, large WCT bias, and 3 full chest outages + single-sign dropout on all remaining chest leads (`Voltage <= 12.0 µV`, `Outage <= 16.0 µV`, `Guidance <= 5.5%`).

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, **`40/40`** passed, `0` Harbor exceptions, verifier runtime **`106.87 s`** (`5.61×` margin under `verifier.timeout_sec = 600.0 s`), combined peak RSS **`1849.08 MiB`** (`parent=607.82`, `worker0=622.97`, `worker1=618.29 <= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, **`3/40`** passed, `0` Harbor exceptions, verifier runtime `9.2 s`, peak RSS `1793.7 MiB`.

### Oracle Continuous SLA Headroom Table (All 30 Contract Checks + Boundary Stress)
Minimum headroom across all 30 contract checks is **`+15.65%`** (`Motion dropout:Voltage`); every binding continuous axis sits cleanly in the `15%–24%` sweet spot:

| Scope | Voltage µV (ceil) | Slew mV/s (ceil) | Atrial µV (ceil) | Late µV (ceil) | Outage µV (ceil) | Guidance % (ceil) |
|---|---:|---:|---:|---:|---:|---:|
| **Pooled** | 4.696 / 5.68 (+17.33%) | 0.218 / 0.282 (+22.71%) | 3.525 / 4.38 (+19.52%) | 4.350 / 5.51 (+21.04%) | 6.344 / 7.60 (+16.53%) | 1.721 / 2.42 (+28.86%) |
| **Cable reseat** | 4.339 / 5.40 (+19.66%) | 0.215 / 0.282 (+23.68%) | 3.396 / 4.25 (+20.10%) | 3.903 / 5.06 (+22.86%) | 5.870 / 7.16 (+18.01%) | 1.797 / 2.45 (+26.66%) |
| **Slow front end** | 4.784 / 5.98 (+20.01%) | 0.217 / 0.278 (+21.80%) | 3.665 / 4.58 (+19.98%) | 4.336 / 5.98 (+27.49%) | 6.364 / 7.95 (+19.95%) | 1.720 / 2.40 (+28.33%) |
| **Motion dropout** | 4.926 / 5.84 (+15.65%) | 0.220 / 0.290 (+24.28%) | 3.670 / 4.47 (+17.90%) | 4.731 / 5.63 (+15.96%) | 6.528 / 7.75 (+15.77%) | 1.736 / 2.43 (+28.54%) |
| **Axis excursion** | 4.734 / 5.88 (+19.48%) | 0.220 / 0.293 (+25.05%) | 3.370 / 4.56 (+26.10%) | 4.431 / 5.71 (+22.39%) | 6.613 / 8.12 (+18.56%) | 1.633 / 2.53 (+35.47%) |
| **Boundary (4 subj)** | 4.662 / 12.0 (+61.15%) | — | — | — | 6.581 / 16.0 (+58.87%) | 1.447 / 5.50 (+73.70%) |

## 4. Independent Wrong-Control Discrimination Matrix (Frozen Verifier)
All **6** independent wrong controls (private scripts in `authoring/.../b-controls/`, never inside `tasks/`) scored **`0.0`** on the exact frozen verifier:

| Control | Description | Reward | Pass/Total | Failed Families | Pooled V (µV) | Pooled Slew (mV/s) | Pooled Outage (µV) | Pooled Guidance (%) | Time (s) | RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Oracle (Harbor)** | Reference causal 95×95 information filter + exact trainer | **1.0** | **40/40** | **0/8** | **4.696** | **0.218** | **6.344** | **1.721** | **106.9** | **1849.1** |
| **Control 1 (`nop`, Harbor)** | Untouched starter workspace | **0.0** | 3/40 | 8/8 | — | — | — | — | 9.2 | 1793.7 |
| **Control 2 (`standalone-bypass`)** | Bypass skipping `MiniDecoderMSE` forward path | **0.0** | 3/40 | 8/8 | — | — | — | — | 6.4 | 1744.2 |
| **Control 3 (`decoupled/naive`)** | Valid trainer + unwhitened OLS, no perm/bias/Kalman | **0.0** | 7/40 | 6/8 | 144.056 | 9.056 | 129.829 | 68.428 | 55.5 | 1803.6 |
| **Control 4A (`strong Huber-GN`)** | Valid trainer + perm/bias/p-search/Huber-IRLS/GN + diag prior | **0.0** | 7/40 | 6/8 | 44.121 | 3.426 | 67.854 | 28.314 | 123.8 | 1824.8 |
| **Control 4B (`ultra-strong AR1 diag Kalman`)** | Valid trainer + full AR(1)/jitter/pole/step/burst/perm/bias + diagonal marginal Kalman only | **0.0** | 8/40 | 6/8 | 18.538 | 0.951 | 45.551 | 4.453 | 101.9 | 1847.1 |
| **Control 5 (`archived r0_winner`)** | Recovered Round-0 winning submission (offline per-panel fit) | **0.0** | 7/40 | 6/8 | 160.043 | 10.091 | 235.977 | 80.136 | 577.2 | 2073.0 |

### Key Discrimination Insight
Even **Control 4B** — an ultra-strong competent baseline that implements every single acquisition-chain mechanism (exact $S_3$ permutation search, WCT bias, AR(1) whitening, causal IIR pole $p$ & $hp$, constant/ramp/step-changepoint projection, burst cluster masking, 8-mode orthogonal trigger jitter, exact trainer) while omitting only the off-diagonal spatial (`load @ load.T`) and posterior cross-covariances — fails **6/8 families** and **all 30 contract SLA checks** (`Pooled Voltage = 18.54 µV` vs `5.68 µV`, `Pooled Outage = 45.55 µV` vs `7.60 µV`, `Pooled Guidance = 4.45%` vs `2.42%`).

## 5. Docker Hygiene & Verdict
- Temporary verification image `bmebench-b-bme-161-iclr-se-diff-simulator-and-experie:verify` was removed via `docker rmi -f`.
- Verdict: **`ready_for_c`**.
