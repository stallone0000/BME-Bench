# Role B Blind Independent Grader & Verification Report — Round 2

- **Task ID**: `bme-206-neurips-brainpro-process-condition` (`T01_BSP`, `neuro-signal`, CPU ARM64)
- **Status**: `ready_for_c`
- **Verifier artifacts**:
  - `tasks/bme-206-neurips-brainpro-process-condition/tests/test.sh` (SHA-256: `f8d10edbbb978ab14b5822ce8e55b573832afdd19dde6c93cf03b0706159858e`)
  - `tasks/bme-206-neurips-brainpro-process-condition/tests/verifier.py` (SHA-256: `c8733559054234c9e03b10603c30f19a7cbc6a4c0086c971c108274a51ca90c9`)

## 1. Pre-Check: Blind Independence, Day-1 Anonymity & Authenticity

1. **Blind design**: The hidden verifier (`tests/test.sh`, `tests/verifier.py`) was designed and implemented strictly from the agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) prior to inspecting `solution/`.
2. **Day-1 anonymity & provenance audit**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, or `environment/**`. Institutional `LICENSE-CBCR` is retained byte-identically.
3. **Container & environment check**: `environment/Dockerfile` builds from authorized base image `bmebench-base-neuro-signal:arm64`, keeps default root user, sets CPU thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and requests `gpus = 0`, `cpus = 2`, `memory_mb = 4096`.
4. **Real-BME-systems authenticity**: Genuine real-time causal scalp EEG inverse reconstruction problem directly integrated with upstream `SpatialLearner` (coarse regional + fine electrode spatial filtering with `GELU` + `GroupNorm(4, 8)`), `MaskedWindow`, `channels.py` 60-lead 10-10 montage/grouping, and `window.py` protocol region weighting.

## 2. Independent Hidden Verifier Architecture (8 Families, 40 Checks)

`tests/test.sh` runs inside the Harbor main container (no `tests/Dockerfile`, offline, `trap cleanup EXIT`, 2-thread BLAS/OMP/Torch caps, 580 s guard inside 600 s verifier timeout), writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff all 40 mandatory checks pass, else `0.0`).

| Family | Checks | Scope & Adversarial Regimes |
|---|---:|---|
| `F0_integrity_and_antibypass` | 5 | Byte-exact SHA-256 verification of frozen `channels.py`, `window.py`, and `spatial.py` through `# Extension point`; module import; live anti-monkey-patch probe verifying `SpatialLearner.forward` matches an independent `FrozenSpatialRef` to `<= 1e-12`. |
| `F1_calibration` | 12 | Independent electrode-basis linear response checks (`max abs err <= 1e-10`) across full 60 leads (all 3 cues), rescaled banks (`1e-3`, `1e3`, asymmetric `1e-2`/`1e2`, zero-fine, zero-coarse), minimal 1-grouped + 3-midline montage, uneven sparse groups, reversed 60-lead order, and shuffled 45-lead order; verifies `front_end` absence, native `float64` `ndarray`, and parameter immutability. |
| `F2_causality_determinism_contract` | 3 | (1) Prefix replay (`<= 1e-9 µV`) on fresh models with an intervening distractor session, future-frame voltage/crossbar/drive perturbations (zero-lookahead), non-writeable inputs, `self.front_end` identity check, `<= 1000 µV` range bounds, and received zero packets; (2) single-frame prefix (`J=1`); (3) boundary extremes (`fraction in {0, 1}`, `rate in {0.11, 0.44}`, `sd in {3, 16}`). |
| `F3_regime_nominal_crossbar` | 3 | Affective, motor, residual (`3 × 20 = 60` sessions): `C in [38,46]`, moderate-to-high mechanical drive switching `[5.0,7.0]` / `[9.2,12.0]`, 3–5 crossbar switches, 2–3 resyncs, balanced faults (`<= n_vis // 5`). |
| `F4_regime_high_rebound_overlap` | 3 | Affective, motor, residual (`60` sessions): high mechanical drive `sd in [9.8,15.8]`, very strong `P`-to-protocol topography overlap (`~0.994`), 3–6 crossbar switches, 2–3 resyncs. |
| `F5_regime_resync_fault_sparse` | 3 | Affective, motor, residual (`60` sessions): sparse/skewed persistent coverage (`C in [34,44]`, `p_vis in [0.28,0.76]`), frequent unannounced resynchronization (3–5 events), heavy unflagged contact faults (transient, attenuation, bridging + white noise SD 6–10). |
| `F6_regime_dc_crossbar_slow_stress` | 3 | Affective, motor, residual (`60` sessions): 5–8 abrupt crossbar switches, high DC feedback noise (`eta in [0.72,0.95]`), strong AR(2) reference drift (`sigma_r in [0.78,0.95]`) and 4–7 large blink excursions (`45–105 µV`), high mechanical drive. |
| `F7_pooled_sla_and_resources` | 8 | All 6 pooled 240-session RMSE ceilings (inclusive float64 comparison), peak RSS `<= 3072 MiB`, and wall-clock guard `<= 580 s`. |

All 12 regimes honor `CONTRACT.md`'s lower-bound early-exit rule (stopping a regime early only when all six ceilings would still be exceeded with zero loss on remaining sessions).

## 3. Discrimination Controls Matrix (6 Independent Wrong Controls)

All controls were stored privately under `authoring/bme-206-neurips-brainpro-process-condition/b-controls/` (and archived `a-controls/r1_winner/`) and run in isolated `--rm --cpus=2` containers against the exact frozen verifier:

| Control | Pass/Total | Reward | Sessions | Wall s | RSS MiB | Pooled RMSEs (`Combined / Slow / Rebound / Increment / Features / Seam`) & Failure Mode |
|---|---:|---:|---:|---:|---:|---|
| `nop` | 7/40 | **0.0** | 0 | 2.41 | 523.7 | Fails F1 calibration (12/12), F2 (3/3), and all 12 regimes (`NotImplementedError`). |
| `standalone_bypass` | 7/40 | **0.0** | 0 | 2.79 | 523.2 | Ignores live `SpatialLearner` banks; fails all 12 calibration basis checks and all 12 regimes. |
| `decoupled_naive` | 22/40 | **0.0** | 71 | 14.05 | 538.2 | Passes F0/F1/F2; fails 12/12 regimes & 6/6 pooled SLAs (lower bounds: `7.702 / 1.097 / 11.534 / 3.027 / 0.512 / 9.841`). |
| `strong_competent_baseline` | 22/40 | **0.0** | 54 | 35.26 | 538.8 | Full multi-stage DCT-II pilot `(g,d)` + resync + IRLS Huber + crossbar + 2-step `b` & `m->h` + 180-dim frame MAP smoother (no joint `(Z,r,b,h,m)` covariance); passes F0/F1/F2, fails 12/12 regimes & 6/6 pooled SLAs (lower bounds: `5.780 / 2.269 / 7.109 / 1.030 / 0.320 / 0.990`). |
| `r1_winner` (Round 1 winning trial `PscQb69`) | 22/40 | **0.0** | 26 | 19.23 | 559.2 | Passes F0/F1/F2; fails 12/12 regimes & 6/6 pooled SLAs (lower bounds: `6.566 / 1.832 / 7.993 / 1.369 / 0.307 / 1.044`). |
| `fullcov_uncoupled_rebound` | 27/40 | **0.0** | 240 | 58.13 | 556.8 | Near-oracle full joint covariance over `(Z,r,b)` + exact pilot/crossbar/resync/fault/seam, only decoupling `m[j] -> h[j+1]` (marginal stationary `Var(h)`); fails **12/12 regimes** (all 4 regime families F3–F6) and pooled `Rebound = 2.070 > 1.58` (worst regime `2.204 > 1.72`). |

**6 / 6 wrong controls failed `0.0`** cleanly with zero false positives.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively via `harbor run -e docker`:
- **`oracle`**: `reward.txt = 1.0`, `40/40` checks passed, `0` Harbor exceptions, verifier wall time `58.86 s` (total job runtime `80 s`; `verifier.timeout_sec = 600.0 s` gives **`10.19×`** timeout margin, well above `4×`), peak RSS `556.01 MiB` (`<= 3072 MiB`).
- **`nop`**: `reward.txt = 0.0`, `7/40` checks passed, `0` Harbor exceptions, verifier wall time `6.99 s`, peak RSS `523.70 MiB`.

### Oracle Continuous SLA Headroom Table (240 Sessions, 12 Regimes)

| Axis | Unit | Pooled Ceiling | Oracle Pooled | Pooled Headroom | Regime Ceiling | Oracle Worst Regime | Regime Headroom |
|---|---|---:|---:|---:|---:|---:|---:|
| Combined | µV | 2.280 | 1.82469 | **19.97%** | 2.620 | 2.07908 | **20.65%** |
| Slow | µV | 0.920 | 0.77596 | **15.66%** | 1.052 | 0.82393 | **21.68%** |
| Rebound | µV | 1.580 | 1.33599 | **15.44%** | 1.720 | 1.42022 | **17.43%** |
| Increment | µV/sample | 0.865 | 0.67146 | **22.37%** | 0.925 | 0.69539 | **24.82%** |
| Features | dimensionless | 0.158 | 0.13344 | **15.55%** | 0.169 | 0.14134 | **16.37%** |
| Seam | µV/sample | 0.795 | 0.61903 | **22.13%** | 0.852 | 0.64308 | **24.52%** |

All 12 continuous SLA margins fall cleanly within **`15.44% – 24.82%`** (minimum headroom `15.44% >= 15%`). Temporary verification image `bmebench-b-bme-206-neurips-brainpro-process-condition:verify` was removed and zero orphaned containers remain.
