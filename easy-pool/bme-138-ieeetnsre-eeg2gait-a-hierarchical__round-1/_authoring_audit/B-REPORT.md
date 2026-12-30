# Role B Blind Independent Verifier Report — `bme-138-ieeetnsre-eeg2gait-a-hierarchical` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit
Before designing or freezing the hidden verifier, only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were inspected; `solution/` and Role A's existing `tests/` (backed up unread to `a-r1-tests-backup/`) were not read.

- **Day-1 Anonymity & Provenance**: All 7 public files matched `PUBLIC-HANDOFF.md` SHA-256 hashes identically. Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, symlinks, or bytecode exist in `instruction.md`, `task.toml`, `environment/**`, or the new `tests/**`.
- **Container Packaging**: `environment/Dockerfile` uses the authorized `bmebench-base-neuro-signal:arm64` base image, retains default root user, sets single-threaded BLAS/OMP variables, and runs CPU-only (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
- **Real-BME-Systems Authenticity**: Verified authentic neuroengineering task operating directly on the upstream PyTorch hierarchical graph convolutional network (`SensorGraph` with causal 10-tap minimum-phase `firstLayer`, two-branch anisotropic/paracentral `GE1`/`GE2` GCNs with ReLU nonlinearities, and grouped `spatialLayer` readout) and combined time-frequency encouraging loss (`Trajectory`).
- **Contract Clarity**: `CONTRACT.md` specifies exact forward-model equations, electrode-skin contact fault ranges, strict zero-lookahead causality rules, scoring formulas, and inclusive hard biomechanical safety bounds with zero contradictions or hidden traps.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/tests/`)
No separate `tests/Dockerfile` is used; Harbor 0.28.0 mounts `tests/` to `/tests/` inside the main container and runs `/tests/test.sh`.

| File | SHA-256 | Purpose |
|---|---|---|
| `tests/ref_graph.py` | `94699e90578c35cfe3e03712b95d79790f9142f5b1a4c44a7cf44e5d2caf86f6` | Immutable starter copy for fixed-code integrity check & verifier-side `SensorGraph.encode` |
| `tests/ref_trajectory.py` | `7262a360d9e1ebc57d632de1234bf06f648994250a003b3ed88c551d657c5c76` | Immutable starter copy for fixed-code integrity check & `Trajectory` waveform loss |
| `tests/simulator.py` | `d1cfe36c5990e23c97cec181b1128e739dfd3f937552c813660eaf6eb9805d04` | Independent 12-regime × 4-bout (`N = 1100`) physics simulator, causality-pair, boundary-length, and Stage-2 probe generators |
| `tests/stage_worker.py` | `2c8cd1d08ae6de06a25184ea6d97669a21e390c6dae9336ddf69052762d214eb` | Isolated persistent subprocess worker enforcing read-only arrays, graph parameter immutability, zero CWD writes, and RSS (`VmHWM`) measurement |
| `tests/run_verifier.py` | `d0442b6284c90a8ca6144878512eeb7781b8d581e09351b3029857b7963cd886` | Orchestrates all 8 hidden families (108 mandatory checks) and emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt` |
| `tests/test.sh` | `d2543c5c6e3dbd01236350cb964500b758c8c79d061f5ba48debe94ef13b9621` | Entrypoint (`chmod +x`) with `trap cleanup EXIT`, single-thread env vars, and fail-safe `0.0` reporting on crash |

### Hidden Families (8 Families, 108 Mandatory Cases)
1. **`F1_integrity_and_antibypass` (6 cases)**: Byte-identical fixed code outside `# BEGIN EDIT`/`# END EDIT` and `>= 8`-space body indent for both modules; isolated Stage 1 & Stage 2 subprocess startup; multi-bout statelessness/determinism (`N=120 -> N=173 -> N=120`, `tol <= 1e-12`); independent Stage-2 nonlinear `SensorGraph` inversion probe on clean tokens from a novel calibration (`ang_mae <= 0.15°`, `vel_rms <= 8.0 °/s`); combined worker peak RSS `<= 3072 MiB`.
2. **`F2_strict_causality` (12 cases)**: Both same-length future perturbation and prefix truncation (`tol <= 1e-9`) on BOTH Stage 1 and Stage 2 across 4 adversarial regimes & cut points (`R02@37`, `R06@260`, `R07@540`, `R12@810`), plus boundary lengths `N ∈ {1, 5, 15, 64}` with missing-channel NaNs.
3. **`F3_biomechanical_safety` (12 cases)**: Every sample across all 48 bouts (`52,800` frames) verified against `|z| <= 1.6`, `|d| <= 5.0 mm`, hip `[-28, 54]°`, knee `[-6, 82]°`, ankle `[-30, 24]°`, `|v| <= 720 °/s`, `|acc| <= 12500 °/s²`.
4. **`F4_nominal_and_kinematic_dynamics` (12 cases)**: Per-regime ceilings on `R01_nominal_sway` and `R07_rapid_gait_transitions` (acceleration/braking ramps & unilateral stumbles).
5. **`F5_cap_displacement_and_slips` (12 cases)**: Per-regime ceilings on `R02_abrupt_cap_slips` and `R08_slip_plus_polarization` (coupled slip vs. single-channel pop disambiguation).
6. **`F6_contact_faults_and_artifacts` (18 cases)**: Per-regime ceilings on `R03_polarization_pops`, `R04_high_impedance`, and `R11_heavy_nuis_and_hetero`.
7. **`F7_wireless_dropouts` (24 cases)**: Per-regime ceilings on `R05_scalp_sector_dropouts`, `R06_bank_dropouts` (48/59 missing), `R09_impedance_plus_sector`, and `R10_bank_plus_stumble`.
8. **`F8_compound_stress_and_pooled` (12 cases)**: Per-regime ceilings on `R12_full_compound_stress` plus all 6 pooled ceilings across all 12 regimes.

## 3. Independent Wrong-Control Discrimination Matrix
All 7 independent wrong controls (stored privately under `authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical/b-controls/r1/`) were executed against the frozen verifier inside `bmebench-base-neuro-signal:arm64` and **all 7 failed with `reward = 0.0`**:

| Control | Description | Reward | Cases Passed | Failed Families | Pooled `disp` (<=0.256) | Pooled `field` (<=0.102) | Pooled `ang` (<=0.301) | Pooled `vel` (<=12.15) | Pooled `wf` (<=4.67) | Pooled `w1s` (<=0.685) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_nop` | Untouched starter workspace | `0.0` | `29 / 108` | 6 / 8 | `1.046` | `2.065` | `9.075` | `90.71` | `97.81` | `12.494` |
| `c2_standalone_linear_bypass` | Causal EKF Stage 1 + linear `firstLayer` Stage 2 ignoring `GE1`/`GE2` | `0.0` | `45 / 108` | 8 / 8 | `0.389` | `0.259` | `0.796` | `20.93` | `11.37` | `3.081` |
| `c2b_tamper_fixed_code` | Alters `SensorGraph.forward` outside edit markers | `0.0` | `1 / 2` | 1 (aborted) | N/A | N/A | N/A | N/A | N/A | N/A |
| `c3_decoupled_static` | `d=0`, ignores pops/impedance/dynamics, WLS + exact causal Stage 2 | `0.0` | `15 / 108` | 7 / 8 | `1.046` | `0.904` | `1.806` | `191.75` | `40.53` | `6.413` |
| `c4_strong_competent_baseline` | Causal 3-iter Huber-IRLS + alternating `(z,b,d)` + EWMA + exact causal Stage 2 | `0.0` | `22 / 108` | 7 / 8 | `0.587` | `0.613` | `1.277` | `74.75` | `20.51` | `4.299` |
| `c5_strong_ekf_baseline` | Causal 8-D manifold EKF + Huber weighting + exact causal Stage 2 (no slip reset / gain / pop model) | `0.0` | `62 / 108` | 6 / 8 | `0.389` | `0.259` | `0.716` | `19.68` | `10.70` | `2.944` |
| `c6_r0_noncausal_banded` | Round 0 winning non-causal bidirectional smoothing archetype (`uniform_filter1d`) | `0.0` | `16 / 108` | 7 / 8 | `0.968` | `0.822` | `1.672` | `70.05` | `29.74` | `6.259` |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `108 / 108` passed, `0` Harbor exceptions, verifier runtime **`35.82 s`** (total Harbor job `51 s`; `verifier.timeout_sec = 600.0 s` = `16.7×` verify time), peak RSS `492.4 + 499.5 = 991.8 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `29 / 108` passed (`79` failed), `0` Harbor exceptions, verifier runtime **`4.70 s`** (total Harbor job `20 s`).

### Oracle Headroom Table (All Continuous SLAs `>= 20.1%` Fair Headroom)

| Error Axis | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Worst-Regime Oracle | Regime Ceiling | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Displacement (`mm`) | `0.2032` | `0.2560` | **`20.6%`** | `0.2538` (`R12`) | `0.3620` | **`29.9%`** |
| Motor field (`µV`) | `0.0779` | `0.1020` | **`23.6%`** | `0.0919` (`R12`) | `0.1150` | **`20.1%`** |
| Angle MAE (`°`) | `0.2304` | `0.3010` | **`23.5%`** | `0.2653` (`R12`) | `0.3430` | **`22.6%`** |
| Angular velocity (`°/s`) | `7.6789` | `12.1500` | **`36.8%`** | `8.5476` (`R12`) | `13.8000` | **`38.1%`** |
| Combined waveform (`ΔL`) | `3.3442` | `4.6700` | **`28.4%`** | `3.6626` (`R12`) | `5.1100` | **`28.3%`** |
| Worst 1.0 s angle (`°`) | `0.4894` | `0.6850` | **`28.6%`** | `0.6298` (`R06`) | `0.9450` | **`33.4%`** |

### Oracle Hard Safety Margins (All 48 × 1100 Samples)
- `max|z| = 1.342 <= 1.6`, `max|d| = 4.250 <= 5.0 mm`, hip `[-10.10°, +39.16°] ⊂ [-28°, +54°]`, knee `[+1.27°, +64.61°] ⊂ [-6°, +82°]`, ankle `[-11.88°, +15.22°] ⊂ [-30°, +24°]`, `max|v| = 610.0 <= 720.0 °/s`, `max|acc| = 10400.0 <= 12500.0 °/s²`.

## 5. Verdict
All independent pre-checks, strict causality audits, anti-bypass checks, biomechanical safety bounds, 7 wrong-control discrimination runs (including two strong causal baselines and the Round 0 winning non-causal strategy), and native Harbor 0.28.0 `oracle = 1.0` / `nop = 0.0` baselines passed cleanly with zero Docker/image leftovers. Status: **`ready_for_c`**.
