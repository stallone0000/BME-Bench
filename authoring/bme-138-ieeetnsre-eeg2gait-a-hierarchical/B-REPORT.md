# Role B Blind Independent Verifier Report (Round 2)

- **Task ID**: `bme-138-ieeetnsre-eeg2gait-a-hierarchical`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 CPUs, 4096 MB container / 3072 MiB verifier RSS budget)
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/graph.py`, `environment/trajectory.py`, `environment/smoke.py`) and `PUBLIC-HANDOFF.md` were audited before inspecting `solution/` or prior test archives:

- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, symlinks, or bytecode across the entire `tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/` tree (verified via automated regex + filesystem scan).
- **Base Image & Permissions**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` and keeps the default root user required by Harbor.
- **Real-BME-Systems Authenticity**: The task embeds the real hierarchical spatio-temporal EEG sensor graph (`SensorGraph`: causal non-minimum-phase 10-tap `firstLayer`, depth-1 paracentral `GE1` and depth-2 longitudinal `GE2` with residual skip & `LayerNorm`, grouped `spatialLayer`) and the real time-frequency `Trajectory` loss (`encouraging_loss` over MSE + unnormalized full-DFT spectral L1). Both stages are coupled through the immutable verifier-owned `SensorGraph.encode` bridge.
- **Contract Clarity**: `CONTRACT.md` unambiguously specifies the coupled 3-DOF moving-cap forward equation, adjacent-electrode conductive sweat bridging, biphasic electrode-skin polarization transients & ribbon-tug bursts, multi-level & drifting impedance degradation, `±65.0 µV` ADC rail saturation, scalp-sector and 48-channel acquisition-bank dropouts, bilateral motor harmonics, gait atlas format, strict zero-lookahead causality tolerance (`1e-9`), all 8 hard 3rd-order biomechanical safety bounds, and all 78 pooled/per-tier quantitative ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The hidden verifier was built from scratch in `tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical/tests/` with independent geometry, dipole leadfield/gradient synthesis, nuisance spatial maps, biomechanical gait atlas, and RNG seed namespace (`BASE_SEED = 202612301`):

| File | SHA-256 | Role |
|---|---|---|
| `tests/test.sh` | `3390bcba938ba2b9ed3d795832f40884fa8901adf3dc711928817e2ca0f7d736` | Harbor 0.28.0 entrypoint (`trap cleanup EXIT`, crash-safe fallback writing `reward.txt` and `results.json`). |
| `tests/run_verifier.py` | `8808681ac9d5517d6ceae0aa58f657fa1fc0a7c6a83d89dd4f8d2686af522b4b` | Orchestrator running 7 hidden test families (110 total checks), overlapping isolated Stage 1 & Stage 2 workers across 2 CPUs. |
| `tests/worker.py` | `9c42283e77c56a5953b7303af30aab294748769d1ab1dac835cf6243ecbeeeac` | Persistent isolated subprocess per stage in clean temp dir (read-only NumPy inputs, graph parameter immutability snapshot, peak RSS tracking). |
| `tests/hidden_sim.py` | `7523ef78ed1eb1976602caf44c20132803d4850f4654a41d9997fcb82a219608` | Physics-faithful 12-regime × 4-bout (48 bouts, `N=1100`) generator + edge-length bouts + independent continuation generator for causality audits. |
| `tests/ref_graph.py` | `53e81ce822d3b329aef4580d094aa1b6d375943790bcd34783a7430aa91cdb90` | Immutable reference `SensorGraph` for code-integrity comparison and inter-stage `encode` execution. |
| `tests/ref_trajectory.py` | `7262a360d9e1ebc57d632de1234bf06f648994250a003b3ed88c551d657c5c76` | Immutable reference `Trajectory` for code-integrity comparison and `L(a, Y) - L(Y, Y)` scoring. |

### 7 Hidden Verification Families (110 Mandatory Checks)

1. **`submission_integrity` (3 checks)**: Exact preservation of all text outside `# BEGIN EDIT` / `# END EDIT` markers in `graph.py` and `trajectory.py`, `>= 8`-space indentation inside edit blocks, clean isolated two-process worker startup.
2. **`edge_and_resource_bounds` (5 checks)**: Short/medium bouts (`N = 25, 64, 240`) with full safety validation, statelessness/determinism across varying `N` in persistent workers (`<= 1e-9`), and combined Stage 1 + Stage 2 peak RSS `<= 3072 MiB`.
3. **`strict_causality` (12 checks)**: Both same-length future perturbation AND prefix truncation (`<= 1e-9`) audited independently on Stage 1 (`SensorGraph.restore`) and Stage 2 (`Trajectory.decode`) across 6 adversarial regimes (`coupled_3dof_slips`, `adjacent_sweat_bridging`, `biphasic_pops_ribbon_tugs`, `bank_dropouts`, `rapid_gait_transitions`, `full_compound_stress`) at non-round cuts (`213, 347, 419, 521, 617, 731`).
4. **`biomechanical_safety` (12 checks)**: All 8 hard 3rd-order biomechanical & simulator safety bounds (`|z| <= 1.6`, `|d| <= 5.0 mm`, hip `[-22°, +48°]`, knee `[0.0°, +76.0°]` strict non-hyperextension, ankle `[-24°, +22°]`, `|v| <= 620 °/s`, `|acc| <= 9800 °/s²`, `|jerk| <= 240000 °/s³`) enforced at every sample of all 48 graded bouts.
5. **`single_mechanism_regimes` (48 checks)**: 8 single-mechanism regimes × 6 axes against single-mechanism tier ceilings.
6. **`paired_compound_regimes` (18 checks)**: 3 paired-compound regimes × 6 axes against paired-compound tier ceilings.
7. **`full_compound_and_pooled` (12 checks)**: Full compound-stress regime (6 axes) and equal-weighted 12-regime pooled averages (6 axes).

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`)

| Run | Harbor Reward | Exceptions | Checks Passed | Verifier Runtime | Peak Memory (Stage 1 + Stage 2) |
|---|---:|---:|---:|---:|---:|
| **`oracle`** | **`1.0`** | `0` | `110 / 110` | **`67.37 s`** (`4× = 269.5 s << 600 s`) | `507.6 + 498.1 = 1005.7 MiB` (`<= 3072 MiB`) |
| **`nop`** | **`0.0`** | `0` | `32 / 110` | `~7.5 s` | `982.1 MiB` |

### Oracle Pooled & Per-Regime Headroom Table (All 78 Continuous SLAs `>= 18.6%`)

| Axis / Regime | Tier | Displacement (`mm`) | Motor Field (`µV`) | Angle (`°`) | Velocity (`°/s`) | Waveform | Worst 1 s (`°`) | Min Headroom |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Pooled (12 regimes)** | **Ceiling** | **0.435** | **0.148** | **0.492** | **15.40** | **6.12** | **1.14** | — |
| **Pooled Oracle** | **Oracle** | **0.3541** | **0.0990** | **0.3187** | **10.32** | **4.13** | **0.756** | **18.6% (`disp`)** |
| `nominal_sway` | single | 0.267 | 0.074 | 0.254 | 8.83 | 3.48 | 0.512 | 42.5% (`disp`) |
| `coupled_3dof_slips` | single | 0.362 | 0.085 | 0.285 | 9.59 | 3.79 | 0.660 | 22.2% (`disp`) |
| `adjacent_sweat_bridging` | single | 0.294 | 0.088 | 0.316 | 10.48 | 4.03 | 0.620 | 36.7% (`disp`) |
| `biphasic_pops_ribbon_tugs` | single | 0.338 | 0.096 | 0.311 | 9.59 | 3.91 | 0.644 | 27.4% (`disp`) |
| `impedance_degradation` | single | 0.356 | 0.089 | 0.303 | 9.82 | 4.00 | 0.590 | 23.5% (`disp`) |
| `rapid_gait_transitions` | single | 0.276 | 0.111 | 0.354 | 12.36 | 4.70 | 1.106 | 19.8% (`w1s`) |
| `sector_dropouts_twist` | single | 0.355 | 0.082 | 0.279 | 9.20 | 3.65 | 0.500 | 23.7% (`disp`) |
| `bank_dropouts` | single | 0.307 | 0.080 | 0.255 | 8.50 | 3.52 | 0.511 | 33.9% (`disp`) |
| `pair_slips_bridging` | paired | 0.393 | 0.089 | 0.290 | 9.22 | 3.79 | 0.577 | 24.2% (`disp`) |
| `pair_pops_clipping` | paired | 0.399 | 0.094 | 0.325 | 10.36 | 4.14 | 0.679 | 22.9% (`disp`) |
| `pair_bank_stumble_impedance` | paired | 0.401 | 0.139 | 0.398 | 12.53 | 5.10 | 1.331 | 18.8% (`w1s`) |
| `full_compound_stress` | full | 0.502 | 0.160 | 0.452 | 13.41 | 5.44 | 1.342 | 23.3% (`disp`) |

Binding axes across pooled and stressed regimes sit squarely in the `18.6%–24.2%` headroom sweet spot.

---

## 4. Discrimination Control Matrix (8 Independent Wrong Controls — All 8 Fail `0.0`)

All controls are stored privately under `authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical/b-controls/r2/` and were evaluated against the exact frozen `tests/` directory in `docker run --rm --cpus=2 --memory=4g`:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled `d` / `mf` / `ang` / `w1s` |
|---|---|---:|---:|---|---|
| `c1_nop` | Untouched starter workspace | `0.0` | `32 / 110` | `single`, `paired`, `full+pooled` | `1.088 / 2.526 / 8.923 / 13.159` |
| `c2_standalone_bypass` | Modifies fixed `SensorGraph.forward` outside edit block | `0.0` | `1 / 2` | `submission_integrity` | N/A (rejected pre-run) |
| `c3_noncausal_lookahead` | Whole-bout lookahead smoothing in Stage 1 & Stage 2 | `0.0` | `20 / 110` | `strict_causality`, `single`, `paired`, `full+pooled` | `1.088 / 0.829 / 8.923 / 13.159` |
| `c4_decoupled_static` | Causal Huber OLS (`d=0`) + static naive Stage 2 | `0.0` | `17 / 110` | `edge`, `safety`, `single`, `paired`, `full+pooled` | `1.088 / 0.936 / 17.211 / 23.427` |
| **`c5_r1_winner`** | **Archived Round 1 `gpt-6.2-sol medium` winning strategy** | **`0.0`** | **`31 / 110`** | `edge`, `safety`, `single`, `paired`, `full+pooled` | `0.649 / 0.246 / 5.203 / 9.358` |
| **`c6_strong_2dof_clean_s2`** | **Bug-free causal safety-clean 2-DOF EKF + Huber IRLS + rail mask + oracle Stage 2** | **`0.0`** | **`99 / 110`** | `single` (3), `paired` (4), `full+pooled` (4) | `0.461 / 0.143 / 0.432 / 1.086` |
| **`c7_strong_3dof_no_fault_kfs`** | **Bug-free causal safety-clean 3-DOF EKF + Huber IRLS + rail mask (no bridge/pop/gain KFs or slip GLRT) + oracle Stage 2** | **`0.0`** | **`104 / 110`** | `paired` (4), `full+pooled` (2) | `0.412 / 0.129 / 0.387 / 0.988` |
| **`c8_oracle_s1_myopic_s2`** | **Oracle Stage 1 + myopic zero-lag Stage 2 (ignoring non-minimum-phase lag)** | **`0.0`** | **`43 / 110`** | `edge`, `safety`, `single`, `paired`, `full+pooled` | `0.354 / 0.099 / 15.316 / 22.195` |

Key discrimination takeaways:
- The archived Round 1 winning strategy (`c5_r1_winner`) fails 79/110 checks (violating non-hyperextension knee `>= 0°`, velocity/acc/jerk bounds, and all 6 pooled error axes under the Round 2 coupled 3-DOF + non-minimum-phase physics).
- Even a bug-free, 100% causal, 100% safety-clean 2-DOF EKF + Huber IRLS Stage 1 paired with the **oracle Stage 2** (`c6_strong_2dof_clean_s2`) fails 11 checks across all 3 quantitative families (`coupled_3dof_slips`, `adjacent_sweat_bridging`, `sector_dropouts_twist`, `pair_slips_bridging`, `pair_bank_stumble_impedance`, `full_compound_stress`, and `pooled__displacement`).
- Even adding 3-DOF yaw tracking (`c7_strong_3dof_no_fault_kfs`) paired with the **oracle Stage 2** still fails 6 checks across 2 distinct hidden families (`pair_slips_bridging`, `pair_bank_stumble_impedance`, and `full_compound_stress`), proving genuine coupled fault-state estimation (sweat bridging, biphasic pops, continuous impedance gain, and slip detection) is required alongside non-minimum-phase causal Stage 2 inversion (`c8_oracle_s1_myopic_s2` fails 67/110).

---

## 5. Docker Hygiene Confirmation

The temporary verification image `bmebench-b-bme-138-ieeetnsre-eeg2gait-a-hierarchical:verify` was removed via `docker rmi -f` after completing all controls, and every manual `docker run` used `--rm`.
