# Role B Blind Independent Verifier Report (`bme-312-ieeetmi-patient-adaptive-echocardi`)

## 1. Pre-Check & Strict Blind Independence Audit
- **Blind design**: The complete hidden verifier (`tests/test.sh`, `tests/run_verifier.py`, `tests/phantoms.py`) was designed, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/` or any private Role A artifacts.
- **Day-1 anonymity & provenance**: Verified exact SHA-256 parity of all 10 agent-visible files against `PUBLIC-HANDOFF.md`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, mirrors, symlinks, or archives in `instruction.md`, `task.toml`, `environment/`, or `tests/`.
- **Real-BME-systems authenticity**: Confirmed authentic closed-loop active focused-transmit ultrasound architecture (`agent.Scanner`, `agent.recover`, `agent.hard_projection`, `buffer.FrameBuffer`, `entropy.pixelwise_entropy`), authorized base image `bmebench-base-imaging-gpu:arm64`, root user preserved, CPU-only deterministic evaluation declared consistently across `instruction.md`, `CONTRACT.md`, and `task.toml`.
- **Contract clarity**: `CONTRACT.md` specifies unambiguous geometry (`96×96` polar grid, depth `150 mm`, angle `[-45°, +45°]`), timing (`t=0` calibration + `18` sparse frames at `25 ms`), interface signatures, exact data-consistency and history invariants, spacing constraint (`max_dist <= 7`), all 6 losses with exact pooling and edge rules, and inclusive float64 ceilings.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-312-ieeetmi-patient-adaptive-echocardi/tests/`)
- **Entry point**: `tests/test.sh` (executable, `trap cleanup EXIT`, 2-thread BLAS/OMP/Torch caps, 540s inner safety timeout inside 600s Harbor verifier timeout, guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- **Verification families (16 families, 141 total checks on valid executions)**:
  1. `workspace_integrity` (8 checks): Exact SHA-256 verification of fixed files (`CONTRACT.md`, `agent.py`, `buffer.py`, `entropy.py`, `smoke.py`), existence of `perception.py` and `selection.py`, and pre/post-import anti-monkey-patching identity checks on `agent.recover`, `agent.pixelwise_entropy`, `agent.hard_projection`, and `agent.FrameBuffer`.
  2. `contract_invariants` (6 checks): Dedicated adversarial edge cases (`edge_all_zeros`, `edge_all_ones`, `edge_static_phantom`, `edge_zero_and_saturated_bands`), cross-case state & determinism audit (`determinism_and_no_cross_case_state`: A -> B -> A bitwise equality), and strict zero-lookahead prefix test (`causality_zero_lookahead`: diverging after `t=9` yields bitwise-identical outputs on `t=1..9`). Every call on every step `t=1..18` (including `t=18`) additionally enforces read-only inputs, float64 `(4, 96, 96, 3)` finite `[0, 1]` posterior samples, exact temporal history alignment, exact measurement fidelity including exact zeros, and `max_dist <= 7` spacing over 12 unique columns.
  3. **12 Hidden Clinical/Physical Regimes × 4 independent cines = 48 cines** (`12 × 10 = 120` checks: 4 per-cine invariant audits + 6 per-regime SLA checks per regime):
     - `R01_baseline_sinus`: Normal apical 4-chamber contraction with bright myocardial shell, dark LV/LA/RV/RA cavities, moving mitral/tricuspid leaflets, and beamformed material-coordinate speckle.
     - `R02_rapid_tachycardia`: High-frequency cardiac contraction (~1.30 cycles / 450 ms).
     - `R03_large_excursion`: Large hyperdynamic radial & longitudinal wall excursion (`~5.4` samples radial, `~4.0` longitudinal).
     - `R04_probe_lateral_drift`: Unsteady probe lateral sway (`±4.5` cols) + axial shift superposed on contraction.
     - `R05_regional_dyskinesia`: Asymmetric localized wall-motion abnormality + elevated non-rigid spatial deformation.
     - `R06_brisk_leaflets`: Prominent rapidly swinging mitral/tricuspid leaflets (local non-diffeomorphic structure changes).
     - `R07_acoustic_shadow`: Drifting angular acoustic shadow wedge + depth attenuation.
     - `R08_gain_tgc_drift`: Global + depth-dependent gain/TGC drift (`±16%`).
     - `R09_speckle_decorrelation`: Elevated material-coordinate AR(1) speckle decorrelation + additive fluctuations.
     - `R10_eccentric_window`: Eccentrically shifted off-center apical heart (`+14°` LV center) + lateral drift.
     - `R11_arrhythmic_biphasic`: Non-sinusoidal biphasic/arrhythmic contraction with mid-cycle rebound.
     - `R12_coupled_stress`: Compound stress combining eccentric mirror-side anatomy, probe drift, dyskinesia, acoustic shadow, gain drift, brisk leaflets, and elevated speckle decorrelation.
  4. `pooled_48_cine_sla` (6 checks): Exact `CONTRACT.md` pooled evaluation across all 48 cines on all 6 losses.
  5. `resource_budget` (1 check): Peak RSS `<= 3072 MiB` (3 GiB).

## 3. Discrimination Controls Matrix (`authoring/.../b-controls/`)
All 6 independent wrong controls were evaluated against the frozen verifier inside Docker (`--rm --cpus=2`, 2 BLAS/OMP/Torch threads) and **all 6 failed with `reward = 0.0`**:

| Control | Description | Pass / Total | Fail | Pooled Failing Axes | Reward | Time (s) |
|---|---|---:|---:|---|---:|---:|
| `c1_nop` | Untouched starter workspace (`NotImplementedError`) | 9 / 140 | 131 | Runtime failure on all cines | **0.0** | 2.81 |
| `c2_standalone_bypass` | Monkey-patches `agent.pixelwise_entropy` + static shortcut | 8 / 9 | 1 | Caught immediately by anti-bypass hook | **0.0** | 0.00 |
| `c3_static_decoupled` | Contract-valid 1D linear interp + static cal + uniform grid + collapsed particles | 76 / 141 | 65 | `image`, `detail`, `local_bias`, `missed_detail`, `interval` (5/6) | **0.0** | 5.21 |
| `c4_strong_competent_baseline` | 2D coarse-to-fine translation + gain/bias + residual interp + calibrated particles + exact DP adaptive selector | 92 / 141 | 49 | `image` (`-31.3%`), `detail` (`-21.1%`), `motion` (`-41.6%`), `local_bias` (`-55.6%`), `interval` (`-29.2%`) (5/6) | **0.0** | 29.94 |
| `c4b_affine_baseline` | 6-DOF global affine registration + gain/bias + smooth residual + calibrated particles + exact DP adaptive selector | 115 / 141 | 26 | `image` (`-16.7%`), `detail` (`-6.7%`), `motion` (`-21.8%`), `local_bias` (`-38.3%`), `interval` (`-16.1%`) (5/6) | **0.0** | 23.32 |
| `c5_decoupled_selector_ablation` | Multi-scale non-rigid perception + static uniform transmit grid | 95 / 141 | 46 | `image` (`-32.5%`), `detail` (`-15.2%`), `local_bias` (`-64.8%`), `missed_detail` (`-32.5%`), `interval` (`-21.1%`) (5/6) | **0.0** | 63.00 |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `141 / 141` passed, `0` exceptions, verifier elapsed `63.241 s` (`9.5×` below `600 s` `verifier.timeout_sec`), peak RSS `491.89 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `9 / 140` passed, `0` exceptions, verifier elapsed `0.723 s`, peak RSS `141.07 MiB`.

### Oracle vs. Strong Baseline vs. Contract Ceilings (Pooled & Worst Regime)

| Metric | Oracle (Pooled) | Strong Affine `c4b` (Pooled) | Pooled Ceiling | Oracle Pooled Headroom | Oracle Worst Regime | Worst Regime Name | Regime Ceiling | Oracle Regime Headroom |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Image | `0.016383` | `0.02859` (FAIL) | `0.0245` | **+33.13%** | `0.020960` | `R09_speckle_decorrelation` | `0.0292` | **+28.22%** |
| Detail | `0.008904` | `0.01589` (FAIL) | `0.0149` | **+40.24%** | `0.011084` | `R09_speckle_decorrelation` | `0.0180` | **+38.42%** |
| Motion | `0.013669` | `0.02571` (FAIL) | `0.0211` | **+35.22%** | `0.016504` | `R09_speckle_decorrelation` | `0.0250` | **+33.98%** |
| Local bias | `0.010977` | `0.01964` (FAIL) | `0.0142` | **+22.70%** | `0.014310` | `R09_speckle_decorrelation` | `0.0181` | **+20.94%** |
| Missed detail | `0.370353` | `0.37444` (PASS) | `0.460` | **+19.49%** | `0.381856` | `R07_acoustic_shadow` | `0.482` | **+20.78%** |
| Interval | `0.058071` | `0.09755` (FAIL) | `0.084` | **+30.87%** | `0.078214` | `R09_speckle_decorrelation` | `0.108` | **+27.58%** |

### Oracle Per-Regime Breakdown (12 Regimes × 4 Cines)

| Regime | Image (`<=0.0292`) | Detail (`<=0.0180`) | Motion (`<=0.0250`) | Local bias (`<=0.0181`) | Missed detail (`<=0.482`) | Interval (`<=0.108`) |
|---|---:|---:|---:|---:|---:|---:|
| `R01_baseline_sinus` | 0.01507 | 0.00809 | 0.01273 | 0.01009 | 0.37377 | 0.05344 |
| `R02_rapid_tachycardia` | 0.01557 | 0.00848 | 0.01300 | 0.01057 | 0.35697 | 0.05600 |
| `R03_large_excursion` | 0.01513 | 0.00844 | 0.01303 | 0.00990 | 0.36585 | 0.05364 |
| `R04_probe_lateral_drift` | 0.01555 | 0.00819 | 0.01332 | 0.01023 | 0.35746 | 0.05468 |
| `R05_regional_dyskinesia` | 0.01516 | 0.00827 | 0.01218 | 0.01016 | 0.37520 | 0.05403 |
| `R06_brisk_leaflets` | 0.01843 | 0.00996 | 0.01602 | 0.01241 | 0.37915 | 0.06149 |
| `R07_acoustic_shadow` | 0.01543 | 0.00849 | 0.01254 | 0.01022 | 0.38186 | 0.05574 |
| `R08_gain_tgc_drift` | 0.01613 | 0.00863 | 0.01312 | 0.01095 | 0.37295 | 0.05721 |
| `R09_speckle_decorrelation` | 0.02096 | 0.01108 | 0.01650 | 0.01431 | 0.37542 | 0.07821 |
| `R10_eccentric_window` | 0.01512 | 0.00841 | 0.01260 | 0.01003 | 0.36971 | 0.05411 |
| `R11_arrhythmic_biphasic` | 0.01456 | 0.00803 | 0.01213 | 0.00958 | 0.35686 | 0.05308 |
| `R12_coupled_stress` | 0.01824 | 0.01017 | 0.01585 | 0.01228 | 0.37905 | 0.06521 |

## 5. Hygiene & Readiness Verdict
- Manual Docker tag `bmebench-b-bme-312-ieeetmi-patient-adaptive-echocardi:verify` removed; zero orphaned containers.
- Zero temporary/control files placed inside `tasks/bme-312-ieeetmi-patient-adaptive-echocardi/`.
- All acceptance gates satisfied: **READY FOR ROLE C**.
