# Role B Independent Verifier & Discrimination Report

- **Task ID**: `bme-174-medicalimage-harnessing-12-lead-ec`
- **Theme / Stack**: `T06_CPS` / `physics-robotics` (`bmebench-base-physics-robotics:arm64`, CPU-only, 2 vCPU, 4 GiB RAM)
- **Role B Status**: `ready_for_c`

---

## 1. Pre-Check Audit (Blind Agent-Visible Inspection)

Before inspecting `solution/`, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were verified:

- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All 9 SHA-256 digests matched `PUBLIC-HANDOFF.md` verbatim.
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, sets single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), and preserves the default `root` user required by Harbor.
- **Real-BME-Systems Authenticity**: Confirmed authentic upstream tetrahedral cardiac electrophysiology and 12-lead pseudo-ECG volume-conductor code (`SimulationGeometry.precompute_spatial_smoothing_using_adjacentcies_orthotropic_fibres`, `ElectrophysiologyAPDmap.generate_node_apd`, `PseudoEcgTetFromVM.__calculate_pseudo_ecg_dxyz_dr`). The inverse task couples 3D orthotropic electrotonic diffusion (`S^k`), nonlinear transmembrane potential table interpolation, tetrahedral dipole projection, source-mixed AR(1) + offset + 3-sample burst disturbances, and shared-support 4-of-32 overlapping regional sparsity with held-out pacing/challenge extrapolation.
- **Contract Clarity**: `CONTRACT.md` is unambiguous across entry points, fixed prefixes, forward physics, statistical generative laws, replay tolerance (`1e-7`), and unrounded inclusive binary evaluation ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 copies `tasks/bme-174-medicalimage-harnessing-12-lead-ec/tests/` (`test.sh`, `verify.py`, `LICENSE`; no `tests/Dockerfile`) into `/tests/` inside `main` after agent exit and runs `/tests/test.sh`.

- **Fresh Isolated In-Process Verification**: `/tests/test.sh` creates `/logs/verifier`, uses `trap cleanup EXIT`, pins single-threaded BLAS, and invokes `/tests/verify.py` directly in memory on freshly generated deterministic hidden phantoms (`allow_internet = false`, zero reliance on pre-computed workspace files, zero custom seccomp/Landlock restrictions).
- **16 Hidden Verification Families (104 Total Checks, 600 Hidden Phantoms)**:
  - `F01_source_integrity_and_contract` (7 checks): Byte-identical SHA-256 on `pipeline.py` and `geometry_functions.py`; exact fixed-prefix byte SHA-256 before `def fit(` (`1556 B`) and `def predict(` (`2199 B`); both editable files modified from starter stubs; AST/static hygiene audit forbidding subprocesses, networking, `/tests` or `/logs` reads, and monkey-patching.
  - `F02_antibypass_and_upstream_execution` (6 checks): Read-only NumPy inputs (`writeable=False`); runtime call trace verifying `SimulationGeometry.__init__`, `ElectrophysiologyAPDmap.generate_node_apd`, `PseudoEcgTetFromVM.__init__`, `fit`, and `predict` all execute; determinism and inter-case statelessness (`A -> B -> A`, diff `<= 1e-12`); upstream operator perturbation probes scaling `ecg.dr` (`1.37x`), `ecg.dxyz` (`0.73x`), and replacing `ecg.geometry.S` with identity `I`, verifying `ecg.predict` tracks exact perturbed forward physics to `<= 2e-7`.
  - `F03_forward_physics_boundaries_and_invariants` (7 checks): Exact table boundary knots (`150 ms`, `450 ms`, mixed bounds), age clamping (`age < 0` and `age > 599`) + smoothing count schedule (`100..440 ms`, up to `18`), RL electrode perturbation invariance (`<= 1e-11`), tetrahedron vertex-orientation invariance (`<= 1e-11`), and calibration `scale` linearity (`<= 1e-10`), cross-checked against a literal element-by-element forward implementation.
  - `F04_R01` through `F15_R12` (12 hidden regimes × 6 checks = 72 checks; 50 independent phantoms per regime = **600 hidden phantoms**): Each phantom enforces read-only inputs, `float64` shapes, finiteness, physiological bounds (`150 <= D <= 400`, `0 <= R <= 100`, `D + R <= 450`), fresh independent forward replay (`max |Y - F| <= 1e-7`), and per-regime mean SLAs across all 5 axes.
  - `F16_pooled_sla_and_resource_budget` (12 checks): All 5 pooled 600-phantom arithmetic means, all 5 worst-regime arithmetic means, peak RSS `< 3072 MiB`, and zero persistent files created in `/workspace`.

### 12 Hidden Clinical/Physical Regimes (50 Phantoms Each)

| Family | Regime | Mesh `(N, E)` | Key Physical / Acquisition Stress |
|---|---|---|---|
| `F04` | `R01_nominal_wall` | `(216, 720)` | Standard curved LV wall, `±60°` helix, `rho=0.64`, `p=0.06`, `cond(mix)=2.2` |
| `F05` | `R02_high_ar_drift` | `(240, 810)` | Strong AR(1) temporal correlation `rho=0.86`, thicker wall (`12.5 mm`) |
| `F06` | `R03_severe_bursts` | `(240, 840)` | Maximum burst rate `p=0.12` (~32% burst-corrupted samples), flipped tets |
| `F07` | `R04_illcond_mix` | `(243, 768)` | Strong pickup cross-talk `cond(mix)=5.2`, permuted zero-challenge beat order |
| `F08` | `R05_low_challenge_extrap` | `(240, 756)` | Low recorded challenge levels `[0, 0, 0.34, 0.46, 1.0]`, dual breakthroughs |
| `F09` | `R06_strong_anisotropy` | `(252, 792)` | Max nodes `N=252`, `speed=(0.88,0.33,0.22)`, `±72°` helix, `ghost=2.3`, permuted zeros |
| `F10` | `R07_gentle_repol` | `(240, 810)` | Slower phase-3 repolarization (`tau=9.0`), `13 mm` wall, 2x source heteroscedasticity |
| `F11` | `R08_shifted_torso` | `(216, 720)` | Rotated cardiac axis + shifted/scaled precordial leads, permuted zeros, `p=0.09` |
| `F12` | `R09_dual_breakthrough` | `(240, 810)` | Endo+epi+midwall dual breakthroughs vs novel focal held-out beat, flipped tets |
| `F13` | `R10_heteroscedastic_beats` | `(240, 840)` | Strong beat+source heteroscedasticity, inverted apico-basal template gradient |
| `F14` | `R11_combined_ar_burst_mix` | `(243, 768)` | Triple stress: `rho=0.82`, `p=0.11`, `cond(mix)=4.2` |
| `F15` | `R12_reversed_helix_low_burst` | `(252, 792)` | Reversed helix (`-55°` to `+55°`), permuted zeros `[0.50, 0, 0, 0.42, 1.0]`, `p=0.05` |

*Note on blind calibration refinement*: After freezing the initial blind verifier and running Harbor `oracle`, 8/12 regimes passed immediately with 19%–38% headroom while `pacing="dual"` had an unintended verifier-side transmural blind-spot (all 4 observed breakthroughs on `tm=0.0` endocardium) and `R07` used an unphysical `(6,6,6)` grid aspect ratio. Updating `pacing="dual"` to span endo+epi+midwall breakthroughs, `R07` to `(4,6,10)`, and `R11` to `pacing="standard"` resolved the verifier defect; all 5 wrong controls and both Harbor baselines were re-executed end-to-end against the final frozen verifier.

---

## 3. Discrimination Matrix (5 Independent Wrong Controls vs Harbor Oracle)

All 5 wrong controls were built privately in `authoring/.../b-controls/` and executed inside isolated `--rm` Docker containers (`--cpus=2 --memory=4g`) against the exact final frozen `/tests/test.sh`:

| Candidate / Control | Reward | Checks Passed | Failed Families | Pooled `D` (≤0.247) | Pooled `R` (≤0.667) | Pooled `edge` (≤0.520) | Pooled `rec` (≤3.10) | Pooled `ho` (≤7.84) | Verify Time | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **104/104** | **0** | **0.1852** | **0.4775** | **0.3453** | **2.472** | **6.111** | **94.4 s** | **83.4 MiB** |
| **Harbor `nop`** | **0.0** | 5/7 | 1 (`F01`) | N/A | N/A | N/A | N/A | N/A | 0.01 s | 60.5 MiB |
| `c1_nop` (starter workspace) | **0.0** | 5/7 | 1 (`F01`) | N/A | N/A | N/A | N/A | N/A | 0.002 s | 60.5 MiB |
| `c2_standalone_bypass` (recomputes raw dipole ignoring `ecg.dr`/`dxyz`/`S`) | **0.0** | 15/104 | 15 (`F02`–`F16`) | N/A (replay fail) | N/A | N/A | N/A | N/A | 25.2 s | 73.3 MiB |
| `c3_decoupled_naive` (lead-space Huber IRLS, ignores `mix` & `rho`) | **0.0** | 34/104 | 13 (`F04`–`F16`) | 6.331 | 8.782 | 9.055 | 76.94 | 129.23 | 57.2 s | 83.0 MiB |
| `c4_strong_competent_dense` (exact physics + `mix^{-1}` + AR(1) + offset profiling + Cauchy IRLS + LM on 37 cols) | **0.0** | 37/104 | 13 (`F04`–`F16`) | 1.208 | 2.595 | 2.484 | 4.446 | 20.22 | 146.8 s | 88.8 MiB |
| `c5_strong_competent_2step_sparse` (exact physics + `mix^{-1}` + AR(1) diff + Huber + 2-step greedy 4-of-32) | **0.0** | 34/104 | 13 (`F04`–`F16`) | 5.721 | 8.425 | 7.864 | 63.03 | 110.40 | 40.0 s | 100.2 MiB |

Both strong competent baselines (`c4` and `c5`) pass 100% of source, anti-bypass, forward physics, and replay checks yet fail **all 10 continuous SLA axes** (pooled and worst-regime) and **all 12 hidden regimes** by wide margins (`1.4x–14x` above ceilings).

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

- **Harbor `oracle`**: `reward.txt == 1.0`, `0` exceptions, `104/104` passed, `elapsed = 94.43 s` (`verifier.timeout_sec = 600.0 s` → **6.35×** timeout headroom, exceeding `>= 4×`), `peak_rss = 83.43 MiB` (`< 3072 MiB`), `max_replay_dev = 1.34e-14` (`<= 1e-7`).
- **Harbor `nop`**: `reward.txt == 0.0`, `0` exceptions, `5/7` passed (failed `F01` unmodified-stub checks).

| Evaluation Axis | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Regime Oracle (Binding Regime) | Worst Limit | Worst Headroom | Strong Baseline (`c4`) Pooled |
|---|---:|---:|---:|---|---:|---:|---:|
| Resting duration `D` (ms) | `0.1852` | `0.247` | `+25.04%` | `0.2764` (`R03_severe_bursts`) | `0.362` | `+23.66%` | `1.2075` (FAIL) |
| Prolongation `R` (ms) | `0.4775` | `0.667` | `+28.41%` | `0.5744` (`R10_heteroscedastic_beats`) | `0.935` | `+38.57%` | `2.5949` (FAIL) |
| Edge spatial diffs `e` (ms) | `0.3453` | `0.520` | `+33.60%` | `0.4594` (`R08_shifted_torso`) | `0.724` | `+36.55%` | `2.4839` (FAIL) |
| Recorded signal `F[0..3]` (mU) | `2.4721` | `3.10` | `+20.25%` | `3.1264` (`R02_high_ar_drift`) | `3.99` | `+21.64%` | `4.4461` (FAIL) |
| Held-out signal `F[4]` (mU) | `6.1109` | `7.84` | `+22.05%` | `7.7639` (`R05_low_challenge_extrap`) | `9.92` | `+21.74%` | `20.2226` (FAIL) |

Every binding continuous axis sits cleanly in the **20.25%–23.66%** fair oracle headroom sweet spot, and five distinct hidden regimes bind the five distinct worst-regime axes. Temporary manual Docker image `bmebench-b-bme-174-medicalimage-harnessing-12-lead-ec:verify` has been removed.
