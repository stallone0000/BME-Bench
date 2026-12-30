# Role B Independent Blind Verification Report — `bme-188-neurips-more-brain-routed-mixture` (Round 2)

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blindness**: Designed, calibrated, and froze `tasks/bme-188-neurips-more-brain-routed-mixture/tests/` (`test.sh`, `verify.py`, `phantoms.py`) using ONLY `instruction.md`, `task.toml`, `environment/**`, and `authoring/.../PUBLIC-HANDOFF.md`, without inspecting `solution/` prior to running native Harbor `oracle`.
- **SHA-256 Integrity**: All 9 public files matched `PUBLIC-HANDOFF.md` checksums identically.
- **Day-1 Anonymity & Zero Provenance Leaks**: Full grep across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks. (`base_encoders.py` retains only the standard MIT license header for the upstream `BrainNetwork` residual mixer utility.)
- **Container Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64` as default `root` and snapshots original sources into `/opt/frozen/`.
- **Real-BME-Systems Authenticity**: Verified authentic biophysical & MRI inverse-problem coupling directly inside the upstream visual fMRI MoE codebase (`BrainMoEMulti`, `ExpertRouter`, `DiffuseRouter`, `DiffuseTimeRouterAttn`, `DiffuseSpaceRouterCrossAttn`, `RidgeRegression`, `BrainNetwork`, `prf.create_prf_matrix`): pRF visual encoding, dual-timescale neurovascular history (run-resetting fast adaptation `Q` + cross-run slow vascular load `S` with terminal wash and rest attenuation), dual-path venous drainage (`h` + `delayed` with source vascular class and amplitude conservation), paired-plane SMS readout with latent navigator states `(u[s], a[s])`, AR(1) + low-rank physiological noise, nuisance regressors, motion censoring, unmarked intermittent slab faults, discrete eye-tracker origin shifts `O[r, b]`, and the frozen 4-level hierarchical MoE probe `condition`.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **`tests/test.sh`**: Harbor 0.28.0 main-container entrypoint (`chmod +x`), creates `/logs/verifier`, pins BLAS/OMP/Torch threads to 2, cleans temporary directories via `trap cleanup EXIT`, and guarantees valid `results.json` and `reward.txt` (`1.0` iff 46/46 checks pass, else `0.0`).
- **`tests/verify.py`**:
  - Loads reference frozen probe exclusively from `/opt/frozen/brain_moe_encoder.py`.
  - Runs candidate code in an isolated worker subprocess (`cwd=/workspace`, `PYTHONPATH=/workspace`) communicating over dedicated binary `os.pipe()` descriptors (immune to stray candidate `stdout`/`stderr`), enforcing read-only input arrays (`write=False`), exact per-phase timeouts (`30s` startup, `20s` probe metadata, `25s` smoke, `60s` component, `45s` per subject/replay, `600s` total), and combined verifier + worker peak RSS `<= 3072 MiB`.
  - Verifies AST equivalence of `brain_moe_encoder.py`, `routers.py`, `base_encoders.py`, and `prf.py` against `/opt/frozen/*.py` excluding only the three contract method bodies (`BrainMoEMulti.calibrate`, `BrainMoEMulti.recover`, `ExpertRouter.subject_maps`), original `/workspace/*.py` module paths, and frozen probe eval-mode & parameter/buffer immutability before and after all calls.
  - Verifies shape-only smoke fixture (`V=6, J=R=B=K=F=P=L=1, G=2, E=N=4, T=11`), component isolation (`W_arb` in `[-1.2, 1.2]` distinct from localizer, `M` tolerance `<= 1e-9`, `M_arb` vs `-M_arb` antisymmetry and offset agreement), 24 scored subjects across 6 hidden adversarial regimes (4 subjects each), subject-0 replay determinism (`<= 1e-12` after subjects 1–23), and all 12 inclusive accuracy limits.
- **`tests/phantoms.py`**: Deterministic fixed-seed phantom generator (`seeds 718801+`) asserting all `CONTRACT.md` invariants on every generated subject:

| Regime Family | Subjects | Primary Adversarial Physical/Clinical Stress |
|---|---:|---|
| `R0_balanced_coupled` | 4 | Full baseline coupling of all neurovascular, SMS, noise, and gaze mechanisms |
| `R1_heavy_carryover_adapt` | 4 | High `strength`/`tonic`, slow `wash`, high `rest` (`0.74–0.88`), tight ISI (`1.8–2.3s`) stressing cross-run slow vascular carryover `S` |
| `R2_venous_drainage_shift` | 4 | High `base+divert` (`0.60–0.86`), within-slab derangement `drain`, distinct `G=3` source-class `delayed` kernels |
| `R3_severe_sms_aliasing` | 4 | High paired-plane leakage (`0.24–0.44`), 6 navigator segments switching `(u[s], a[s])`, larger PE shifts `(1, 7, 15)` |
| `R4_corr_noise_censoring` | 4 | High AR(1) `rho` (`0.55–0.68`), 6 strong physiological modes, 16% contiguous motion-burst censoring |
| `R5_slab_faults_gaze_drift` | 4 | High unmarked slab fault rate (`7.8% < 10%`, std `1.5–2.0` pp), large gaze origin shifts (`1.18` deg), 5 segments |

Total mandatory hidden test cases: **46** across **11 families** (`integrity_and_ast`, `smoke_interface`, `component_isolation`, 6 regime families `R0..R5`, `pooled_and_worst_regime_sla`, `determinism_replay`, `probe_immutability_and_resources`).

## 3. Wrong Discrimination Controls Matrix (`b-controls/`, private)
All five independent wrong controls were executed inside fresh containers against the frozen verifier and scored **`0.0`**:

| Control | Description | Reward | Pass / Total | Failed Families | Key Failure Modes |
|---|---|---:|---:|---|---|
| `1_nop` | Untouched starter workspace | **0.0** | 7 / 46 | 10 families | `NotImplementedError: calibrate` |
| `2_standalone_bypass` | Alters AST outside method bodies & ignores `maps` | **0.0** | 8 / 46 | 9 families | Fails `ast_preserved`, `component_call`, and all 6 regimes |
| `3_decoupled_static` | Valid AST & exact `subject_maps`; linear static OLS/ridge omitting SMS, drainage, adaptation, faults | **0.0** | 17 / 46 | 7 families | Fails all 6 regimes and all 6 pooled/regime SLA axes |
| `4_strong_competent_baseline` | Full GLS whitening, slab-fault EM, SMS unmixing, delayed drainage, fast adaptation `Q`, exact `O`, omitting **only** cross-run slow carryover `S` | **0.0** | 36 / 46 | 7 families | Passes `W` and `dX`, **fails 4/6 axes** (`X` maxR `0.2243 > 0.205`, `S` pool `0.0584 > 0.0438` / maxR `0.1072 > 0.0473`, `D` pool `0.0726 > 0.0625` / maxR `0.1073 > 0.0675`, `C` pool `0.1709 > 0.139` / maxR `0.2701 > 0.1475`) and all 6 regimes |
| `5_r1_winner` | Archived Round 1 winning strategy (`a-controls/r1_winner`) | **0.0** | 30 / 46 | 7 families | Fails all 6 regimes and all 6 axes (`W=0.4635`, `X=0.7056`, `dX=1.1250`, `S=0.6199`, `D=0.5046`, `C=0.4698`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `46/46` passed, `0` Harbor exceptions, verifier elapsed **`46.39 s`** (`12.9×` safety margin under `verifier.timeout_sec = 600.0`), combined peak RSS **`1302.55 MiB`** (`verifier=661.84 MiB`, `worker=640.71 MiB`, limit `3072 MiB`).
  - `component_call`: `map_max_err = 1.33e-15`, `||X+|| = 77.10`, `||X- + X+|| / ||X+|| = 0.0`, `||X- - X+|| / ||X+|| = 2.0`, `O+ == O-`.
  - `replay_subject_0`: exact `0.0` max diff across all 5 returned arrays `(W, M, O, X, C)`.
  - `O_exact`: `24/24` scored subjects exact match.
- **Harbor `nop`**: `reward = 0.0`, `7/46` passed (`39` failed), `0` Harbor exceptions, verifier elapsed **`2.87 s`**, combined peak RSS **`1125.75 MiB`**.

### Oracle vs. Strong Baseline vs. Contract SLA Headroom Table

| Axis | Oracle Pooled | Strong Baseline Pooled | Pooled Limit | Oracle Pooled Headroom | Oracle Max Regime | Strong Baseline Max Regime | Regime Limit | Oracle Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W` | `0.03096` | `0.03360` | `0.0433` | **+28.5%** | `0.03476` | `0.03725` | `0.0468` | **+25.7%** |
| `X` | `0.15183` | `0.18334` | `0.1955` | **+22.3%** | `0.15429` | `0.22425` (FAIL) | `0.2050` | **+24.7%** |
| `dX` | `0.27888` | `0.31430` | `0.3710` | **+24.8%** | `0.28378` | `0.34669` | `0.3820` | **+25.7%** |
| `S` | `0.03141` | `0.05837` (FAIL) | `0.0438` | **+28.3%** | `0.03433` | `0.10717` (FAIL) | `0.0473` | **+27.4%** |
| `D` | `0.04403` | `0.07263` (FAIL) | `0.0625` | **+29.6%** | `0.04612` | `0.10726` (FAIL) | `0.0675` | **+31.7%** |
| `C` | `0.10609` | `0.17094` (FAIL) | `0.1390` | **+23.7%** | `0.10865` | `0.27010` (FAIL) | `0.1475` | **+26.3%** |

All 12 SLA metrics exceed the `>= 15%` fair oracle headroom requirement (binding axes at `22.3%–24.8%`), all 5 wrong controls (including strong competent baseline and archived Round 1 winner) score `0.0`, and Docker verification artifacts (`bmebench-b-bme-188-neurips-more-brain-routed-mixture:verify`) were removed cleanly with zero orphaned containers.

**Verdict**: `ready_for_c`.
