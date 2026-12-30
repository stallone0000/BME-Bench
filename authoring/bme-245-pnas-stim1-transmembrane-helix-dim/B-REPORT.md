# Role B · Blind Independent Grader Report (Round 1)

- **Task ID**: `bme-245-pnas-stim1-transmembrane-helix-dim`
- **Status**: `needs_a_repair`
- **Defect Summary**: `solution/rcmodel.py` fails our completely blind, 100% contract-compliant hidden verifier under native Harbor 0.28.0 (`harbor_oracle_reward = 0.0`, 48/55 pass, failing `neighbor_diff` in pooled and all 6 regimes by `-27.3%` to `-37.2%`) due to an overly aggressive hardcoded spectral truncation (`modes(r, phi, 8, 5)` with `1 / (1 + hypot(order/4.3, freq/2.25)**7)`) combined with undocumented hardcoded CV residue slices (`sc[:, 4:26]`, `sharp[:, 5:21]`) and hardcoded prior mean (`target[21] = -0.85`). Public files, `CONTRACT.md`, `environment/`, and `solution/selector.py` are completely clean and defect-free.

---

## 1. Pre-Check Audit (Strict Blind Phase)

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were inspected prior to reading `solution/` or `authoring/` artifacts:
- **Day-1 Anonymity**: Clean (`0` leaks of paper title, authors, venue, DOI, arXiv, GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, or externally assigned task ID; standard GPLv3 notice preserved in `core/LICENSE` and file headers).
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread BLAS/OMP/MKL/Torch env vars.
- **Real-BME-Systems Authenticity**: Authentic array-only adaptation of upstream AIMMD (`RCModel`, `RCModelSelector`, `TrainSet`, `Properties`) for coupled transmembrane two-helix Markov-jump + transition-path-shooting inference and stock-constrained shooting allocation.
- **Contract Clarity**: `environment/CONTRACT.md` is unambiguous, mathematically well-posed, and free of contradictions.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Designed and frozen completely blindly from `CONTRACT.md` alone before reading `solution/`:
- **`tests/test.sh`**: Entrypoint with `trap cleanup EXIT`, 2-thread BLAS/OMP/MKL/Torch enforcement, safe crash/timeout fallback writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **`tests/manifest.json`**: Byte-for-byte SHA-256 digests for frozen files (`driver.py`, `core/__init__.py`, `core/trainset.py`) and frozen prefixes through `# === EXTENSION ===\n` for `core/rcmodel.py` and `core/selector.py`.
- **`tests/probe_worker.py`**: Isolated subprocess probe (90 s timeout, 3 GiB RSS cap) verifying:
  - No overrides of inherited `RCModel` or `RCModelSelector` methods;
  - Live spy confirmation that `driver.run` routes through `Surface.train_hook`, `RCModel.__call__`, `Surface._log_prob`, `RCModelSelector._biases`, and `Planner.correction`;
  - Input array immutability;
  - Validity on `N=9, M=8, 48 pairs` (without restart budget, strictly per contract);
  - Subset & repeated `Surface._log_prob(..., batch_size=None)` consistency (`<= 1e-12`) on both `9x8` and `21x20`;
  - Cross-window determinism/independence (`A -> B -> A`, `<= 1e-10`) on both `9x8` and `21x20`.
- **`tests/physics_gen.py`**: Deterministic synthetic physical generator (`seed=2026123047`) producing 6 adversarial acquisition regimes × 144 windows = **864 shuffled windows** (`N=21, M=20`, 3,200 retained pairs/window), exact sparse-solve committor (`||Ap - b||_inf < 1e-10`), exact stock-constrained `C*`, and physically realistic 3D 37-residue two-helix 77-channel `cv` descriptors (including Glycine missing side chains equal to backbone sites and contact-coupled free energy).
  - **6 Acquisition Regimes** (3 with `f > 0`, 3 with `f < 0`):
    - `regime_0_fpos_tilt_curv` (`f in [0.85, 1.55]`, strong linear/quadratic restraint `U`, moderate logging loss)
    - `regime_1_fpos_angular_patch` (`f in [0.75, 1.45]`, strong angular restraint `c,d` and spatially varying archive bias `g,h,k`, patchy logging loss)
    - `regime_2_fpos_severe_dirloss` (`f in [1.05, 1.72]`, strong compound `U` and `L`, direction-asymmetric logging loss up to `0.20`)
    - `regime_3_fneg_tilt_curv` (`f in [-1.55, -0.85]`, strong linear/quadratic `U`, moderate logging loss)
    - `regime_4_fneg_angular_patch` (`f in [-1.45, -0.75]`, strong angular `U` and spatially varying `L`, patchy logging loss)
    - `regime_5_fneg_severe_dirloss` (`f in [-1.72, -1.05]`, strong compound `U` and `L`, direction-asymmetric logging loss up to `0.20`)
  - Within every regime of 144 windows, 24 windows each span 6 physical stress settings: `narrow_barrier`, `competing_channels`, `anisotropic_diffusion`, `sparse_exposure`, `off_center_shooting`, and `combined_stress`.
- **`tests/run_verifier.py`**: Stages only the 5 permitted Python files into a fresh temp directory, monitors child `ru_maxrss` (`<= 3 GiB`) and exact timeouts (`90 s` probe, `510 s` batch), enforces hard validity and per-site restart budget (`s_i <= 2.5 w_i / sum(w) + 1e-10`) on all 864 windows, and scores all 35 quantitative limits (5 metrics × [pooled + 6 regimes]) across 10 verifier families (`55` total checks).

---

## 3. Native Harbor 0.28.0 Double Baseline Results

| Harbor Agent | Reward | Checks Passed | Verify Time | Peak Child RSS | Exceptions | Disposition |
|---|---:|---:|---:|---:|---:|---|
| `nop` | `0.0` | `26/55` | `2.77 s` | `375.7 MiB` | `0` | Fails restart budget + 4/5 axes across all 6 regimes + pooled |
| `oracle` (submitted) | `0.0` | `48/55` | `69.95 s` | `375.6 MiB` | `0` | Passes integrity, probe, budget, 4/5 pooled axes; **fails `neighbor_diff` in pooled and all 6 regimes** |

### Submitted `oracle` vs Widened-Cutoff Diagnostic vs Strong Baselines vs Contract Limits (Pooled, 864 windows)

| Metric | Contract Limit | Submitted `oracle` (`4.3, 2.25, ord=8`) | Diag `oracle` (`6.5, 3.5, ord=11`) | Diag `strong_wide` (Quasi-Poisson, `6.5, 3.5, ord=11`) | Role B `04_strong_competent_baseline` (Grid Quasi-Poisson) | Role B `03_decoupled_static` | `nop` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Commitment** | `0.0170` | `0.016439` (+3.3%) | **`0.011759` (+30.8%)** | `0.016093` (+5.3%) | `0.022389` (**-31.7%**) | `0.045380` (**-166.9%**) | `0.3514` (**-1967%**) |
| **Neighbor diff** | `0.00546` | **`0.007317` (-34.0% FAIL)** | **`0.003321` (+39.2%)** | **`0.006160` (-12.8% FAIL)** | **`0.011817` (-116.4% FAIL)** | **`0.028401` (-420.2% FAIL)** | `0.1148` (**-2003%**) |
| **Equilibrium** | `0.0849` | `0.064912` (+23.5%) | **`0.047350` (+44.2%)** | **`0.094554` (-11.4% FAIL)** | **`0.147846` (-74.1% FAIL)** | **`0.287500` (-238.6% FAIL)** | `0.2890` (**-240%**) |
| **Split regret** | `0.249` | `0.203670` (+18.2%) | **`0.207438` (+16.7%)** | `0.208504` (+16.3%) | `0.201` (+19.3%) | **`0.294134` (-18.1% FAIL)** | `0.2818` (**-13.2%**) |
| **Reactive coverage** | `0.275` | `0.214023` (+22.2%) | **`0.202524` (+26.4%)** | `0.211764` (+23.0%) | `0.215` (+21.8%) | `0.195` (+29.1%) | `0.261` (+5.1%) |
| **Overall Reward** | `1.0` | **`0.0` (48/55)** | **`1.0` (55/55)** | **`0.0` (41/55)** | **`0.0` (34/55)** | **`0.0` (27/55)** | **`0.0` (26/55)** |

### Submitted `oracle` Per-Regime Breakdown on `neighbor_diff` (All 6 Regimes Fail)

| Regime | Limit | Submitted `oracle` | Margin |
|---|---:|---:|---:|
| `regime_0_fpos_tilt_curv` | `0.00575` | `0.007876` | `-36.97%` |
| `regime_1_fpos_angular_patch` | `0.00575` | `0.007322` | `-27.34%` |
| `regime_2_fpos_severe_dirloss` | `0.00575` | `0.007436` | `-29.33%` |
| `regime_3_fneg_tilt_curv` | `0.00532` | `0.007051` | `-32.54%` |
| `regime_4_fneg_angular_patch` | `0.00532` | `0.007296` | `-37.15%` |
| `regime_5_fneg_severe_dirloss` | `0.00532` | `0.006877` | `-29.27%` |

---

## 4. Wrong-Control Discrimination Matrix (5 Independent Controls)

| Control | Reward | Passed | Runtime | Key Failures |
|---|---:|---:|---:|---|
| `01_nop` (Harbor native) | `0.0` | `26/55` | `2.8 s` | Fails restart budget + 4/5 metrics across all 6 regimes + pooled |
| `02_standalone_bypass` (overrides `RCModel.__call__`) | `0.0` | `14/15` | `0.45 s` | Immediately caught by `interface_and_antibypass :: no_base_method_overrides` |
| `03_decoupled_static` (no `U` release, decoupled smooth logit `p`, capped `rho`) | `0.0` | `27/55` | `39.9 s` | Fails 4/5 metrics across all 6 regimes + pooled (`comm=0.0454`, `edge=0.0284`, `eq=0.2875`, `sr=0.2941`) |
| `04_strong_competent_baseline` (full grid-level nonlinear release + Pareto planner, quasi-Poisson short runs) | `0.0` | `34/55` | `120.0 s` | Fails 3/5 metrics across all 6 regimes + pooled (`comm=0.0224`, `edge=0.0118`, `eq=0.1478`) |
| `05_r0_winner` (archived Round 0 winning strategy, 36-window witness) | `0.0` | `0` | `41.3 s` (extrap. `990 s > 510 s`) | Fails restart budget on `36/36` windows (`max_excess=0.0341`), exceeds `510 s` batch timeout, and even its 864-window lower bounds from 36 windows already fail `commitment` (`0.02589 > 0.0170`) and `neighbor_diff` (`0.00626 > 0.00546`) |
| `diag_strong_wide` (Role A quasi-Poisson baseline with widened cutoff `6.5, 3.5, ord=11`) | `0.0` | `41/55` | `51.7 s` | Fails 2/5 metrics across all 6 regimes + pooled (`neighbor_diff=0.00616`, `equilibrium=0.0946`) |

---

## 5. Exact Root Cause & Reproducible Counterexample for Role A Repair

### Breakdown by Physical Setting (Submitted `solution/rcmodel.py`)
Running submitted `solution/rcmodel.py` across the 6 physical settings on `physics_gen.py` (18 windows/setting):
- `competing_channels`: `comm=0.01258`, `edge=0.00373`, `eq=0.0524` (PASS by >25%)
- `anisotropic_diffusion`: `comm=0.01216`, `edge=0.00316`, `eq=0.0474` (PASS by >28%)
- `sparse_exposure`: `comm=0.01130`, `edge=0.00340`, `eq=0.0482` (PASS by >33%)
- `off_center_shooting`: `comm=0.01275`, `edge=0.00370`, `eq=0.0504` (PASS by >25%)
- **`narrow_barrier`**: `comm=0.02208`, **`edge=0.01123`**, `eq=0.0874` (**FAIL**)
- **`combined_stress`** (includes narrow barrier): `comm=0.02210`, **`edge=0.01177`**, `eq=0.0839` (**FAIL**)

### Minimal Noiseless Counterexample (Zero Restraint, Zero Archive Bias, Zero Logging Loss, Full Exposure)
On a completely clean smooth Gaussian barrier on `N=21, M=20` with `U = 0`, `L = 0`, `gamma = 1`, `D_rad = D_lat = 2.0`, `exposure = 100.0` everywhere, and 3,200 unbiased pairs:
$$F(x, \phi) = 2.8 \exp\!\left(-\frac{(x - x_0)^2}{2 w^2}\right) + 0.8 x^2 + 0.7 \cos\phi, \quad x_0 \sim \mathrm{Unif}(-0.2, 0.2)$$
Submitted `solution/rcmodel.py` produces:
- `w = 0.15` (FWHM = 3.5 rows / 21): `comm = 0.02609`, **`neighbor_diff = 0.01573`** (2.88× limit), `eq = 0.1044`
- `w = 0.18` (FWHM = 4.2 rows / 21): `comm = 0.02036`, **`neighbor_diff = 0.01141`** (2.09× limit), `eq = 0.0782`
- `w = 0.22` (FWHM = 5.2 rows / 21, >25% of full domain): `comm = 0.01407`, **`neighbor_diff = 0.00690`** (1.26× limit), `eq = 0.0584`
- `w = 0.26` (FWHM = 6.1 rows / 21): `comm = 0.01102`, `neighbor_diff = 0.00424`, `eq = 0.0461`

### Root Cause in `solution/rcmodel.py`
1. **Over-aggressive spectral low-pass truncation** (`modes` lines 18–20, `geometry` line 34): `modes(r, phi, 8, 5)` with `1 / (1 + hypot(order/4.3, freq/2.25)**7)` attenuates Legendre orders `>= 5` by `10×–78×`, preventing the oracle from representing standard narrow barriers (`w <= 0.22`) or localized perturbations explicitly promised by `CONTRACT.md`.
2. **Undocumented hardcoded CV slices & prior assumptions** (`field_features` line 43, `joint_fit` lines 64–65): `sc[:, 4:26]`, `sharp[:, 5:21]` (hardcoding $d_0 = 1.0\text{ nm}$ and specific residue indices not mentioned in `CONTRACT.md`), hardcoded magic basis indices `ridge[[10, 11, 16, 21]]` coupled to `freq=5`, and nonzero curvature prior `target[21] = -0.85`.

### Required One-Pass Repair for Role A
1. Update `solution/rcmodel.py` to remove the overly restrictive `(4.3, 2.25, ord=8)` power-7 spectral truncation (e.g., widen the basis/cutoff to `(6.5, 3.5, ord=11)` or use a general grid-level/smoothness-regularized basis, compute restraint-collinear ridge indices programmatically rather than hardcoding `[10, 11, 16, 21]`, remove the hardcoded `target[21] = -0.85` bias and undocumented residue slice `[4:26]`/`[5:21]` assumptions).
2. Re-verify that the repaired `solution/rcmodel.py` passes **both** Role A's dev/validation suites (staying within the 510 s batch budget and 15%+ headroom) **and** our blind verifier (`tests/`), while `strong_competent_baseline` still fails `0.0` (verified above: even with `(6.5, 3.5, ord=11)`, `diag_oracle_wide` passes `55/55` in `86.3 s` with `+16.7%` to `+44.2%` headroom, while `diag_strong_wide` fails `14/55` across all 6 regimes on `neighbor_diff` and `equilibrium`).
