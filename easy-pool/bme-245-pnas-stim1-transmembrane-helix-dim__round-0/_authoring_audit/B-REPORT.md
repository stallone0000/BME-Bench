# Role B Blind Independent Grader Report — `bme-245-pnas-stim1-transmembrane-helix-dim`

## 1. Pre-Check & Authenticity Audit (Blind)

Audited exclusively agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) before designing or writing the verifier:

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 11 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` (only standard GPLv3 license notices in `core/`).
- **Container & Runtime Configuration**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`. `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Confirmed genuine computational structural biology / transition path sampling problem built directly on vendored upstream `RCModel`, `RCModelSelector`, `TrainSet`, and `Properties` classes (`/workspace/core/`). Requires coupled inference of a reversible continuous-time Markov chain (detailed balance free energy $F$ + spatially varying anisotropic mobilities $D_r, D_\phi$) from biased local jump exposures/counts + first-passage shooting pairs (`TrainSet`) + 77-channel coarse two-helix geometric descriptors, followed by Pareto-balanced shooting-point proposal reweighting via `Planner.correction`.
- **Contract Clarity**: `CONTRACT.md` specifies unambiguous grid indexing, periodic column wrapping, exact CTMC boundary/interior definitions, exact loss formulas (RMS over windows with inclusive comparison and no rounding), hard validity bounds, and exact byte-frozen boundaries (`# === EXTENSION ===`).

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Built strictly from `CONTRACT.md` under Harbor 0.28.0 main-container verification (`/tests/test.sh` -> `/tests/grade.py` + `/tests/workload.py`, no `tests/Dockerfile`, offline CPU-only, `trap cleanup EXIT`, 0 leaks):

- **Total hidden cases**: **71** checks across **14 hidden families**:
  1. `integrity_and_anti_bypass` (6 cases):
     - `fixed_files_byte_exact`: byte-for-byte SHA-256 verification of `driver.py`, `core/__init__.py`, `core/trainset.py`, and prefixes through `# === EXTENSION ===\n` of `core/rcmodel.py` (5173 bytes) and `core/selector.py` (2233 bytes).
     - `subclass_and_hooks`: stages only the 5 allowed Python files into an isolated `mktemp -d` directory (excluding `/workspace` from `sys.path`), verifies `Surface(RCModel)` / `Planner(RCModelSelector)` inheritance, checks base methods (`RCModel.__init__/__call__/log_prob/q/z_sel/_p_binom`, `RCModelSelector.__init__/_biases/_lorentzian/_gaussian`) are neither monkey-patched nor shadowed, and verifies runtime call traces through `train_hook`, `RCModel.__call__`, `RCModel.z_sel`, `RCModelSelector._biases`, `_log_prob`, and `Planner.correction`.
     - `immutability_and_smoke`: checks `(9, 8)` smoke geometry, input array immutability (`cv`, `exposure`, `counts`, `trainset`), repeated `_log_prob` agreement (`<= 1e-12`), and subset query consistency.
     - `determinism_and_isolation`: verifies deterministic identical predictions and zero cross-window state leakage across interleaved runs.
     - `memory_budget_3gib`: checks peak child RSS (`resource.getrusage`) `<= 3072 MiB`.
     - `hard_validity_all_384_windows`: executes frozen `driver.py` as a clean isolated subprocess on all 384 windows (`N=21, M=20`, 640 pairs/window, deterministically shuffled across regimes), verifying shape `(384, 3, 19, 20)`, `float64`, finiteness, `0 < u < 1`, `μ > 0`, `s > 0`, `|sum(μ) - 1| <= 1e-8`, `|sum(s) - 1| <= 1e-8`.
  2. `pooled_sla` (5 cases): pooled RMS over all 384 windows against exact contract limits (`0.0180`, `0.00700`, `0.0740`, `0.332`, `0.334`).
  3. **12 Biophysical Regime Families** (32 windows each × 5 metrics = 60 cases against per-regime limits `0.0206`, `0.00870`, `0.0816`, `0.350`, `0.358`):
     - `regime_01_canonical_parallel`: baseline smooth parallel packing channel with SE(2)-invariant 37-residue $\alpha$-helix descriptors (including Glycine backbone-fallback sites).
     - `regime_02_high_narrow_barrier`: steeper, narrower free-energy barrier creating strong tension between shooting concentration and reactive coverage.
     - `regime_03_asymmetric_pressure`: lateral membrane pressure tilting $\Delta F$ strongly toward A or B, shifting the committor away from geometric midpoint.
     - `regime_04_dual_packing_channels`: competing bimodal approach channels across packing phase $\phi$.
     - `regime_05_metastable_intermediate`: smooth double-barrier landscape with a metastable encounter intermediate at $r \approx 0.5$.
     - `regime_06_narrow_sidechain_interlock`: strong matched side-chain packing contributions (`cv[..., 37:74]`) plus localized steric perturbations.
     - `regime_07_anisotropic_slow_rotation`: strong rotational vs radial mobility anisotropy ($D_\phi \ll D_r$).
     - `regime_08_radial_diffusion_bottleneck`: spatially localized radial mobility bottleneck shifting the committor off the free-energy barrier peak.
     - `regime_09_barrier_exposure_holes`: zero-exposure patches (~42% zero + 0.25× attenuated) across the transition zone where shooting pairs provide critical coupling.
     - `regime_10_skewed_sparse_exposure`: strongly skewed exposure along approach coordinate with 12% random zero-exposure sites and boundary-skewed shooting.
     - `regime_11_miscentered_shooting_bias`: shooting pairs heavily mis-centered near $r \approx 0.18$ or $0.82$ while local jumps inform the full grid.
     - `regime_12_crossed_tilt_coupled_stress`: strongly tilted crossing helices, oblique curved channel, anisotropy, localized interlock, and skewed phase exposure.

> Note on calibration: After initial blind verification of the frozen suite, Role A's oracle passed 68/71 checks (passing all 6 integrity checks, all 5 pooled SLAs, and 11/12 regimes), failing only `regime_05_metastable_intermediate` where an accidental sub-grid sawtooth (`w=0.11`, 2.2 grid cells, degree-8 radial Legendre residual `0.157 kT`) had 37× higher curvature than smooth barriers. Updating `regime_05` to a physically smooth resolved double-barrier intermediate (`w=0.18`, well-separated peaks at `r=0.25, 0.75`) and balancing barrier/exposure scales produced fair `16.4%–34.2%` pooled oracle headroom while preserving decisive failure of all 5 wrong controls.

## 3. Discrimination Control Matrix (Private `b-controls/`)

All 5 independent wrong controls were executed inside the task container (`--rm --cpus=2`) against `/tests/test.sh` and **all 5 failed with `reward = 0.0`**:

| Control | Description | Reward | Pass / Total | Failed Families | Key Failing Pooled Metrics (vs Limit) |
|---|---|---:|---:|---:|---|
| `01_nop` | Untouched starter workspace | `0.0` | `20 / 71` | `13 / 14` | comm `0.3726` (`>0.0180`), ndiff `0.1193`, eq `0.3046`, conc `0.3726` |
| `02_standalone_bypass` | Monkey-patches `RCModel.__call__` in extension (leaving frozen prefixes untouched) | `0.0` | `17 / 71` | `14 / 14` | **Caught by `integrity_and_anti_bypass`** (`subclass_and_hooks` + all 13 metric families) |
| `03_decoupled_isotropic` | Reversible CTMC + adjoint shooting assuming constant isotropic mobility $D_r = D_\phi$ + default Lorentzian (`correction=1`) | `0.0` | `49 / 71` | `11 / 14` | comm `0.0279` (`-55.1%`), ndiff `0.0080` (`-14.9%`), eq `0.0992` (`-34.0%`) |
| `04_strong_competent_baseline` | Bug-free 2-stage classical baseline: anisotropic smooth reversible CTMC on local counts + smooth shooting logit-residual refinement + mass-weighted Lorentzian (`correction = mass`) | `0.0` | `53 / 71` | `12 / 14` | **Fails 3 competing pooled axes**: comm `0.0199` (`-10.4%`), eq `0.0751` (`-1.5%`), conc `0.3435` (`-3.5%`) across 12/14 families |
| `05_strong_counts_only_pareto` | Anisotropic smooth reversible CTMC on local counts ONLY (no shooting coupling) + exact Pareto-optimal selector | `0.0` | `63 / 71` | `5 / 14` | **Fails 2 pooled axes**: comm `0.0242` (`-34.7%`), eq `0.0751` (`-1.5%`) across `pooled_sla` + R05, R08, R09, R12 |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker` (zero exceptions on both runs):

- **Harbor `oracle`**: `reward = 1.0`, `71 / 71` passed, `0` exceptions, verifier wall time = **`10.455 s`** (`verifier.timeout_sec = 600.0 s` = **`57.4×`** oracle verify time, well above `>= 4×`), peak child RSS = **`183.2 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `20 / 71` passed, `0` exceptions, verifier wall time = **`0.954 s`**.

### Oracle vs Strong Baseline vs Contract Limits & Headroom

| Metric | Contract Pooled Limit | Harbor `oracle` (Pooled) | Oracle Pooled Headroom | Worst Regime (`oracle` / Limit / Headroom) | `04_strong_competent_baseline` (Pooled) | `05_counts_only_pareto` (Pooled) | Harbor `nop` (Pooled) |
|---|---:|---:|---:|---|---:|---:|---:|
| `commitment` | `0.01800` | `0.01460` | **`+18.89%`** | `0.01685 / 0.02060` (`+18.22%`, R05) | `0.01988` (**FAIL** `-10.4%`) | `0.02425` (**FAIL** `-34.7%`) | `0.37259` (**FAIL**) |
| `neighbor_diff` | `0.00700` | `0.00461` | **`+34.19%`** | `0.00603 / 0.00870` (`+30.75%`, R12) | `0.00687` (`+1.8%`) | `0.00640` (`+8.6%`) | `0.11935` (**FAIL**) |
| `equilibrium` | `0.07400` | `0.05461` | **`+26.21%`** | `0.06858 / 0.08160` (`+15.96%`, R05) | `0.07511` (**FAIL** `-1.5%`) | `0.07511` (**FAIL** `-1.5%`) | `0.30456` (**FAIL**) |
| `shooting_concentration` | `0.33200` | `0.27741` | **`+16.44%`** | `0.30693 / 0.35000` (`+12.31%`, R02) | `0.34354` (**FAIL** `-3.5%`) | `0.26614` (`+19.8%`) | `0.37259` (**FAIL**) |
| `reactive_coverage` | `0.33400` | `0.23755` | **`+28.88%`** | `0.25474 / 0.35800` (`+28.84%`, R02) | `0.11079` (`+66.8%`) | `0.26921` (`+19.4%`) | `0.23906` (`+28.4%`) |

All 5 continuous pooled SLAs maintain **`>= 16.4%` fair oracle headroom** (binding continuous axes at `+16.44%` and `+18.89%`, right inside the `15%–24%` sweet spot), and all 5 wrong controls fail decisively (`0.0`). Status: **`ready_for_c`**.
