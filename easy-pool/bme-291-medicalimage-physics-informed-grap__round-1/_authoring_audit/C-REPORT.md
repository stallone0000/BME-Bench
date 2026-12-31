# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-291-medicalimage-physics-informed-grap`
- **Theme / Stack**: `T06_CPS` / `physics-robotics`
- **Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (Iron Law)

| Check | Result | Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2026`, *Medical Image Analysis* 110 (2026), DOI `10.1016/j.media.2026.103974` |
| `paper.pdf` valid PDF on disk | **PASS** | `authoring/.../paper.pdf` resolves to a valid PDF 1.7 document, 15 pages, `7,134,295` bytes |
| `paper.txt` full text (`>= 14,000` chars) | **PASS** | `authoring/.../paper.txt` resolves to `67,613` bytes (`4.8x` above minimum) |
| `upstream-repo/` exact `head_sha` | **PASS** | `git rev-parse HEAD` == `901ba3eeacb3feaffa43fe5d15c970a23a80bb2d` (matches `seed_spec.json` and `PROVENANCE.md`) |
| `PROVENANCE.md` concrete mapping | **PASS** | Maps paper §§3.1–3.3, §§4.1.3–4.2, §5, Eqs. (1)–(4), Figs. 2, 3, 6, Table 1 to `datasets.py`, `transforms/skeleton.py`, `transforms/fem.py`, `main.py`, `models/pointnet.py`, `models/se_pointnet.py`, `utils.py`, and clearly documents the Round 1 boundary |
| Substantive source-code integration on critical path | **PASS** | `environment/main.py` (`rho = 1060`, `mu = 0.004`, `compute_wss`, `project_onto_plane`, `compute_continuity_residual`, `compute_momentum_residual`) and `environment/transforms/fem.py` (`scatter`, `compute_jacobian`, `compute_laplacian`, 13-NN graph) are direct NumPy CPU ports of `upstream-repo/main.py` and `upstream-repo/transforms/fem.py`, executed inside `main.estimate(data)` and enforced by prefix SHA-256 + runtime bytecode checks (`ctrl2_standalone_bypass` scored `0.0`) |

---

## 2. Day-1 Anonymity & Environment Hygiene Check

- **Zero provenance leaks**: Full-tree case-insensitive grep across `tasks/bme-291-medicalimage-physics-informed-grap/` found zero matches for paper title, author surnames (`Julian`, `Suk`, `Alblas`, `Hutten`, `Wiegman`, `Brune`, `Ooij`, `Wolterink`), venue (`Medical Image Analysis`), DOI (`103974`), arXiv ID (`2408.07110`), GitHub/GitLab/Zenodo/HuggingFace URLs, or model names (`pointnet`, `segnn`).
- **Zero local/infra leaks**: Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Task tree cleanliness**: Zero symlinks, zero hidden files, no task-root `README.md`.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T06_CPS"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: Genuine 3D peak-systolic carotid artery 4D-Flow MRI inverse hemodynamic reconstruction problem combining:
  - Dual-VENC wrapped complex phase-contrast MRI signal physics with coherent stationary-tissue / moving-blood partial-volume mixing (`f = clip(gain + b[h,a], 0.18, 0.98)`), unknown per-slab cardiac beat-amplitude scaling (`t[h,a] in [0.75, 1.25]`), unknown per-slab moving-fraction bias (`b[h,a] in [-0.18, 0.18]`), degree-<=2 scanner eddy-current background `B(p)` estimated from outlier-corrupted static tissue, up to 15% phase outliers, and random + contiguous blind coverage gaps.
  - Upstream-grounded 13-NN 3D carotid lumen graph operators computing Jacobian, Laplacian, continuity residual, steady Navier-Stokes convective-viscous momentum residual (`rho = 1060 kg/m^3`, `mu = 0.004 Pa·s`), and projected tangential wall shear traction proxy (`compute_wss`).
- **Runtime & Container Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1` and `CUDA_VISIBLE_DEVICES=""`, runs 100% offline deterministically on CPU, and uses `67.47 MiB` peak RSS (`2.2%` of the `3072 MiB` limit).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Anti-Shortcut & Anti-Leakage**:
  - Coupled non-convex multi-slab wrapped-phase + complex partial-volume circle-demixing + divergence-free 3D flow reconstruction problem; not a self-fuzzable exact-output puzzle or convex KKT problem.
  - `CONTRACT.md` specifies exact coordinates, forward observation physics, invariants, and metric ceilings without leaking any closed-form solver recipe.
  - `solution/solve.sh` only splices `background.py` and `reconstruct.py` below `# --- implementation ---` and runs `python3 -B smoke.py`; it never touches `/tests/` or bypasses the fixed pipeline.
- **Direct Ground-Truth Spot-Check (`tests/run_verifier.py` vs. `CONTRACT.md`)**:
  1. **Hash & Ceiling Parity**: All 5 SHA-256 digests (`main.py` prefix, `transforms/fem.py` prefix, `transforms/__init__.py`, `smoke.py`, `CONTRACT.md`) and all 42 accuracy ceilings (`R01`–`R06` + `Pooled` x 6 metrics) match `environment/` and `CONTRACT.md` byte-for-byte.
  2. **Graph Diagnostics & Metric Formulas**: Independently verified `indep_diagnostics` (`J_i`, `L_i`, `C_i`, `M_i`, `T_i`), agreement tolerance (`1e-8 + 1e-9 * |ind|`), physical checks (`max speed <= 2.5`, `max wall <= 1e-9`, per-section flux error `<= 1e-5`), and all 6 dimensionless error formulas (`Field`, `Secondary` with `w[:,:2] - slope * w[:,2:3]` and `1/U_i^2` inside the mean, `Wall` over wall nodes, `Continuity`, `Momentum`, and `Blind` over `G = (~wall) & both channels NaN` with `1/U_i^2` inside the mean). Every formula matches `CONTRACT.md` verbatim.
  3. **Generator Bounds & Isolation**: Verified `generate_case` honors all `CONTRACT.md` ranges (`K = 25`, `N = 2100`, `venc in [0.30, 0.47]`, `high in [0.85, 1.10]`, `gain in [0.30, 0.95]`, `sigma in [0.10, 0.21]`, `t in [0.75, 1.25]`, `b in [-0.18, 0.18]`, `stat_out <= 21%`, `phase_out <= 15%`, `|G| >= 1`), enforces exact `v_true` flux and speed `<= 2.25`, runs candidate calls in an unprivileged `nobody` worker via IPC pipes with read-only NumPy inputs, bytecode tamper checks, 3 direct-stage equivalence checks (`<= 1e-12`), and 4 scrambled-order repeat checks (`<= 1e-12`).
- **Baseline Discrimination (Role B `b-controls-r1/summary.json`)**:
  - `ctrl1_nop`: `reward = 0.0` (`5/50` checks passed)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`0/1` checks passed, rejected by `workspace_integrity`)
  - `ctrl3_naive_decoupled`: `reward = 0.0` (`5/50` checks passed)
  - `ctrl4_round0_winner_strategy` (archived Round-0 winning strategy): `reward = 0.0` (`8/50` passed; fails all `42/42` accuracy ceilings across all 6 regimes + Pooled; Pooled Field `0.27517` vs `0.01699`)
  - `ctrl5_strong_competent_baseline` (bug-free Round-1 classical solver with robust IRLS bg, 45-mode incompressible basis, nominal `gain` inversion, and alternating wrapped slab `t[h,a]`, omitting `b[h,a]`): `reward = 0.0` (`8/50` passed; fails all `42/42` ceilings; Pooled Field `0.03834` vs `0.01699`)
  - `ctrl6_strong_no_slab_t` (bug-free Round-1 solver with circle-center complex demixing for `b[h,a]` + incompressible basis, omitting slab `t[h,a]`): `reward = 0.0` (`8/50` passed; fails all `42/42` ceilings; Pooled Field `0.12255` vs `0.01699`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

All task files in `tasks/bme-291-medicalimage-physics-informed-grap/` have mtimes `<= 2026-12-31 18:56:39 +0800`, strictly preceding both native Harbor 0.28.0 jobs:

- **Oracle (`bme-291-medicalimage-physics-informed-grap-oracle/bme-291-medicalimage-physics-inf__rANy9iM`)**:
  - Window: `2026-12-31 18:56:40` to `18:59:13 +0800`
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `50 / 50` checks passed across all 11 families (`864` scored cases + `3` direct-stage + `4` scrambled repeats), runtime `127.187s / 580s` (`4.56x` budget margin), peak RSS `67.47 MiB / 3072 MiB`.
  - **Oracle Headroom**: Verified all `42 / 42` ceilings passed; minimum headroom is **`+24.24%`** (`R06.Blind`), well above the `>= 15%` fairness requirement.
- **Nop (`bme-291-medicalimage-physics-informed-grap-nop/bme-291-medicalimage-physics-inf__PyaWsa8`)**:
  - Window: `2026-12-31 18:59:22` to `19:00:00 +0800`
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `5 / 50` checks passed (`physical_and_diagnostics_864` fails on `NotImplementedError`), runtime `0.97s`, peak RSS `41.19 MiB`.

---

## Final Determination

All authenticity, provenance, anonymity, fairness, discrimination, and native Harbor 0.28.0 verification gates pass with zero defects. Approved as **`ready_for_luna`** (`score = 96`).
