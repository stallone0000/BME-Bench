# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2)

- **Task ID**: `bme-291-medicalimage-physics-informed-grap`
- **Theme / Stack**: `T06_CPS` / `physics-robotics` (`bmebench-base-physics-robotics:arm64`)
- **Verdict**: `ready_for_luna`
- **Score**: `96 / 100`
- **Defects**: `0`

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASSED)

- **`seed_spec.json`**: Confirmed `pub_year = 2026` (*Medical Image Analysis* 110, 2026, 103974; DOI `10.1016/j.media.2026.103974`; arXiv `2408.07110v2`).
- **Full-Text Paper Assets**:
  - `authoring/bme-291-medicalimage-physics-informed-grap/paper.pdf`: Exists on disk (symlink to shared prefetched asset), valid `%PDF-1.7`, 15 pages.
  - `authoring/bme-291-medicalimage-physics-informed-grap/paper.txt`: Exists on disk, `67,613` bytes (`>= 14,000` chars).
- **`PROVENANCE.md`**: Maps concrete paper sections, figures, and equations (§3.1, §3.2.1–§3.2.4, Fig. 2–3, Eqs. (1)–(4), §3.3, Table 1, §4.1.3–§4.1.5, §4.2, §5) to upstream repository files (`datasets.py`, `transforms/skeleton.py`, `transforms/fem.py`, `models/pointnet.py`, `models/se_pointnet.py`, `main.py`, `utils.py`), and clearly delineates Round 1 and Round 2 authored benchmark boundaries.
- **Official Upstream Repository (`upstream-repo/`)**:
  - Verified local `git rev-parse HEAD` == `901ba3eeacb3feaffa43fe5d15c970a23a80bb2d` (exact match to `seed_spec.json` and `PROVENANCE.md`).
  - **Substantive Critical-Path Integration**:
    - `environment/transforms/fem.py` directly ports upstream `compute_jacobian` and `compute_laplacian` (13-neighbor directional finite-difference operators with `1e-16` clamp and mean scatter over explicit directed edges).
    - `environment/main.py` directly ports upstream `rho = 1060`, `mu = 0.004`, `compute_wss`, `project_onto_plane`, `compute_continuity_residual`, and `compute_momentum_residual` inside the fixed `diagnostics` / `estimate` pipeline.
    - `tests/verifier.py` enforces exact byte-prefix SHA-256 checks (`EXPECTED_PREFIX`) plus runtime bytecode (`co_code`) verification of all 9 fixed pipeline functions; Role B's `ctrl2_standalone_bypass` was caught and scored `0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASSED)

- Exhaustive recursive case-insensitive grep over `tasks/bme-291-medicalimage-physics-informed-grap/` (covering `instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **zero matches** for:
  - Paper title, authors (`suk`, `alblas`, `hutten`, `wiegman`, `brune`, `ooij`, `wolterink`), venue (`Medical Image Analysis`), DOI (`10.1016`, `103974`), arXiv/bioRxiv IDs (`2408.07110`), GitHub/GitLab URLs.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- Zero symlinks and zero extraneous/stray files in `tasks/bme-291-medicalimage-physics-informed-grap/` (exactly 8 public files matching `PUBLIC-HANDOFF.md` SHA-256 checksums, 3 solution files, and 2 test files).
- `task.toml`: Confirmed `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASSED)

- **Authenticity**: Genuine 3D carotid lumen hemodynamic inverse problem grounded in the upstream lumen graph operators (`J`, `L`, `C`, `M`, `T`). Reconstructs a clean peak-systolic 3D velocity field from dual-VENC wrapped complex phase-contrast MRI observations corrupted by degree-2 scanner background offsets (with up to 21% gross static outliers), 5 independent unknown scalar parameters `(t, alpha, beta, b, g)` per `(slab, channel)`, coherent intra-section non-reciprocal shared-donor spatial folding (including blind donors), spatially varying partial-volume `gain` and noise `sigma`, up to 15% arbitrary phase outliers retaining plausible magnitude, and correlated blind coverage gaps over localized 2–4 mm shifting jets and circulation bumps.
- **Container & Runtime**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, preserves default root user, sets `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""`, runs 100% offline deterministically on CPU, and stays far under the `3 GiB` RAM cap (oracle peak RSS `72.27 MiB`).
- **Oracle Integrity**: Audited `solution/solve.sh`, `solution/background.py`, and `solution/reconstruct.py` line-by-line. Zero cheating, zero `/tests/` access, deterministic offline Cauchy-IRLS background fitting + multi-stage coupled Gauss-Newton complex reconstruction with no-slip incompressible axial/circulation/localized-pulse basis and per-slab low-VENC wrap-basin initialization.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASSED)

- **Non-Shortcuttable Design**: Non-convex wrapped complex inverse problem with 50 unknown slab/channel parameters, non-reciprocal coherent donor folding, outliers, and localized axial features under blind gaps. Neither self-fuzzable nor self-certifiable KKT.
- **No Recipe Leakage**: `environment/CONTRACT.md` specifies only the forward acquisition model, input schema, physical invariants, graph operator definitions, and scoring ceilings—no inverse solver architecture or optimization recipe is leaked.
- **Fairness & Oracle Headroom**:
  - Every physical invariant (`max_speed <= 2.5`, `wall_speed <= 1e-9`, per-section `flux_err <= 1e-5`), diagnostic tolerance (`1e-8 + 1e-9 * |indep|`), stage/repeatability tolerance (`<= 1e-12`), resource budget (`<= 580s`, `<= 3 GiB`, `1` BLAS thread), and all 42 continuous SLA ceilings in `tests/verifier.py` match `environment/CONTRACT.md` verbatim.
  - All 42 continuous metrics maintain `>= 15%` oracle headroom (verified directly from Harbor oracle `verifier/results.json`: minimum headroom `+15.63%` at `R02_Jet`; pooled headroom `+18.1%` Jet, `+19.4%` Wall, `+20.5%` Continuity, `+28.8%` Secondary, `+33.0%` Momentum, `+35.5%` Blind).
  - Timeout headroom: `106.64 s` verify wall time inside `600 s` timeout (`5.63×` ratio), zero flaky microbenchmarks.
- **Wrong-Control Discrimination (`b-controls-r2/results/`, 5 / 5 failed `0.0`)**:
  - `ctrl1_nop`: `reward=0.0`, `19/71` passed (failed `9/11` families).
  - `ctrl2_standalone_bypass`: `reward=0.0`, `19/71` passed (failed `10/11` families, caught by runtime bytecode check).
  - `ctrl3_naive_decoupled`: `reward=0.0`, `28/71` passed (`0/42` SLAs, Pooled Jet `0.2183`).
  - `ctrl4a_r1_winner_strategy` (archived Round 1 winning strategy): `reward=0.0`, `28/71` passed (`0/42` SLAs across all 6 hidden regimes + Pooled, Pooled Jet `0.0806`).
  - `ctrl4b_strong_competent_baseline` (Round-2-aware solver with IRLS quadratic bg, 5-param L-BFGS-B slab calibration, donor-coupled Gauss-Newton, and exact divergence-free global degree-3 polynomial basis): `reward=0.0`, `29/71` passed (passes all integrity, interface, physical, and budget gates, yet fails `0/42` SLAs across all 6 hidden regimes + Pooled, Pooled Jet `0.0231` vs ceiling `0.0105`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (NO Redundant Re-Run)

Verified timestamps confirm `tests/verifier.py` was last modified at `2026-12-31 20:21:19 +0800` (`12:21:19Z`), strictly before both Harbor runs started (`12:21:27Z` and `12:23:51Z`), and both trials share identical `task_checksum = b15fdd81fbf4be8cb265c7ee5a9c17e416acecccc67603f1d59be48c847f71b5`:

- **Oracle (`bme-291-medicalimage-physics-informed-grap-oracle/bme-291-medicalimage-physics-inf__U5MtBQp`)**:
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `71 / 71` checks passed across all 11 families (`480/480` scored vessels + 3 stage + 4 repeat calls), `runtime_sec = 106.64`, `peak_rss_mib = 72.27`.
- **Nop (`bme-291-medicalimage-physics-informed-grap-nop/bme-291-medicalimage-physics-inf__SoZRJ96`)**:
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: `19 / 71` passed, `52 / 71` failed (`NotImplementedError` in `transforms.fem.reconstruct`).

---

## 6. Independent Ground-Truth & Contract Spot-Checks (PASSED)

Executed an independent read-only containerized Python check inside `bmebench-base-physics-robotics:arm64` directly against `tests/verifier.py`, `environment/CONTRACT.md`, `environment/main.py`, and Harbor oracle `results.json`:

1. **Prefix Integrity**: Confirmed `EXPECTED_PREFIX` byte lengths and SHA-256 hashes match `environment/main.py` (`1744` bytes) and `environment/transforms/fem.py` (`1266` bytes) up to `# --- implementation ---\n`.
2. **Independent Graph Diagnostics Equivalence**: Across generated cases from all 6 regimes (`R01..R06`), `verifier.indep_diagnostics_fast` matches `environment/main.py:diagnostics` with max component differences `C: 1.71e-13`, `M: 2.40e-10`, `T: 1.33e-15` (well below tolerance `1e-8 + 1e-9 * |indep|`).
3. **Analytical Flow Physics & Hidden Generator Invariants**: Verified exact analytical 3D incompressibility of all axial/redistribution/swirl/Dean modes in `generate_case`, `max_speed <= 2.25`, `wall_speed == 0.0`, per-section `flux_err <= 1e-12`, all contract ranges (`venc in [0.30,0.47]`, `high in [0.85,1.10]`, `gain in [0.30,0.95]`, `sigma in [0.10,0.21]`), exact `H` (top-6 interior axial speed per section with smaller-index tiebreak), exact `G` (non-wall nodes missing both channels), same-section interior `fold` donors, and 13 distinct non-self directed neighbors per node.
4. **Ceiling Parity & Headroom**: Confirmed exact match of all 42 ceilings between `CONTRACT.md` and `verifier.py` (`< 1e-12`) and verified all 42 oracle headroom margins are `>= 15%` (min `15.63%` at `R02_Jet`).

---

## Final Decision

All mandatory Role C checks pass with zero defects. Approving **`ready_for_luna`** (`score = 96`).
