# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-188-neurips-more-brain-routed-mixture`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only, 2 cores, 4096 MiB container / 3072 MiB working budget)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects Found**: **0**

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding Audit (PASS)

| Check | Status | Evidence |
|---|---|---|
| Publication Year `in (2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2025` (NeurIPS 2025, arXiv `2505.15946v3`). |
| Full-Text `paper.pdf` & `paper.txt` | PASS | `authoring/.../paper.pdf` resolves to a valid 22 MiB `%PDF-1.7` document; `authoring/.../paper.txt` is **89,918 bytes** (`>= 14,000` chars). |
| `PROVENANCE.md` Paper-to-Code Mapping | PASS | Maps concrete paper sections/equations (`§§2.2–2.3 Eqs. 2–3`, `§2.4 Eqs. 4–6`, `§3.5 & D/F–J`, `§§3.1–3.3 & B–C`) directly to upstream source lines in `routers.py`, `brain_moe_encoder.py`, `base_encoders.py`, and `nbs/viz_prf.py`. |
| Official `upstream-repo/` Exact SHA | PASS | `git -C upstream-repo rev-parse HEAD` == `53bc5dbad9313717320452b6b6d0e43656e4f903`, matching `seed_spec.json` and `PROVENANCE.md` (`https://github.com/yuxiangwei0808/more-brain`). |
| Substantive Critical-Path Code Integration | PASS | Verified verbatim line overlap against `upstream-repo/`: `prf.py` vs `nbs/viz_prf.py` (**100.0%**), `routers.py` vs `routers.py` (**91.5%**), `base_encoders.py` vs `base_encoders.py` (**70.2%**), and `brain_moe_encoder.py` adapting `BrainMoEMulti` (`encode`, `condition`, `forward`) directly on the execution path. Role B proved `ctrl2_standalone_bypass == 0.0` (`4/40` checks). |

---

## 2. Day-1 Anonymity & Environment Hygiene Audit (PASS)

- **Case-insensitive whole-tree scan** of `tasks/bme-188-neurips-more-brain-routed-mixture/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **ZERO** leaks of:
  - Paper title / acronym (`MoRE-Brain`), author names (`Yuxiang`, `Yanteng`, `Tianyang`, `Xi Xiao`, `Xiao Wang`, `Calhoun`), venue (`NeurIPS`), arXiv ID (`2505.15946`), DOI, GitHub/GitLab/HuggingFace/OpenReview URLs, or dataset names (`NSD`, `Natural Scenes`, `MindEye`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Task metadata (`task.toml`)**: `author_name = "BME-Bench"`, `category = "T07_NRE"`, `difficulty = "hard"`, no `[verifier.environment]` block, `verifier.timeout_sec = 600.0`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`. No task-root `README.md`.
- **Third-party notice check**: Trailing MIT comment in `environment/base_encoders.py` (`Copyright (c) 2023 MedARC`) preserves upstream third-party mixer attribution without disclosing the 2025 seed paper, authors, venue, DOI, arXiv, or repo URL.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit (PASS)

- **Authorized base image & container config**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, preserves default root user, sets 2-thread BLAS/OMP/MKL/Torch caps, installs `/opt/frozen/*.py` immutable references, and executes 100% offline with zero network access.
- **Authentic BME computation**: Solving the task requires implementing coupled visual fMRI inverse modeling and retinotopic calibration directly inside `BrainMoEMulti` and `ExpertRouter`:
  1. Retinotopic population receptive field (pRF) kernel synthesis on the 8×8 visual display grid (`prf.create_prf_matrix`),
  2. Exact irregular-gap AR(1) temporal whitening across censored volumes (`keep`), temporal nuisance projection (`z`, `P=6`), and low-rank spatial physiological covariance precision (`diag(noise**2) + modes @ modes.T`),
  3. Unmarked 24-voxel acquisition-slab readout fault isolation,
  4. Discrete cross-run eye-tracker gaze-origin registration (`O [3, 2]`), and
  5. Multi-run Gaussian-prior MAP visual field deconvolution (`X [48, 128]`) evaluated through the frozen 4-level hierarchical Mixture-of-Experts neural probe (`BrainMoEMulti` + `ExpertRouter` + `DiffuseRouter` + `DiffuseTimeRouterAttn` + `DiffuseSpaceRouterCrossAttn`).
- **Resource & determinism bounds**: Peak combined verifier+worker RSS is **1269.2 MiB** (`<= 3072 MiB`), runtime is **24.45s** (`24.5×` below the 600s timeout), and full-process determinism/statelessness passed with `max_abs_diff = 0.00e+00`.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **No algorithm leakage**: `environment/CONTRACT.md` specifies the forward acquisition physics, coordinate/unit conventions, noise covariance structure, hard invariants, metric formulas, and SLA limits without leaking solver recipes (no Woodbury/Cholesky recipe, fault detector thresholds, augmented-coordinate CG formulation, or gaze-alignment scoring rule).
- **100% contract fairness & spot-checked hidden assertions**:
  1. **Coordinate & pRF grid convention (`tests/phantoms.py:build_maps` vs `CONTRACT.md`)**: `np.meshgrid(np.linspace(-3.5, 3.5, 8), ...)` places row 0 at `y = -3.5` (smallest y) and col 0 at `x = -3.5`, indexed `64*c + 8*row + col`, with display centers `xy + gaze` and unit-sum normalization per 64-point channel. Matches `prf.create_prf_matrix(..., 8, 3.5)` to `<= 2.33e-15` (contract tolerance `1e-9`).
  2. **Spatial differences (`tests/phantoms.py:spatial_diffs` vs `CONTRACT.md`)**: `dh = F[:, :, :, 1:] - F[:, :, :, :-1]` (right-minus-left) concatenated with `dv = F[:, :, 1:, :] - F[:, :, :-1, :]` (upper-minus-lower, since row index increases with upward `y`), each edge once, no boundary extension. Exact match.
  3. **Component isolation & anti-bypass (`tests/run_verifier.py:component_maps_and_antibypass`)**: Tests `subject_maps(scan, W_probe)` against exact pRF definition (`<= 1e-9`) and tests `recover(scan, -M_probe)` sign-flip equivariance (`O_pos == O_neg`, `||X_neg + X_pos|| / ||X_pos|| <= 0.05`, `||X_neg - X_pos|| / ||X_pos|| >= 1.5`). Because `X ~ N(0, cov)` is zero-mean symmetric and `M` enters linearly via `M @ X`, every genuine sign-equivariant solver satisfies `O(-M) = O(M)` and `X(-M) = -X(M)` (oracle achieves `map_err=1.67e-15`, `O_eq=True`, `sym_err=0.0000`, `flip_diff=2.0000`).
  4. **All 10 quantitative limits & 24 phantom subjects**: Every limit in `tests/run_verifier.py` matches `CONTRACT.md` verbatim (`W: 0.0265/0.0355`, `X: 0.232/0.268`, `dX: 0.369/0.441`, `BOLD: 0.0653/0.0759`, `C: 0.150/0.175`), and all 12 regimes obey every `CONTRACT.md` generative bound (`|W| in [0.6, 1.4]`, `rho in [0, 0.7]`, fault rate `< 10%`, fault std `1–2` pp, `O[0, :] == 0`, distinct option rows, censored `y[~keep] == 0`).
- **Oracle headroom**: All 10 continuous SLAs achieve **`+19.2%` to `+31.6%`** headroom on the unseen oracle (exceeding the `>= 15%` requirement on every metric).
- **Strong baseline discrimination (`authoring/.../b-controls/logs/`)**: Independently verified on disk:
  - `ctrl1_nop`: `3/40` passed, reward `0.0`
  - `ctrl2_standalone_bypass`: `4/40` passed, `0/24` exact `O`, reward `0.0`
  - `ctrl3_decoupled_naive`: `6/40` passed, `0/24` exact `O`, reward `0.0`
  - `ctrl4a_strong_no_modes` (full pipeline with exact `M`, irregular AR(1), nuisance projection, Huber IRLS, 25-way gaze registration, true `cov^-1` PCG MAP, omitting spatial `modes`): `29/40` passed, fails all 10 SLAs (`W=0.0977`, `X=0.3837`, `dX=0.5539`, `BOLD=0.1964`, `C=0.2603`), reward `0.0`
  - `ctrl4b_strong_no_faults` (full spatiotemporal GLS with exact `M`, exact `Sigma_space^-1`, exact AR(1), exact `cov^-1` PCG MAP, 25-way gaze registration, omitting 24-voxel slab-fault isolation): `29/40` passed, fails all 10 SLAs (`W=0.0371`, `X=0.2959`, `dX=0.4820`, `BOLD=0.1030`, `C=0.1801`), reward `0.0`
- **Oracle solution integrity (`solution/solve.sh`, `solution/adapter.py`)**: Cleanly injects only the three permitted method bodies via AST boundaries, uses genuine numerical methods, and never reads `/tests/` or cheats.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps confirm both jobs executed strictly after the final edit to `tasks/bme-188-neurips-more-brain-routed-mixture/tests/phantoms.py` at `14:25:43`):

- **Oracle (`bme-188-neurips-more-brain-routed-mixture-oracle/bme-188-neurips-more-brain-route__t9sxN4e`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`40/40` passed**, `24/24` exact `O`, `elapsed_sec = 24.45`, `peak_rss_mib = 1269.2`, pooled / max-regime headrooms: `W (+22.6% / +31.6%)`, `X (+26.6% / +30.9%)`, `dX (+19.2% / +27.7%)`, `BOLD (+19.9% / +22.7%)`, `C (+25.0% / +29.2%)`.
- **NOP (`bme-188-neurips-more-brain-routed-mixture-nop/bme-188-neurips-more-brain-route__cPvZcvM`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **`3/40` passed** (`37` failures on unimplemented starter methods), `elapsed_sec = 5.68`, `peak_rss_mib = 1119.1`.

---

## 6. Final Decision

All mandatory authenticity, paper/repo grounding, anonymity, contract fairness, anti-shortcut, baseline discrimination, and native Harbor 0.28.0 receipt checks passed with **zero real defects** and score **96/100**. Approved as **`ready_for_luna`**.
