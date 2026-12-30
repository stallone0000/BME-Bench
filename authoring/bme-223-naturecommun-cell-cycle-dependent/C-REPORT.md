# Role C Independent Quality, Real-Systems & Anonymity Audit — `bme-223-naturecommun-cell-cycle-dependent`

**Verdict**: `ready_for_luna`  
**Audit Score**: `97 / 100`  
**Defects**: `0` (zero real defects)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **Metadata (`seed_spec.json`)**: `pub_year = 2025` (Nature Communications 16, 3033; DOI `10.1038/s41467-025-58245-z`), official repo `https://github.com/ucl-cssb/cin_sv`, pinned `head_sha = abf15184551167449d3770e5d84dd2122c090fbc`.
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-223-naturecommun-cell-cycle-dependent/paper.pdf`: exists and verified via `pdfinfo` as a valid 25-page PDF v1.5 (`5,826,777` bytes).
  - `authoring/bme-223-naturecommun-cell-cycle-dependent/paper.txt`: exists with `90,521` characters (`4,267` lines, well above the `14,000`-char minimum).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping from paper sections, figures, and equations (§2 Figs. 1–4, 6; §4 pp. 13–17, Eqs. 1–5) to upstream repo files (`src/breakpoint.hpp`, `src/adjacency.hpp`, `src/path.hpp`, `src/genome.hpp`, `src/cell.hpp`, `src/clone.hpp`, `src/sim_sv.cpp`, `script/abc/abc_smc_*.jl`), with clear separation between upstream biological mechanisms and synthetic Round 1 / Round 2 benchmark extensions.
- **Upstream Repo & Critical-Path Source Integration**:
  - `upstream-repo/` exists with verified `git rev-parse HEAD == abf15184551167449d3770e5d84dd2122c090fbc`.
  - `environment/path.hpp` directly integrates and adapts the upstream derivative-genome graph classes and algorithms (`class breakpoint`, `class adjacency`, `get_adjacency_ID`, `class path`, `update_path_by_adj`, `set_path_type`, `get_derivative_genome`) on the critical execution path invoked by `environment/main.cpp` prior to `infer(g)`.
  - `tests/test.sh` verifies byte-identity of `main.cpp` and `path.hpp` against `tests/clean_main.cpp` and `tests/clean_path.hpp` (confirmed identical via `cmp -s`), and Role B proved both `ctrl2a_tamper_main` and `ctrl2b_bypass_uniform` fail with reward `0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance / Infra Leaks (PASS)

- **Agent-Visible Leak Scan** (`instruction.md`, `task.toml`, `environment/**`):
  - Full case-insensitive regex scan for paper title, author names (`Bingxin`, `Winnall`, `William Cross`, `Chris Barnes`), venue (`Nature Communications`), DOIs (`10.1038`, `10.1101`, `s41467`, `574048`), preprint/code URLs (`biorxiv`, `arxiv`, `github.com`, `gitlab.com`, `ucl-cssb`, `cin_sv`, `http://`, `https://`) returned **0 matches**.
  - `environment/LICENSE` retains the MIT license text while keeping copyright/author attribution restricted to `PROVENANCE.md`.
- **Infrastructure / Local Environment Leak Scan** (entire `tasks/bme-223-naturecommun-cell-cycle-dependent/`):
  - Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `verifier.timeout_sec = 600.0`, `gpus = 0`, and **no `[verifier.environment]`** block.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Computational Systems Biology Engine**:
  - Executes C++17 derivative-genome interval-adjacency walk decomposition (`path.hpp`) coupled with three-division breakage-fusion-bridge (BFB) sister fusion, orientation-aware fold inheritance, recurrent fold rupture, and irreversible fold healing; linear acentric (`u=2`) and circular ecDNA (`u=1`) binomial segregation with irreversible extinction; diploid and nonlinear log-ratio phased copy-number assays with early/late phase switching `(e, l)` and global late-library swap bit `H`; and exact 3-probe pooled marker conservation.
  - Strictly not a generic black-box ML wrapper or offline JSONL puzzle.
- **Container & Determinism Constraints**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, caps BLAS/OpenMP/Torch threads to `2`, and runs 100% offline.
  - Memory footprint well within `<= 3 GiB`: `tests/grader.cpp` enforces child `RLIMIT_AS = 2 GiB` and `RLIMIT_FSIZE = 256 MiB`, and oracle peak Docker memory is `~425 MiB` (`445,730,816` bytes).
  - Determinism verified via fresh-process byte-identical repeat on `translocation_relay` (`13,120,552` bytes matched).

---

## 4. Anti-Shortcut, Fairness & Baseline Failure Audit (PASS)

- **Anti-Shortcut & Non-Triviality**:
  - Requires exact Bayesian marginalization over a coupled discrete graphical model scored by proper Brier loss (bridge histories, linear acentric histories, G1 circle histories, chromosome phase pairs) and division-normalized retained dosage MSE across `144,000` independent stochastic calls (`10` hidden regimes) plus `10` adversarial boundary calls.
  - `environment/CONTRACT.md` specifies the physical generative law, observation likelihoods, exact conservation equations, and scoring thresholds without leaking solver algorithms (no mention of junction trees, bucket elimination, or cutset conditioning).
- **Oracle Integrity (`solution/`)**:
  - `solution/solve.sh` concatenates `/solution/model.inc` and `/solution/marginal.inc` into `/workspace/genome.cpp`.
  - Pure C++17 standard-library implementation of exact Bayesian variable elimination with memory-budgeted recursive conditioning (`solveBranch`). Zero `/tests/` reads, zero file I/O, zero hardcoding.
- **Contract-to-Grader Fairness & Headroom**:
  - All `55 / 55` SLA ceilings in `tests/grader.cpp` match `environment/CONTRACT.md` verbatim (`0` mismatches).
  - Pooled ceilings match the exact unweighted mean of the 10 panel ceilings (`max diff = 5.0e-9`).
  - All `55 / 55` continuous SLA cells have `>= 15%` fair oracle headroom (min `15.66%` on `proximal_rupture/sla_linear`, max `25.78%` on `weak_depth/sla_bridge`, pooled `19.87%–22.14%`).
  - Zero flaky microbenchmarks (no speed score; max panel wall `3.75s` vs `100s` per-panel cap; total verifier wall `25.77s` vs `600s` timeout).
- **Wrong-Control Matrix Verified (`authoring/.../b-controls/r2_blind/logs/`)**:
  - All 8 independent wrong controls verified on disk with `reward.txt == 0.0`:
    - `ctrl1_nop`: `0.0` (`3/70`)
    - `ctrl2a_tamper_main`: `0.0` (`0/1`)
    - `ctrl2b_bypass_uniform`: `0.0` (`3/70`)
    - `ctrl3_r1_winning_strategy` (Round 1 winning strategy): `0.0` (`3/70`, fails all 11 panels + pooled)
    - `ctrl4_strong_no_healing`: `0.0` (`3/70`, fails all 11 panels + pooled)
    - `ctrl5_strong_no_phase_switch`: `0.0` (`59/70`, fails all 11 phase-pair SLAs)
    - `ctrl6_strong_decoupled_pool_win`: `0.0` (`3/70`, fails all 11 panels + pooled)
    - `ctrl7_strong_per_comp_H`: `0.0` (`59/70`, fails `multiple_chromosomes` + `pooled_sla`)

---

## 5. Ground-Truth Spot-Check (`tests/grader.cpp` vs `environment/CONTRACT.md`)

1. **Bridge Site Offset & Decreasing Centromeric Traversal**:
   - Checked `CONTRACT.md` ("offset b counts arm bases through base `after` for increasing traversal, or through base `after+1` for decreasing traversal") against `tests/grader.cpp` (`build_path_model`, lines 236–254) and `solution/model.inc` (lines 52–60). Exact agreement on all 4 cases, including proximal boundary `b1 = 0` (`after == last` for increasing in `B0`; `after == first - 1` for decreasing in `B1`).
2. **Fold Rupture Equidistant Tie-Break & Irreversible Healing**:
   - Checked `CONTRACT.md` (closest existing fold `|j - r| <= floor(L/4)`, smaller offset breaks tie, new fold at `L` ineligible at creation, healing occurs after forming short/long product) against `tests/grader.cpp` (`step_bridge`, lines 88–126) and adversarial boundary case `B3` (`L0=40M, b1=30M, q2=20, q3=50 -> L2=90M, folds={40M,50M,60M}, r3=45M`, equidistant tie cleanly resolved to `40M` and probed at base `40M`). Exact agreement with `solution/model.inc`.
3. **Exact Marker Conservation Equations**:
   - Checked `CONTRACT.md` (`x_m = V_m - U_m`, `y_m = 2 s_m1 - s_m2 - U_m`, `z_m = s_m3 - V_m`, `a = clip(sum x_m (y_m - z_m) / (2 sum x_m^2), 0, 1)`, residuals `<= 1e-6`, `a = 0` when all `x_m == 0`) against `tests/grader.cpp` (`parse_and_score`, lines 1463–1495) and boundary cases `B5` (`x_m == 0`) and `B6` (impossible `H` branch). Exact algebraic and implementation match; oracle achieves `max_cons_err = 1.07e-14`.
4. **Domain Invariants**:
   - Verified `boundary_10` (including `B2` >32-bit arm length `> 7e9` bp and `B9` max scale `C=7, M=14, W=140`) and all 10 scored panel generators respect every `CONTRACT.md` domain constraint.

---

## 6. Verified Role B Native Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)

Both trials share identical `task_checksum = 730c3b4e96f8f8b37408b8e0273e5ce7a0d2d935d594de396ab9081674e0c0fe`, and all files under `tasks/bme-223-naturecommun-cell-cycle-dependent/` were last modified before the Harbor runs (`<= 21:35:52 +0800` vs Harbor execution `21:45:40–21:47:11 +0800`):

- **Oracle** (`synth/b-verify-jobs/bme-223-naturecommun-cell-cycle-dependent-oracle/bme-223-naturecommun-cell-cycle__YHY82Wu`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `70 / 70` checks passed across all 13 hidden families (`boundary_10`, `build_and_integrity`, 10 scored panels totaling `144,000` calls + `translocation_relay` repeat, `pooled_sla`), total verifier wall `25.77s`.
- **Nop** (`synth/b-verify-jobs/bme-223-naturecommun-cell-cycle-dependent-nop/bme-223-naturecommun-cell-cycle__jGEP7VB`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `3 / 70` checks passed (`67` failed across all 12 runtime/scoring families), total verifier wall `12.88s`.

---

## 7. Final Decision

All hard-reject gates pass with zero defects. Approved as `ready_for_luna` (`score = 97`).
