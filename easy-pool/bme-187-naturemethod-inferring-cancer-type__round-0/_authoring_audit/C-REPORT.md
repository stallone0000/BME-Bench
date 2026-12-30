# Role C Independent Audit Report — `bme-187-naturemethod-inferring-cancer-type`

- **Verdict**: `ready_for_luna`
- **Score**: `96 / 100`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only, `gpus = 0`)
- **Defects**: `0` (previous `needs_b_repair` fully resolved by Role B's independent hidden test suite, 5-control discrimination matrix, and native Harbor 0.28.0 `oracle`/`nop` receipts)

---

## 1. Full-Text 2025–2026 Paper + Official Repo Verification (PASS)

- **Metadata (`seed_spec.json`)**: `pub_year = 2026`, *Nature Methods* 23(3), 574–584 (2026), DOI `10.1038/s41592-025-02924-8`, official repo `https://github.com/morrislab/metient`, `head_sha = 478bfbd6b530ed6b1e3752c7e93b07f2f7b16af1`.
- **Full-text paper on disk**:
  - `authoring/bme-187-naturemethod-inferring-cancer-type/paper.pdf`: Valid 45-page PDF (`25,582,729` bytes, PDF 1.4, verified via `pdfinfo`).
  - `authoring/bme-187-naturemethod-inferring-cancer-type/paper.txt`: Exists (`125,183` bytes, well above the `14,000`-char minimum).
- **Official upstream repository on disk**:
  - `authoring/bme-187-naturemethod-inferring-cancer-type/upstream-repo/`: Exists with exact `git rev-parse HEAD` == `478bfbd6b530ed6b1e3752c7e93b07f2f7b16af1`.
  - `UPSTREAM-LICENSE` (MIT License) is preserved alongside `PROVENANCE.md` in `authoring/`.
- **Provenance mapping (`PROVENANCE.md`)**: Concrete mapping of paper sections/figures/equations (Methods, Eq 1, Eqs S1–S12, Fig 1a–f, Fig 2, Fig S7, Supplement A/B/D) to upstream files (`lib/u_optimizer.py`, `lib/projection.py`, `lib/v_optimizer.py`, `lib/polytomy_resolver.py`, `lib/migration_history_inference.py`, `util/vertex_labeling_util.py`, `util/eval_util.py`, `util/plotting_util.py`, `util/globals.py`).
- **Substantive critical-path integration**:
  - `environment/vertex_labeling_util.py` vendors dense CPU routines from `metient/util/vertex_labeling_util.py`, `globals.py`, and `eval_util.py` (`MigrationHistoryNode*`, `get_leaf_labels_from_U`, `full_adj_matrix_using_inferred_observed_clones`, `migration_number`, `seeding_site_number`, `comigration_number_approximation`, `genetic_distance_score`, `organotropism_score`, `path_matrix_dense`, `pareto_front`, `stable_softmax`).
  - `environment/v_optimizer.py` vendors `filter_batch_pareto` from `metient/lib/v_optimizer.py`.
  - `environment/pipeline.py` directly invokes both modules for tree witness expansion and 5-metric scoring; `tests/grader.py` enforces exact SHA-256 hashes of `pipeline.py` (`1,714` B), `v_optimizer.py` prefix (`1,048` B), and `vertex_labeling_util.py` prefix (`12,345` B) plus module identity binding (`pipeline.v_optimizer is v_optimizer` and `pipeline.vu is vu`). Role B verified `ctrl2_standalone_bypass == 0.0` (7/32 passed).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Case-insensitive full-tree grep across `tasks/bme-187-naturemethod-inferring-cancer-type/`**:
  - Zero occurrences of paper title, authors (`Koyyalagunta`, `Ganesh`, `Quaid`, `Morris`), tool name (`Metient`), venue (`Nature Methods`), DOI (`10.1038/s41592...`), PubMed/bioRxiv IDs (`41407927`, `602790`), or GitHub/GitLab URLs.
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua`, `hf-mirror`).
- **`task.toml`**: Verified `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Scientific authenticity**: Genuine computational cancer phylogenetics and metastatic migration-history inference combining clonal tree witness expansion (`U > 0.05`), exact Pareto-optimal enumeration over `(m, c, s)` with directed ancestral temporal recurrence, biological rescoring (genetic distance `g` and primary organotropism `o`), strictly convex cohort-shared simplex cross-entropy calibration `theta*`, and 6-history marginal uncertainty compression over four biomedical posterior summaries (Origin, Seeding clone, Route, Clone-to-destination). Neither a stdin/stdout JSONL puzzle nor a generic black-box `model.fit()` wrapper.
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets deterministic thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, overridden to `1` during candidate execution per `CONTRACT.md`), and needs no GPU (`gpus = 0`, no `docker-compose.yaml`).
  - No `tests/Dockerfile`, no stray temporary images/containers, 100% offline deterministic (`theta_diff = 0.0`, `max_marginal_diff = 0.0` across fresh processes), peak RSS `573.25 MiB` (`<= 3 GiB` limit, 81.3% headroom), compact JSON `206,162` bytes (`<= 4 MiB` limit, 95.1% headroom).
- **Oracle hygiene (`solution/`)**: `solve.sh` compiles `search.cpp` to `/workspace/expand` and replaces only the stubs from `def temporal(` and `def infer(` onward using `metrics.py`, `engine.py`, and `compress.py`. Zero `/tests/` references or cheating.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)

- **Anti-shortcut & contract clarity**: Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem; requires exact combinatorial Pareto enumeration up to `N=30, K=7, W=28`, exact ancestral recurrence counting, coupled cohort-level calibration, and 6-history joint marginal approximation. `CONTRACT.md` specifies all coordinates, tolerances, formulas, and thresholds cleanly without leaking algorithm recipes.
- **Oracle headroom (`>= 15%` required on all continuous metrics)**:
  - Pooled Origin Error: `0.041581 <= 0.0660` (**+37.00%** headroom)
  - Pooled Seeding Clone Error: `0.027080 <= 0.0430` (**+37.02%** headroom)
  - Pooled Route Error: `0.023206 <= 0.0570` (**+59.29%** headroom)
  - Pooled Clone-to-Destination Error: `0.024905 <= 0.0435` (**+42.75%** headroom)
  - Max Cohort Risk ($L_8$): `0.575936 <= 1.0000` (**+42.41%** headroom)
- **Verified control discrimination (`authoring/.../b-controls/results/`)**:
  - `ctrl1_nop`: `reward = 0.0` (`1/10`, `NotImplementedError`).
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`7/32`, fails SHA-256 prefix & all scored regimes).
  - `ctrl3_decoupled_naive`: `reward = 0.0` (`10/32`, fails F1–F7 and boundary calibration).
  - `ctrl4_strong_top6_map` (genuinely competent baseline: exact `temporal` 8/8, exact Pareto `H_p`, exact `theta*`, exact `Q_p`, Top-6 MAP renormalized): `reward = 0.0` (`19/32`, fails all 6 scored cohort regimes F1–F6, pooled `[0.3591, 0.2242, 0.5243, 0.3035]`, Max Cohort Risk `6.7955 > 1.0`).
  - `ctrl5_strong_kmedoids` (genuinely competent baseline: exact `temporal` 8/8, exact Pareto `H_p`, exact `theta*`, exact `Q_p`, weighted 6-medoid Voronoi quantization on the joint 4-measurement space): `reward = 0.0` (`19/32`, fails all 6 scored cohort regimes F1–F6, pooled `[0.2148, 0.1659, 0.1062, 0.2028]`, Max Cohort Risk `4.0411 > 1.0`).

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Directly inspected Role B's native Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-187-naturemethod-inferring-cancer-type-oracle/bme-187-naturemethod-inferring-c__2sNcjdj`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info = null`, `reward_valid = true`, `verifier_result.rewards.reward = 1.0`, `task_checksum = d4e6d396e84223d3f3fa65ac5832b8896561b0e46c223c3250549c49310faed6`
  - `verifier/results.json`: `32/32` passed across all 8 hidden families (`F1`–`F8`); `elapsed_sec = 2.703 s`, `wall_sec = 4.046 s`, verifier duration `6.99 s` (`85.8x` below `600 s` verifier timeout), total job `22.5 s`.
- **Nop (`bme-187-naturemethod-inferring-cancer-type-nop/bme-187-naturemethod-inferring-c__gh8mAsE`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info = null`, `reward_valid = true`, `verifier_result.rewards.reward = 0.0`, identical `task_checksum`.
  - `verifier/results.json`: `1/10` passed (`NotImplementedError` caught cleanly).
- Confirmed all file modification timestamps inside `tasks/bme-187-naturemethod-inferring-cancer-type/` predate both Harbor runs (no post-verification drift).

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **`tests/exact_engine.cpp` branch-and-bound & recurrence soundness**:
   - Verified `dp_single` constructs a valid single-source labeling with `(m_single, K-1, 1)` and zero recurrences; since every valid history on trees with witnesses at all sites has `c >= K-1` and `s >= 1`, pruning `m_lb > m_single` is 100% sound.
   - Verified `s_lb = popcount(seed_mask | 1u)`, `c_lb = popcount(route_mask) + missing_dests + popcount(already_rec)`, and `eval_history`'s bitmask computation `cm & A_r` count each recurring earlier clone migration edge once across both clone and witness strict descendants, fitting cleanly within `uint32_t` (`N <= 30`) and `uint64_t` (`K^2 <= 49`).
2. **`tests/grader.py` contract alignment**:
   - Confirmed exact SHA-256 constants match starter `pipeline.py`, `v_optimizer.py[:1048]`, and `vertex_labeling_util.py[:12345]`.
   - Confirmed calibration objective `0.04 ||theta||_2^2 + mean_p [ -sum R(h) ln P(theta·x)(h) ]` with multiplicity grouping, reference `Q = P(3 theta*·x + 2g + o)`, four measurement expectations and divisors `(N, N, K, N)`, pooled limits `[0.066, 0.043, 0.057, 0.0435]`, and $L_8$ cohort risk scales `[0.096, 0.064, 0.110, 0.062]` match `CONTRACT.md` verbatim.
3. **`tests/workloads.py` invariant validation (executed offline in base image)**:
   - Verified all `12 x 24 = 288` scored patients satisfy `N in [16, 30]`, `K in [2, 7]`, `W in [7, 22]`, topological parent order, positive integer `snv[1:]`, valid simplex `O` with `O[0] = 0`, and witness presence for every site and every leaf.
   - Minor non-blocking notes: (a) in `boundary_max_P2_N30_K7_W28_p1`, post-hoc insertion of `U = 0.05` / `0.05 - 1e-12` noise entries makes rows 1–6 sum to `1.05`, which is harmless because `pipeline.expand` strictly thresholds `U > 0.05` and candidates never receive `U`; (b) in `rec_parallel_incomparable`, site 1 has no witness leaf, which is harmless because that case only audits `temporal(A, V)` directly on `(A, V)`. Neither can cause unfairness or false negatives.

---

## Final Decision

All mandatory authenticity, grounding, anonymity, fairness, discrimination, and Harbor 0.28.0 verification gates pass with zero real defects (`96 / 100`). Approved as **`ready_for_luna`**.
