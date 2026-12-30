# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-187-naturemethod-inferring-cancer-type` (Round 2)

**Verdict**: `ready_for_luna`  
**Score**: **98 / 100**  
**Real defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

| Check | Verified Evidence | Status |
|---|---|---|
| Publication year (`2025`–`2026`) | `seed_spec.json`: `pub_year = 2026` (*Nature Methods* 23(3), 574–584, 2026; online 17 Dec 2025; DOI `10.1038/s41592-025-02924-8`) | PASS |
| `paper.txt` (`>= 14,000` chars) | Exists (`authoring/.../paper.txt`, **125,183 bytes** / 5,401 lines) | PASS |
| `paper.pdf` (valid PDF) | Exists (`authoring/.../paper.pdf`, valid `%PDF-1.4`, **45 pages**, 25.58 MB, verified via `pdfinfo` + header check) | PASS |
| `PROVENANCE.md` mapping | Maps full-text sections, figures, and equations (`Methods`, `Fig 1a–f`, `Fig 2`, `Eq 1`, `Eqs S1–S12`) to upstream repo modules (`metient/lib/u_optimizer.py`, `lib/v_optimizer.py`, `util/vertex_labeling_util.py`, `util/eval_util.py`, `util/plotting_util.py`, `util/globals.py`, `lib/migration_history_inference.py`), including Round 1 & Round 2 research extensions | PASS |
| `upstream-repo/` & exact `head_sha` | Exists at `authoring/.../upstream-repo/`, `git rev-parse HEAD` = `478bfbd6b530ed6b1e3752c7e93b07f2f7b16af1` (exact match to `seed_spec.json` & `PROVENANCE.md`; origin `https://github.com/morrislab/metient`) | PASS |
| Critical-path upstream integration | Immutable vendored CPU tensor modules in `environment/vertex_labeling_util.py` (12,345 B prefix, SHA-256 `041a846c...ffc50`), `environment/v_optimizer.py` (1,048 B prefix, SHA-256 `601062f6...8bfc`), and `environment/pipeline.py` (SHA-256 `a863dfd2...a23`) execute on every cohort/patient. Enforced by SHA-256 prefix verification, runtime call-counting wrappers + anti-monkeypatch checks (`tests/worker.py`), and `ctrl2_standalone_bypass == 0.0` (17/62 passed). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance / Environment Leak Check (PASS)

- **Full-tree regex scan across `tasks/bme-187-naturemethod-inferring-cancer-type/`** (all 20 files including decompressed `tests/hidden_inputs.json.gz` and `tests/truth_meta.json.gz`):
  - **Zero** paper title, author names (`Koyyalagunta`, `Ganesh`, `Morris`), tool/repo names (`Metient`, `morrislab`), venue (`Nature Methods`), DOI (`10.1038`, `s41592`), bioRxiv/arXiv IDs (`602790`), PubMed IDs (`41407927`), or GitHub/GitLab URLs in agent-visible files (`instruction.md`, `task.toml`, `environment/**`) or hidden archives.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`) anywhere in `tasks/bme-187-naturemethod-inferring-cancer-type/`.
  - **Anonymous GZIP headers**: Both `hidden_inputs.json.gz` and `truth_meta.json.gz` verified to have `flg=0x00, mtime=0, has_fname=False`.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no** `[verifier.environment]`.
- **Manifest & hygiene**: All 8 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte; task tree contains 20 regular files with zero symlinks, zero `__pycache__`, and zero build artifacts.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic computational cancer phylogenetics & lineage-tracing inference**: Grounded directly in the vendored upstream CPU tensor engine (`MigrationHistoryNode`, `full_adj_matrix_using_inferred_observed_clones`, `migration_number`, `comigration_number_approximation`, `seeding_site_number`, `genetic_distance_score`, `organotropism_score`, `path_matrix_dense`, `pareto_front`, `stable_softmax`, `filter_batch_pareto`):
  - Exact clonal witness expansion (`U > 0.05` strict float64 cutoff), directed migration multigraph parsimony `(m, c, s)` with exact ancestral same-route recurrence (`temporal(A, V)`), migration-normalized genetic branch-length and primary-only organotropism priors, strictly convex cohort cross-entropy calibration on the probability simplex (`theta*`), greedy pair-splitting 5-marker selection across paired seeding (`alpha, beta, gamma`) and origin (`delta, epsilon`) panels over the full unweighted Pareto-eligible population `H`, separate 8-row and 4-column signature marginal conservation (`<= 1e-5`) leaving the 8×4 joint coupling undetermined, adaptive 5-step serial readout conditioning with latent specimen degradation (`0.72/0.28`, irreversible positive/negative transitions) and bit/outcome-dependent depletion (`0.80/0.98 × 0.94^x`), separate normalizers `Z_y(B)` vs `Z_y(Q)`, and cohort-wide sparse archive compression (`1..20` per patient, `<= 12P` per cohort) graded on 5 posterior Frobenius errors plus 28-branch log-odds forecasts (`t = 2..4`).
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2` and `PYTHONDONTWRITEBYTECODE=1`.
  - 100% offline, deterministic (`0.00e+00` repeatability diff in fresh process), peak RSS **612.56 MiB** (`<= 3072 MiB` budget, 80.0% headroom).
- **Oracle hygiene**: Audited all 6 files in `solution/` (`solve.sh`, `metrics.py`, `engine.py`, `compress.py`, `search.cpp`, `transport.cpp`); zero `/tests/` references, zero cheating, zero hardcoded answers.

---

## 4. Anti-Shortcut, Fairness & Independent Ground-Truth Spot-Checks (PASS)

### Fairness & Anti-Shortcut Review
- `CONTRACT.md` unambiguously defines every input schema, coordinate convention, strict `U > 0.05` witness rule, recurrence rule, Pareto eligibility (`|H| <= 12,000`), calibration objective, greedy marker selection & tie-breaks, 5-step adaptive degradation/depletion readout process, all 6 error formulas, all 6 pooled maxima, all 6 `L_12` regime risks, and all resource/serialization tolerances—without leaking any closed-form solver or archive-compression recipe.
- Not a tiny exact-output puzzle or self-certifiable convex KKT problem: constructing a sparse integer-supported archive of `<= 12P` eligible histories across 24 patients that simultaneously satisfies 8+4 signature marginals and minimizes coupled nonlinear 63-prefix posterior and 28-prefix log-odds forecast errors under separate normalizers is a genuinely hard non-convex discrete/combinatorial optimization problem.

### Independent Ground-Truth Spot-Checks (`tests/verifier.py`, `tests/pareto_enum.c`, `tests/worker.py`, `tests/*.json.gz` vs. `CONTRACT.md`)

1. **Structural invariants across all 723 hidden patients (`720` scored + `3` interface)**:
   - Verified 30 scored cohorts × 24 patients = 720 patients (5 cohorts per regime across regimes 1–6), `2 <= N <= 29`, `2 <= K <= 7`, `1 <= W <= 26`, `max |H| = 7,680 <= 12,000`, `max pf_cnt = 8 << MAX_PF (64)`, valid `parent` topological order, positive integer `snv`, nonnegative `U` rows summing to `1.0`, `O[0] = 0` with positive `O[1:]` summing to `1.0`, every site and every terminal clone witnessed, plus `U` threshold stress probes (`702` exact `0.05`, `702` in `[0.0499, 0.05)`, `701` in `(0.05, 0.0501]`).
2. **Independent exact recurrence check (`8` batches, `301` labelings)**:
   - Independently recomputed strict descendant sets and same-route ancestral recurrence counts on all 8 `recurrence_audits` batches in `hidden_inputs.json.gz`; **301 / 301** labelings match `truth_meta.json.gz` with 0 discrepancy.
3. **Independent 5-readout path-sum likelihood & brute-force `K^(N-1)` cross-check**:
   - Independently enumerated all `2^(t+1)` quality trajectories (`intact/degraded`) for all 63 prefixes × 32 joint signatures directly from `CONTRACT.md` (verifying partition of unity `< 1e-14` at every epoch `t = 0..5`).
   - Independently brute-force enumerated all `K^(N-1)` assignments on `interface[0]` (`P=1, N=10, K=2`, 512 assignments) and `interface[1][0]` (`N=2, K=2`, zero-count tie-break): exact match on Pareto front, `H_size`, `seed_markers` (`[4, 5, 0]` and `[0, 0, 0]`), `orig_markers` (`[[0, 0], [0, 0]]`), simplex-boundary `theta* = [1.0, 0.0, 0.0]` (`KKT err = 0.00e+00`), `row_Q` (`max diff = 2.8e-17`), `col_Q` (`1.1e-16`), and `fc_Q` (`8.9e-16`).
4. **Branch-and-bound soundness (`tests/pareto_enum.c`) & threshold alignment (`tests/verifier.py`)**:
   - Verified `s = 1` upper-bound theorem (`(m_s1, K-1, 1)` is always achievable with `rec = 0`, bounding `m_upper = m_s1`), verified `c_lb = popcnt(rm) + rec + missing_nonprimary_dests` and `s_lb = max(1, popcnt(sm))` are sound lower bounds, and verified all constants in `verifier.py` (`POOLED_MAX`, `REGIME_B`, `REGIME_A`, divisors `d`, tolerances, budgets) match `CONTRACT.md` verbatim.

---

## 5. Verified Native Harbor 0.28.0 Receipts & Round 2 Wrong-Control Matrix (PASS)

### Native Harbor 0.28.0 Receipts (Verified on Disk — No Redundant Re-Run Needed)

Both Harbor jobs ran against the exact current `tasks/bme-187-naturemethod-inferring-cancer-type` tree (`task_checksum = f579397a0250dc2b31c948bbf436d7967e14997d81114956f722dbe0bbdaacee`; latest task mtime `2026-12-30 18:37:28 +08`, Harbor runs completed `18:38:14` & `18:38:38 +08`):

- **Oracle** (`synth/b-verify-jobs/bme-187-naturemethod-inferring-cancer-type-oracle/bme-187-naturemethod-inferring-c__s4okifj`):
  - `verifier/reward.txt` = **`1.0`**, `exception_info = null`, **`62 / 62`** cases passed across all 12 verifier families.
  - Runtime & resources: `main_elapsed_sec = 21.265 s / 480 s`, `repeat_elapsed_sec = 2.944 s / 60 s`, total verifier `~27 s / 600 s` (**22×** timeout margin), `overall_peak_rss_mib = 612.56 MiB / 3072 MiB`, `json_bytes = 963,336 B / 4,194,304 B`.
  - Numerical precision: `max_theta_err = 5.28e-07 <= 1e-4`, `max_marginal_err = 4.34e-07 <= 1e-5`, `max_score_err = 2.66e-15 <= 1e-7`.
  - **Fair Oracle Headroom (all `>= 15%` required)**:
    - Pooled SLAs: Origin **+33.83%** (`0.1442 <= 0.218`), Seeder **+38.09%** (`0.0904 <= 0.146`), Route **+16.22%** (`0.2220 <= 0.265`), Carrier **+27.36%** (`0.1293 <= 0.178`), Panel linkage **+29.89%** (`0.3400 <= 0.485`), Forecast **+28.37%** (`0.3811 <= 0.532`).
    - Regime Risks (`<= 1.0`): R1 **+32.18%** (`0.6782`), R2 **+22.91%** (`0.7709`), R3 **+28.62%** (`0.7138`), R4 **+32.26%** (`0.6774`), R5 **+22.02%** (`0.7798`), R6 **+31.25%** (`0.6875`).
- **Nop** (`synth/b-verify-jobs/bme-187-naturemethod-inferring-cancer-type-nop/bme-187-naturemethod-inferring-c__qDterh2`):
  - `verifier/reward.txt` = **`0.0`**, `exception_info = null`, `4 / 16` passed (fails cleanly on `NotImplementedError`).

### Verified Round 2 Wrong-Control Discrimination Matrix (`authoring/.../b-controls-r2/logs/`)

All 7 Round 2 wrong controls verified directly from on-disk `results.json` logs:

| Control | Description | Pass / Total | Failed Axes / Regimes | Reward |
|---|---|---:|---|---:|
| `ctrl1_nop` | Untouched starter stubs | 4 / 16 | Fails cleanly on `NotImplementedError` | **0.0** |
| `ctrl2_standalone_bypass` | Modifies `pipeline.py` & bypasses upstream engine | 17 / 62 | Fails `pipeline_py_unchanged` + all interface/scored cohorts | **0.0** |
| `ctrl3_decoupled_no_temporal` | Zero recurrence + top-12 `Q` ignoring marginals | 12 / 62 | Fails 6/8 recurrence audits + all interface/scored cohorts | **0.0** |
| `ctrl4_strong_competent_baseline` | Exact `temporal`/`H`/`theta*`/8+4 LP marginals + top-`Q` cells (fixed-12, mode rep, KL weights) | 51 / 62 | Fails **5/6 pooled axes** (`1.050–1.715`) & **all 6/6 regimes** (`1.240–1.485`) | **0.0** |
| `ctrl5_strong_competent_centroid` | Exact `temporal`/`H`/`theta*`/8+4 LP marginals + exact intra-cell centroid reps | 51 / 62 | Fails **5/6 pooled axes** (`1.026–1.517`) & **all 6/6 regimes** (`1.112–1.368`) | **0.0** |
| `ctrl6_r1_winner` | **Archived Round 1 winning strategy** (`a-controls/r1_winner/`) | 19 / 62 | Fails `interface_cohort_1_P2` & **all 30/30 scored cohorts** on Round 2 coupled origin-signature marginals | **0.0** |
| `ctrl7_strong_cohort_alloc_kl` | Exact `temporal`/`H`/`theta*`/8+4 LP marginals + centroid reps + KL weights + **greedy cohort 288 allocation** | 51 / 62 | Fails **5/6 pooled axes** (`1.020–1.517`) & **all 6/6 regimes** (`1.110–1.360`) | **0.0** |

---

## 6. Final Verdict

Zero real defects found across paper/repo grounding, upstream critical-path authenticity, anonymity, fairness, mathematical ground truth, native Harbor 0.28.0 receipts (`oracle = 1.0`, `nop = 0.0`), oracle headroom (`16.2%–38.1%`), and strong-baseline / Round 1 winner discrimination (`7/7` controls fail `0.0`). Approved immediately as **`ready_for_luna`** (**98 / 100**).
