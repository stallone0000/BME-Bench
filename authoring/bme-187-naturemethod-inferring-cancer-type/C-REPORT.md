# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-187-naturemethod-inferring-cancer-type` (Round 1)

**Verdict**: `ready_for_luna`  
**Score**: **95 / 100**  
**Real defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

| Check | Verified Evidence | Status |
|---|---|---|
| Publication year (`2025`–`2026`) | `seed_spec.json`: `pub_year = 2026` (*Nature Methods* 23(3), 574–584, 2026; online 17 Dec 2025; DOI `10.1038/s41592-025-02924-8`) | PASS |
| `paper.txt` (`>= 14,000` chars) | Exists (`authoring/.../paper.txt`, **125,183 bytes** / ~125K chars) | PASS |
| `paper.pdf` (valid PDF) | Exists (`authoring/.../paper.pdf`, valid PDF 1.4, **45 pages**, 25.58 MB, `%PDF-1.4`..`%%EOF` confirmed via `pdfinfo` + byte inspection) | PASS |
| `PROVENANCE.md` mapping | Maps full-text sections/equations (`Methods`, `Fig 1a–f`, `Fig 2`, `Eq 1`, `Eqs S1–S12`) to upstream repo modules (`metient/lib/u_optimizer.py`, `lib/v_optimizer.py`, `util/vertex_labeling_util.py`, `util/eval_util.py`, `util/plotting_util.py`, `util/globals.py`, `lib/migration_history_inference.py`), including Round 1 extensions (`_seeding_clusters`, `migration_edges`, serial assay conditioning) | PASS |
| `upstream-repo/` & exact `head_sha` | Exists at `authoring/.../upstream-repo/`, `git rev-parse HEAD` = `478bfbd6b530ed6b1e3752c7e93b07f2f7b16af1` (exact match to `seed_spec.json` & `PROVENANCE.md`; remote `https://github.com/morrislab/metient`) | PASS |
| Critical-path upstream integration | Immutable vendored CPU tensor code in `environment/vertex_labeling_util.py` (12,345 B prefix), `environment/v_optimizer.py` (1,048 B prefix), and `environment/pipeline.py` (1,714 B driver) executes on every cohort/patient. Enforced by exact SHA-256 prefix checks + runtime `co_code` anti-monkey-patch checks (`worker.py`), and `ctrl2_standalone_bypass == 0.0` (0/14 passed). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance / Environment Leak Check (PASS)

- **Word-boundary & regex scan across `tasks/bme-187-naturemethod-inferring-cancer-type/`** (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/test.sh`, `tests/grader.py`, `tests/worker.py`, `tests/exact_ref.cpp`, and decompressed `tests/workloads.json.gz`):
  - **Zero** paper titles, author names (`Koyyalagunta`, `Ganesh`, `Morris`), tool/repo names (`Metient`, `morrislab`), venue (`Nature`), DOI (`10.1038`, `41592`), arXiv/bioRxiv IDs (`602790`), PubMed IDs (`41407927`), or GitHub/GitLab URLs.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and **no** `[verifier.environment]`.
- **Clean task tree**: 18 regular files total (`environment/`, `solution/`, `tests/`, `instruction.md`, `task.toml`), zero symlinks, zero `__pycache__`, zero build artifacts, all 8 public file SHA-256 hashes match `PUBLIC-HANDOFF.md` verbatim.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Domain & computational depth**: Authentic computational cancer phylogenetics and metastatic migration-history inference directly grounded in the vendored upstream CPU tensor engine: clonal witness tree expansion (`U > 0.05` strict float64 cutoff), directed multigraph parsimony `(m, c, s)` with exact ancestral same-route recurrence (`temporal(A, V)`), migration-normalized negative-log genetic distance (`g`) and primary-only organotropism (`o`) rescoring, strictly convex cohort cross-entropy simplex calibration (`theta*`), greedy pair-splitting 3-marker selection (`alpha, beta, gamma`) over the full unweighted Pareto-eligible population `H`, exact 8-signature joint mass conservation (`<= 1e-5`), adaptive serial lineage-assay conditioning with correlated latent specimen quality (`0.72/0.28`) and irreversible positive-readout depletion (`0.74^r`), and cohort-wide capacity allocation (`1..20` per patient, `<= 12P` per cohort) across 5 posterior expectation arrays (`Origin`, `Seeder`, `Route`, `Carrier`, `Joint seeding`).
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2` and `PYTHONDONTWRITEBYTECODE=1`.
  - 100% offline, deterministic (`max_th_diff = 0.00e+00`, `max_prob_diff = 0.00e+00` in fresh-process repeatability test), peak RSS **656.75 MiB** (`<= 3072 MiB` budget, 78.6% headroom).
- **Oracle hygiene**: Audited all 5 files in `solution/` (`solve.sh`, `search.cpp`, `metrics.py`, `engine.py`, `compress.py`); zero `/tests/` access, zero cheating, zero hardcoded outputs.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

### Ground-Truth Spot-Checks (`tests/exact_ref.cpp`, `tests/grader.py`, `tests/worker.py`, `tests/workloads.json.gz` vs. `environment/CONTRACT.md`)

1. **Exact ancestral recurrence & witness-edge ancestry (`exact_ref.cpp` L369–405 & L598–618)**:
   - Verified `exact_recurrence_batch` uses `uint64_t` ancestor bitmasks safe for all `D = N + W <= 58 < 64`, processes nodes in topological order (`parent[i] < i`), and counts each earlier migration edge once via `triggered |= (rnodes[r] & anc[i])`.
   - Verified in `Enumerator::dfs` that `route_nodes_mask[wr] & ts.anc_mask[u]` for witness edge `(u -> sw)` is mathematically exact: the only strict ancestor of witness `w` omitted from `anc_mask[u]` is clone `u` itself, whose incoming edge `(parent[u] -> u)` ends at `z[u]` whereas witness migration `(u -> sw)` starts at `z[u] != sw`, so their directed routes can never match.
   - Verified all three branch-and-bound lower bounds (`m_lb` via exact bottom-up Sankoff DP, `c_lb = distinct_routes + missing_nonprimary_destinations + rec_cur`, `s_lb = popcount(src_mask | 1u)`) are mathematically sound under the contract guarantee that root 0 starts at site 0 and every site `0..K-1` has at least one witness.
2. **Serial assay likelihoods, marker selection & 5-array Frobenius errors (`exact_ref.cpp` L543–590, L650–682, L700–831)**:
   - Verified greedy marker selection (`select_markers`) counts unordered agreeing pairs differing at `S_i`, evaluates all `0..N-1` clones every step (allowing repeats), and breaks ties strictly to smallest index — exact match to `CONTRACT.md`.
   - Verified `compute_likelihoods` matches `CONTRACT.md` verbatim: intact `0.72` / degraded `0.28`, readout table `[[0.04, 0.95], [0.12, 0.54]]`, adaptive order `(alpha, beta, gamma)` if `y1=0` else `(alpha, gamma, beta)`, depletion `0.74^r`, and prefix weights `1/(4 * 2^t)` (`0.25, 0.125, 0.0625, 0.03125`).
   - Verified `evaluate_patient_errors` normalizes `Q_y` and `B_y` separately per prefix (`Z_Q`, `Z_B`), computes exact Frobenius sums for `Origin (d=N)`, `Seeder (d=N)`, `Route (d=K)`, `Carrier (d=N)`, `Joint seeding (d=N^2)`, and takes one `sqrt` per patient and array.
3. **Workload bank & threshold alignment (`grader.py`, `workloads.json.gz`)**:
   - Confirmed `workloads.json.gz` contains 30 scored cohorts × 24 patients = 720 patients (5 cohorts per regime across regimes 1–6), 2 interface cohorts (`P=1: N=3, K=2`; `P=2: N=30, K=7` and `N=2, K=2`), and 6 recurrence audit batches (`B` up to 96, `D` up to 58).
   - Verified all 720 scored patients satisfy every `CONTRACT.md` structural invariant (`N in 3..27`, `K in 2..7`, `W in 2..24`, `parent[0]=-1`, `parent[i]<i`, positive integer `snv`, `O[0]=0`, `O[1:]>0`, `sum(O)=1`, every site & terminal clone has `>= 1` witness), plus `U == 0.05` boundary stress (464 exact `0.05` entries, 949 near-below, 337 near-above).
   - Verified all thresholds (`POOLED_MAX = [0.142, 0.0915, 0.135, 0.113, 0.0915]`, `REGIME_B = [0.142, 0.0915, 0.170, 0.113, 0.0915]`, `REGIME_A = {1:1.25, 2:1.23, 3:1.23, 4:1.27, 5:1.05, 6:1.20}`, `THETA_TOL=1e-4`, `SIG_TOL=1e-5`, `SCORE_TOL=1e-7`, `PROB_TOL=1e-7`, `REPEAT_TOL=1e-7`, `1..20` per patient, `<= 12P` cohort total, `480s/60s/600s`, `3 GiB`, `4 MiB`) match `CONTRACT.md` verbatim.
   - `CONTRACT.md` specifies the problem, scoring laws, and acceptance criteria cleanly without leaking closed-form solver recipes.

---

## 5. Verified Native Harbor 0.28.0 Receipts & Round 1 Control Matrix (PASS)

### Native Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)

Both Harbor jobs ran against the exact current `tasks/bme-187-naturemethod-inferring-cancer-type` tree (`task_checksum = 0f7a5c5e7f01d732b6faa01a1530b2b553a776d75e515522a5d44acd760c6e65`; zero task files modified after `2026-12-30 17:09:46 +08`):

- **Oracle** (`synth/b-verify-jobs/bme-187-naturemethod-inferring-cancer-type-oracle/bme-187-naturemethod-inferring-c__FSoDAZD`):
  - `verifier/reward.txt` = **`1.0`** (`37/37` cases passed across all 13 verifier families), `exception_info = null`, `reward_valid = true`.
  - Runtime: `worker_elapsed_sec = 126.60s / 480s`, `total_verify_sec = 135.73s / 600s` (**4.42×** timeout margin).
  - Memory & JSON: `peak_rss_mib = 656.75 MiB / 3072 MiB`, `compact_json_bytes = 1,020,183 B / 4,194,304 B`.
  - Precision & determinism: `max_theta_err = 5.12e-07 <= 1e-4`, `max_sig_err = 1.11e-07 <= 1e-5`, `max_score_err = 1.78e-15 <= 1e-7`, fresh-process repeatability diff = `0.00e+00` (`4.66s`).
  - **Fair Oracle Headroom** (all `>= 15%` required):
    - Pooled SLAs: Origin **+25.99%** (`0.10510 <= 0.142`), Seeder **+27.16%** (`0.06665 <= 0.0915`), Route **+28.09%** (`0.09708 <= 0.135`), Carrier **+26.46%** (`0.08310 <= 0.113`), Joint seeding **+23.13%** (`0.07034 <= 0.0915`).
    - Regime Risks (`<= 1.0`): R1 **+27.08%** (`0.7292`), R2 **+30.79%** (`0.6921`), R3 **+26.84%** (`0.7316`), R4 **+28.81%** (`0.7119`), R5 **+20.70%** (`0.7930`), R6 **+21.64%** (`0.7836`).
- **Nop** (`synth/b-verify-jobs/bme-187-naturemethod-inferring-cancer-type-nop/bme-187-naturemethod-inferring-c__jcUZsBE`):
  - `verifier/reward.txt` = **`0.0`** (`1/14` passed — fails cleanly on `NotImplementedError` in `vertex_labeling_util.temporal`), `exception_info = null`, `reward_valid = true`.

### Verified Round 1 Wrong-Control Discrimination Matrix (`authoring/.../b-controls/r1/logs_v2/`)

All 7 Round 1 controls executed between `17:14:22` and `17:17:09 +08` against the exact frozen Round 1 `/tests/test.sh` and `tests/workloads.json.gz` (verified by identical `max_theta_err = 5.1174500e-07` on `r0_winner` matching Harbor `oracle` `5.1174501e-07`):

| Control | Description | Passed | Failed Regimes (`risk > 1`) | Pooled `[O, S, R, C, J]` | Max Regime Risk | Reward |
|---|---|---:|---|---|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | 1 / 14 | Blocked (`NotImplementedError`) | N/A | N/A | **0.0** |
| `ctrl2_standalone_bypass` | Modifies `pipeline.py` to bypass upstream scoring | 0 / 14 | Blocked (SHA-256 + execution fail) | N/A | N/A | **0.0** |
| `ctrl3_topk_q` | **Strong classical baseline**: exact `temporal`/`H`/`theta*`/8-sig conservation, top-k by `Q` + entropy-proportional allocation | 26 / 37 | **All 6 / 6** (`2.69–3.43`) + all 5 pooled | `[0.3611, 0.2109, 0.5806, 0.3081, 0.1667]` | **3.4319** | **0.0** |
| `ctrl4_strong_kkt_t0` | **Strong baseline**: exact KKT marginal optimizer ignoring serial assays (`t > 0`) | 26 / 37 | **All 6 / 6** (`1.29–1.54`) + all 5 pooled | `[0.1785, 0.1023, 0.2790, 0.1425, 0.0940]` | **1.5360** | **0.0** |
| `ctrl5_strong_kkt_indep` | **Strong baseline**: exact KKT optimizer ignoring correlated quality / cross-signature coupling | 26 / 37 | **All 6 / 6** (`1.42–1.59`) + all 5 pooled | `[0.2204, 0.1290, 0.1847, 0.1832, 0.1111]` | **1.5906** | **0.0** |
| `ctrl6_strong_kkt_eq12` | **Strong ablation**: full-assay KKT optimizer with fixed 12/patient cap (no shared `12P` allocation) | 36 / 37 | 0 / 6 (fails Pooled Route `0.1377 > 0.135`) | `[0.1230, 0.0769, 0.1377, 0.0979, 0.0786]` | 0.9594 | **0.0** |
| `ctrl7_archived_r0_winner` | **Archived Round 0 `gpt-6.2-sol medium` winner** | 24 / 37 | **All 6 / 6** (`1.60–1.84`) + all 5 pooled + 8-sig (`0.408`) + interface | `[0.2295, 0.1603, 0.2591, 0.1984, 0.1484]` | **1.8366** | **0.0** |

---

## 6. Minor Non-Blocking Administrative Notes (-5 pts)

- Role B's `B-REPORT.md` and `B-STATUS.json` remained at their Round 0 snapshot (`15:12 +08`), and temporary Docker tag `bmebench-b-bme-187-naturemethod-inferring-cancer-type:verify` was not removed after `run_controls.sh` completed at `17:17:09 +08`. However, Role C directly audited and verified all Round 1 verifier code (`tests/*`), native Harbor 0.28.0 `oracle=1.0` & `nop=0.0` receipts, and all 7 Round 1 wrong-control results in `b-controls/r1/logs_v2/` on disk, confirming zero technical, scientific, fairness, or anonymity defects. Under the fast-convergence rule, the task is immediately approved (`ready_for_luna`).
