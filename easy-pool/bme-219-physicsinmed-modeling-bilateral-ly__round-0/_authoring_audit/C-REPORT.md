# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-219-physicsinmed-modeling-bilateral-ly`

**Verdict:** **`ready_for_luna`** | **Audit Score:** **`95 / 100`** | **Defects:** **`0`**

All mandatory Role C hard-reject gates pass with zero defects: 2026 full-text paper + verified upstream `lycosystem/lymph` (`14f85757f5fbbcd8fdcf7c46496a6f0a9d5c39b4`) source-code integration on the critical execution path, completely clean Day-1 anonymity and local-environment hygiene, genuine BME probabilistic lymphatic drainage + robust partial-volume inverse radiotherapy planning authenticity, strong non-trivial baseline discrimination (`strong_competent` fails `0.0` across 13/15 families / all 12 hidden regimes), verified native Harbor 0.28.0 receipts (`oracle = 1.0`, `nop = 0.0`, `exception_info = null`), and independently confirmed ground-truth mathematics across all 491 hidden cases.

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding Audit

| Check | Status | Verified Evidence |
|---|---|---|
| Publication year (`2025` or `2026`) | PASS | `seed_spec.json`: `pub_year = 2026` (*Physics in Medicine & Biology*, DOI `10.1088/1361-6560/ae36e2`, arXiv `2509.24911`). |
| Full-text `paper.txt` (>= 14,000 chars) | PASS | `authoring/.../paper.txt` exists on disk: **246,617 bytes** (`17.6×` minimum), verified header matches paper title and authors. |
| Valid `paper.pdf` | PASS | `authoring/.../paper.pdf` exists on disk: valid PDF 1.7, **172 pages**, **10,928,884 bytes**. |
| `PROVENANCE.md` section/eq -> repo mapping | PASS | Maps §§2, 3.1–3.3.4, 4.1–4.4, 5.3–5.4, Fig. 2, Eqs. (1)–(13), Apps A–P directly to `src/lymph/graph.py`, `utils.py`, `modalities.py`, `matrix.py`, `models/unilateral.py`, `models/bilateral.py`. |
| `upstream-repo/` & exact `head_sha` | PASS | `git -C upstream-repo rev-parse HEAD` == `14f85757f5fbbcd8fdcf7c46496a6f0a9d5c39b4` (exact match to `seed_spec.json` and `PROVENANCE.md`). |
| Substantive source integration on critical path | PASS | Verified upstream classes/functions in `environment/graph.py`, `modalities.py`, `unilateral.py`, `bilateral.py` (`comp_transition_tensor`, `AbstractNode.comp_obs_prob`, `LymphNodeLevel.comp_bayes_net_prob`, `Edge.transition_tensor`, `Modality.compute_confusion_matrix`, `Unilateral.state_dist`, `Bilateral.posterior_state_dist`). Enforced via SHA-256 immutable digests, live bytecode checks, and runtime call-tracing hooks; `standalone_bypass` confirmed **`0.0`** (`33/590`). |

---

## 2. Day-1 Anonymity & Environment Hygiene Audit

| Check | Status | Verified Evidence |
|---|---|---|
| Zero paper/author/venue/DOI/arXiv/URL leaks in agent-visible surface | PASS | Scanned `instruction.md`, `task.toml`, and all files under `environment/**` (no task-root `README.md`). Zero matches for paper title, author surnames, venue, DOI, arXiv ID, GitHub/GitLab URLs, or `lycosystem`. Only standard anatomical terminology (`lymphatic system`, `LymphNodeLevel`, `LNL`) appears in `environment/graph.py`. Required MIT attribution is isolated in `tests/NOTICE` outside the agent workspace. |
| Zero local usernames, hostnames, internal paths, or domestic mirrors in `tasks/.../` | PASS | Scanned entire `tasks/bme-219-physicsinmed-modeling-bilateral-ly/` for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`: **0 matches**. |
| `task.toml` compliance | PASS | `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`, `cpus = 2`, `memory_mb = 4096`, `timeout_sec = 600.0`, no `[verifier.environment]` block. |

---

## 3. Real-BME-Systems Authenticity & Container Audit

- **Domain authenticity**: Genuine biomedical engineering workflow combining an upstream binary Bayesian lymphatic drainage network (4 ipsilateral + 4 contralateral neck levels, noisy-OR spread, dual incomplete/discordant diagnostic modalities, paired posterior parameter draws, exact joint geographic-miss distribution over all 256 coverage masks) with robust 3-setup elective nodal radiotherapy inverse planning under non-convex 8-of-12 partial-volume OAR sparing, cord/hotspot/prescription hard limits, and credible risk bounds (`q975 < tau`). Not an offline JSONL puzzle or black-box `model.fit()` wrapper.
- **Docker & runtime hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, executes 100% offline deterministically, and stays far below resource limits (`peak_rss = 86.52 MiB << 3 GiB`, `avg_cores = 0.80 <= 2.35`).
- **Oracle cleanliness**: Inspected `solution/solve.sh`, `solution/infer.inc`, `solution/assess.inc`, and `solution/planning.py`. Zero `/tests/` references, zero cheating, zero mutation of immutable file prefixes.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Non-triviality & anti-shortcut**: Coupled combinatorial mask selection (`K` vs `K+1`) and non-convex order-statistic sparing (`mean` of 8 lowest out of 12 worst-setup subregion doses) prevent trivial convex LP or static-mask shortcuts. `CONTRACT.md` defines mathematical interfaces, coordinate bit-order, tolerances, and scoring limits cleanly without leaking solution algorithms.
- **100% contract fairness**: Every hidden assertion in `tests/verify_bme219.py` and `tests/phantom_gen.py` maps 1:1 to `instruction.md` + `environment/CONTRACT.md` (bit order `128..1` / `8..1`, exact `0.975*(D-1)` linear interpolation, `K = max(1, min |f|)`, `2e-9` probability tolerance, `1e-7` weight tolerance, `1e-6` dose tolerance, exact pooled/regime SLA limits, no flaky microbenchmarks).
- **Oracle headroom**: All 5 pooled SLAs achieve **`18.10%–20.57%` headroom** (`>= 15%` required) and max-regime SLAs achieve **`19.00%–31.74%` headroom**.
- **Verified Role B discrimination matrix** (cross-checked directly against `authoring/.../b-controls/out/*/results.json` & `reward.txt` and `b-controls/apply_control.py`):
  - `nop`: `reward = 0.0` (`25/590`, `15/15` families failed)
  - `standalone_bypass`: `reward = 0.0` (`33/590`, `14/15` families failed)
  - `decoupled_naive`: `reward = 0.0` (`39/590`, `14/15` families failed)
  - `strong_competent` (exact `assess`, `K`/`K+1` multi-mask, robust 3-setup LP + 3-round mean-initialized IRLS): **`reward = 0.0`** (`550/590`, **`13/15` families failed** — fails all 12 hidden regimes and 4/5 pooled SLAs: `ipsi_sal=0.2972`, `contra_sal=0.3011`, `swallowing=0.2866`, `residual=0.6178`)
  - `min_mask_only` (non-convex DC sparing without `K+1` expansion): `reward = 0.0` (`589/590`, fails pooled `residual=0.6204 > 0.580`)
  - `independent_oracle` (Role B contract-only reference): `reward = 1.0` (`590/590`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Timestamps confirm both Harbor runs occurred **after** the final edit to `tasks/bme-219-physicsinmed-modeling-bilateral-ly/` (`solution/planning.py` modified `2026-12-31 13:45:42`; Harbor `nop` finished `14:01:20`; Harbor `oracle` finished `14:11:47`):

- **Harbor `oracle`** (`synth/b-verify-jobs/bme-219-physicsinmed-modeling-bilateral-ly-oracle/bme-219-physicsinmed-modeling-bi__YUh9mH6`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`590 / 590` pass (`0` fail)** across all 15 families (`integrity_antibypass` 30/30, `prob_boundary_invariance` 12/12, `regime_01..12` 45/45 each, `pooled_sla_and_resources` 8/8)
  - Pooled means & headroom: `ipsilateral_salivary = 0.1263` (`20.57%`), `contralateral_salivary = 0.1289` (`20.45%`), `swallowing = 0.1200` (`20.51%`), `bath = 1.1285` (`18.10%`), `residual = 0.4728` (`18.47%`)
  - Resources: `wall_sec = 121.314s` (`4.95×` under `600s` Harbor timeout), `cpu_sec = 97.076s`, `avg_cores = 0.800`, `peak_rss_mib = 86.52`
- **Harbor `nop`** (`synth/b-verify-jobs/bme-219-physicsinmed-modeling-bilateral-ly-nop/bme-219-physicsinmed-modeling-bi__5iNq76x`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **`25 / 590` pass (`565` fail)** across all 15 families (`wall_sec = 22.619s`, `peak_rss_mib = 36.97`)

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md` & `environment/`)

Executed directly inside a read-only `bmebench-base-physics-robotics:arm64` container (`--network=none`) against `environment/` and `tests/phantom_gen.py`:

1. **Bayesian drainage prior equivalence (`ref_unilateral_prior` vs `environment/Unilateral.state_dist`)**: Verified across 30 random parameter vectors in `(0.001, 0.99)^7` -> **`max_abs_err = 0.000e+00`** (exact bit-for-bit match, confirming bit-order `8, 4, 2, 1` and noisy-OR transition semantics).
2. **Credible endpoint interpolation (`q975_linear` vs `np.quantile(..., method="linear")` & `CONTRACT.md`)**: Verified across `D in {1, 2, 3, 12, 41, 64}` -> **`max_abs_err = 1.110e-16`** (machine epsilon).
3. **Hidden-suite feasibility & strict `< tau` margin across all 491 cases (11 boundary + 480 regime phantoms)**: Every single case has a non-empty diagnostically feasible mask set (`all_feasible = True`, `field == 0` feasible in 6 cases), and `min |q975(miss) - tau| = 3.685e-07` (**`184.2×` above `PROB_TOL = 2e-9`**), eliminating float64 boundary ambiguity.
4. **Immutable digest match (`tests/immutable.sha256` vs `environment/`)**: Exact size and SHA-256 match for `graph.py`, `modalities.py`, `unilateral.py` prefix, and `bilateral.py` prefix.

---

## Final Decision

Approve **`ready_for_luna`** with score **`95 / 100`** and **`0` defects**.
