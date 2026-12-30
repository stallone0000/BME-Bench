# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-235-bioinformati-ascend-scalable-two-t`

**Verdict**: **APPROVED (`ready_for_luna`)**  
**Overall Score**: **95 / 100**  
**Real Defects**: **0**  
**Subdomain / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only offline, `gpus = 0`)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding Audit — PASS (20/20)

| Check | Evidence | Status |
| --- | --- | --- |
| Publication year in `(2025, 2026)` | `seed_spec.json`: `pub_year = 2026`, *Bioinformatics* (`10.1093/bioinformatics/btag863`), arXiv `2607.04527v3` (5 Dec 2026). | PASS |
| Valid full-text `paper.pdf` + `paper.txt` (`>= 14,000` chars) | `paper.pdf` verified valid PDF 1.7 (33 pages, `2,336,247` bytes via `pdfinfo`); `paper.txt` is `147,150` bytes (`> 10×` threshold). | PASS |
| `PROVENANCE.md` section/algorithm-to-code map | Maps Methods §2.1–§3.2, Algorithms 1–2, Eqs (1)–(3), Lemmas 1–3, Theorems 1–3 to exact line ranges in `R/ascend.R`, `R/sim_tiers.R`, `R/eval_metrics.R`, `benchmarks/grn_multi/R/scoring.R`, and real-data control scripts. | PASS |
| Official `upstream-repo/` & exact `head_sha` | `git -C upstream-repo rev-parse HEAD` matches `seed_spec.json` verbatim: `9bc7504d5c623857d53f11f94989481fda428377` (`https://github.com/sparkailab/ascend`, GPL-3). | PASS |
| Substantive source integration on critical path | `environment/engine.R` directly incorporates upstream `R/ascend.R` routines (`topo_order`, `is_dag_custom`, `ci_pval`, `iamb`, `build_S`, `true_ancestral`) into `infer()` on every system. Both Role A and Role B verified `standalone-bypass == 0.0` and `engine.R` SHA-256 enforcement. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS (15/15)

- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/**`): Case-insensitive regex scan for paper title/acronym (`ascend`), authors (`asiedu`, `watson`), venue (`bioinformatics`), DOI/arXiv (`btag863`, `2607.04527`, `10.1093`, `doi`, `arxiv`, `biorxiv`), repo URLs (`sparkailab`, `github`, `gitlab`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal paths/groups (`/data/shared`, `labdata`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`) returned **0 matches**.
- **Entire task directory** (`tasks/bme-235-bioinformati-ascend-scalable-two-t/**`, including `solution/` and `tests/`): **0 matches**.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no `[verifier.environment]`** section.
- **License**: GPL-3 `environment/LICENSE` intact; header notices in `engine.R`, `order.R`, and `effects.R` clean and anonymous.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS (20/20)

- **Genuine BME Computational Systems Biology**: Models multi-cohort two-tier molecular structural equations (standardized correlated upstream layer $Z$ driving downstream signed acyclic transcript regulatory network $X$ with shared direct effects across cohorts and transcript-/cohort-specific heteroscedastic Gaussian innovations).
- **Coupled Two-Stage Pipeline**: Stage 1 (`arrange` in `/workspace/order.R`) proposes a transcript topological ordering consumed by `/workspace/engine.R` to refresh IAMB candidate sets (`pa`) and guarded conditional-independence eligibility masks (`allowed`), which strictly constrain Stage 2 (`estimate` in `/workspace/effects.R`). Not an offline JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, preserves default `root` user, sets `WORKDIR /workspace`, and caps threads (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`).
  - No `docker-compose.yaml` needed (`gpus = 0`, CPU-only).
  - 100% offline deterministic execution (`RNGkind("Mersenne-Twister", "Inversion", "Rejection")`, `set.seed(20261230L)`).
  - Resource footprint: peak worker RSS `143.59 MiB` (`4.7%` of `3,072 MiB` budget); total verify wall time `20.75 s` (`28.9×` margin below `600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination — PASS (20/20)

- **No Shortcut / No Recipe Leak**: `CONTRACT.md` defines only the data-generating/measurement model, function interfaces, hard graph invariants, and exact loss formulas + acceptance ceilings. It leaks zero algorithmic recipes (no mention of IRLS, inverse-variance weighting, subset minimum transform, sink dynamic programming, BIC penalty constants, or C++ compilation). Causal ordering spans up to $14! \approx 8.7 \times 10^{10}$ permutations across 12 biological regimes (`1,728` graded systems + `12` contract-boundary stress systems).
- **Clean Oracle**: `solution/solve.sh` only copies `{order.R, effects.R, search.cpp}` into `/workspace` and compiles `search.so` via `g++ -O3 -std=c++17 -shared -fPIC`. Zero access to `/tests/` or verifier state.
- **100% Fairness & Headroom**: Every interface requirement, dimension range (`K ∈ [3,5]`, `n ∈ [24,96]`, `p ∈ [6,48]`, `d ∈ [4,14]`), matrix axis/sign convention, hard invariant, metric formula, and inclusive ceiling is explicitly derivable from `instruction.md` + `CONTRACT.md`. Oracle achieves **>= 30.15% headroom** across all 5 pooled and all 5 worst-regime metrics (well above the `>= 15%` fairness requirement), with zero flaky timing microbenchmarks.
- **Verified Wrong-Control Discrimination (`b-controls/results/`)**:
  - `c1_nop`: `reward = 0.0` (`20/72`, fails `pooled_sla` + 12/12 regimes)
  - `c2a_standalone_bypass`: `reward = 0.0` (`20/72`, fails `pooled_sla` + 12/12 regimes)
  - `c2b_engine_tamper`: `reward = 0.0` (`1/2`, aborted on `engine.R` SHA-256 mismatch)
  - `c3_decoupled_static`: `reward = 0.0` (`7/72`, fails `pooled_sla` + 12/12 regimes)
  - `c4_strong_competent_baseline` (C++ pooled homoscedastic BIC ordering + estimation): `reward = 0.0` (`7/72`, fails `pooled_sla` + 12/12 regimes; pooled losses `0.590, 0.461, 0.999, 1.008, 0.662`)
  - `c5_strong_hybrid` (C++ pooled homoscedastic BIC ordering + full IRLS heteroscedastic estimation): `reward = 0.0` (`9/72`, fails `pooled_sla` + 12/12 regimes; pooled losses `0.587, 0.348, 0.818, 0.821, 0.630`)
  - `c6_adjusted_profile` (C++ heteroscedastic NLL at pooled OLS without IRLS): `reward = 0.0` (`67/72`, fails `pooled_sla` + 4 regimes `R01, R04, R05, R06`; pooled missed ancestry `0.243 > 0.172`)

---

## 5. Native Harbor 0.28.0 Receipts & Hidden-Suite Spot-Checks — PASS (20/20)

### Verified Role B Harbor 0.28.0 Receipts (Fresh after final `tests/` mtime `21:52:03 +0800`)
- **Oracle** (`synth/b-verify-jobs/bme-235-bioinformati-ascend-scalable-two-t-oracle/bme-235-bioinformati-ascend-scal__uAyaEiV`, started `2026-12-30T13:52:26Z`):
  - `verifier/reward.txt == 1.0`, `result.json` `exception_info == null`, `verifier_result.rewards == {"reward": 1.0}`.
  - `verifier/results.json`: **72 / 72 PASS** across all 16 families (`integrity_and_resources` 5/5, `boundary_invariants` 1/1 for 12/12 boundary systems, `graded_invariants` 1/1 for 1,728/1,728 graded systems, `pooled_sla` 5/5, and `R01`–`R12` 60/60).
  - Pooled losses (headroom): missed ancestry `0.1199` (`+30.27%`), false ancestry `0.0628` (`+72.80%`), direct coef error `0.3610` (`+30.30%`), total response error `0.3554` (`+30.58%`), indirect F1 loss `0.1329` (`+61.26%`).
  - Worst-regime headroom: missed ancestry `+35.22%`, false ancestry `+59.64%`, direct coef error `+30.15%`, total response error `+32.06%`, indirect F1 loss `+52.74%`.
- **Nop** (`synth/b-verify-jobs/bme-235-bioinformati-ascend-scalable-two-t-nop/bme-235-bioinformati-ascend-scal__DBH6zpz`, started `2026-12-30T13:53:09Z`):
  - `verifier/reward.txt == 0.0`, `result.json` `exception_info == null`, `verifier_result.rewards == {"reward": 0.0}`.
  - `verifier/results.json`: **20 / 72 PASS (52 FAIL)** (`pooled_sla` + all 12 regimes fail).

### Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Independent Eligibility Mask Replay (`tests/grade_suite.R::recompute_allowed` vs `environment/engine.R::infer`)**: Verified line-by-line equivalence for cohort centering (`scale(y, scale = FALSE)`), degrees of freedom (`nrow(Y) - length(panels) + 1L`), pooled correlation `C = cov2cor(crossprod(Y))`, refreshed IAMB (`alpha = 0.12`, `max_cond = 10`), `build_S` common non-descendant guard, and pair CI screen (`<= 0.25`). Worker executes `engine.R` inside a locked environment (`new.env(parent = asNamespace("stats"))`, `lockEnvironment(..., bindings = TRUE)`), blocking `.GlobalEnv` helper shadowing; `run_verifier.py` checks `engine.R` SHA-256 (`0e1066c42952790213c968c93b7a5687294afbb2ca2d1bae05da04e63346586c`) both before and after worker execution.
2. **Exact Loss Formulas (`tests/grade_suite.R` vs `CONTRACT.md`)**:
   - `reachability(W)` computes exact positive-length reachability $A(W)$ with diagonal zeroed (excluding self-pairs).
   - `HB <- AB & (B == 0)` and `HP <- AP & (P == 0)` match $H(W) = \{ (i,j) \in A(W) : W_{ij} = 0 \}$ (excluding direct links even when parallel indirect paths exist), and `sum(HB != HP) / (sum(HB) + sum(HP))` matches $\sum |H(B) \triangle H(P)| / \sum (|H(B)| + |H(P)|)$.
   - `total_response(W) = solve(diag(d) - W) - diag(d)` equals $\sum_{k=1}^{d-1} W^k$ for any acyclic $W$, exact for $T(W)$ with zero self-response.
   - Pooled and per-regime ratios sum counts/squared norms across all systems before dividing, and `run_verifier.py` applies exact inclusive `val <= ceil` without rounding.
3. **Data-Generation Contract Fidelity (`tests/gen_suite.R` vs `CONTRACT.md`)**: Verified `Z` standardization within each panel via `scale(Z, center = TRUE, scale = TRUE)` (divisor $n-1$), `<= 2` direct $Z$ inputs, `<= 3` direct $X$ inputs, shared signed DAG coefficients across cohorts, arbitrary per-cohort/variable additive offsets, unnamed double matrix lists with `z1..zp, x1..xd` ordering, `has_positive_denominators` check ensuring positive truth denominators on every graded system, and zero leakage of truth `B` or regime labels onto disk during worker execution (`make_inputs.R` writes `inputs.rds` with panels only).

---

## Summary
All hard gates pass with zero defects (`score = 95`). Approved as **`ready_for_luna`**.
