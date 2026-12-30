# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-249-naturecommun-airqtl-dissects-cell`

- **Task ID**: `bme-249-naturecommun-airqtl-dissects-cell`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`gpus = 0`, CPU-offline)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Repo Verification — PASS

| Check | Evidence | Result |
|---|---|---|
| Publication year (`2025–2026`) | `seed_spec.json`: `pub_year = 2025`, Nature Communications (`DOI 10.1038/s41467-025-66214-9`) | PASS |
| Full-text PDF (`paper.pdf`) | Exists on disk (44 pages, 33,813,345 bytes, verified via `pdfinfo`; title matches seed) | PASS |
| Full-text extract (`paper.txt`) | Exists on disk, **116,281 chars** (`>= 14,000` required) | PASS |
| `PROVENANCE.md` mapping | Explicitly maps Methods sections, Supplementary Note 1.4.2–3, and Eqs. 1–9 in `paper.txt` to upstream files (`air.py`, `kinship.py`, `heritability.py`, `op.py`, `association.py`, `sim.py`, `pipeline/eqtl.py`, `pipeline/cgrn.py`) | PASS |
| Official `upstream-repo/` | Exists on disk; verified `git rev-parse HEAD` = `5f75fb76f855ba6019f0a67a8a3d308990d8d47e` (exact match to `seed_spec.json`) | PASS |
| Substantive source integration | `environment/kinship.py` (`eigen`) and `environment/heritability.py` (`prod`) are verbatim upstream kernels from `upstream-repo/src/airqtl/`; both execute directly on the critical path inside `bridge.py` (`evaluate`), enforced by SHA-256 protected prefixes (`0f769afc...`, `9f934bc4...`) and runtime kernel trace (`eigen_calls=1`, `prod_calls=1`). `standalone_bypass` verified `0.0`. | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance / Infra Leak Audit — PASS

- **Regex scan across `tasks/bme-249-naturecommun-airqtl-dissects-cell/`** (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - Paper/repo identifiers (`airqtl`, `grnlab`, `lingfei`, `wang`, `nature`, `commun`, `10.1038`, `10.1101`, `biorxiv`, `arxiv`, `github.com`, `gitlab.com`, `http://`, `https://`, `copyright`, `license`): **0 leaks**.
  - Local/host/mirror identifiers (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 leaks**.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no `[verifier.environment]`**.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS

- **Authentic Biomedical Engineering Computation**: Implements a two-stage repeated-observation single-cell paired-state cis-eQTL linear mixed-model pipeline coupled to the upstream `airqtl` kernels:
  - Stage 1 (`kinship.prepare`): within-group nonlinear cell-quality confounding removal, outlier-robust cell-to-donor-state aggregation, latent trans expression program estimation (`c`, up to 20 factors), and paired-state donor random-effect covariance modeling (`k`) in cell-noise units.
  - Fixed engine (`bridge.py` + `kinship.eigen` + `heritability.prod`): count-rescaled reduced kinship eigendecomposition, Woodbury precision matrix `W = (K + diag(1/counts))^{-1}` projected orthogonal to state intercepts and `c`, and per-gene 12×12 projected sufficient statistics (`gram`, `cross`, `energy`, `df`).
  - Stage 2 (`heritability.infer`): joint multi-variant paired-state cis-eQTL estimation under LD distinguishing shared, state-restricted, reversed, and null effects while suppressing spurious state differences.
  - Strictly NOT an offline stdin/stdout JSONL puzzle or a black-box `sklearn`/`PyTorch` `.fit()` wrapper.
- **Dockerfile & Runtime Budget**:
  - `FROM bmebench-base-compbio-gpu:arm64` (authorized image present locally: `64f9c68ca8c8`), default root user retained, thread caps pinned to 2 (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), 100% offline deterministic.
  - Peak RSS on full 12-cohort hidden suite: **153.5 MiB** (`<= 3072 MiB` budget).
  - Wall-clock runtime on 12 cohorts: **14.03 s** (`<= 600 s` budget; `verifier.timeout_sec = 600.0`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination — PASS

- **No Recipe Leak / Non-Triviality**: `CONTRACT.md` defines the statistical estimand, generative nuisances, exact I/O contract, fixed engine math, and exact 10-gate SLA table without disclosing closed-form algorithms (e.g., Huber thresholds, whitened spectral factor selection, or paired-state BMA templates/hyperpriors). The problem is neither a tiny self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem.
- **Oracle Integrity**: `solution/solve.sh` only splices `solution/prepare.py` and `solution/infer.py` below `# --- extension ---` in `kinship.py` and `heritability.py`. Neither script touches `/tests/`, external files, or side channels; both run cleanly inside the read-only (`0555`/`0444`), unprivileged (`uid/gid 65534`, `python3 -I -B`) two-stage subprocess isolation.
- **Oracle Headroom**: All 10 continuous metrics achieve **`+19.5%` to `+45.7%`** headroom (strictly `>= 15%`), verified directly in Harbor's `verifier/results.json`:
  - `shared`: pool `0.1008 <= 0.1360` (`+25.9%`), worst `0.1192 <= 0.1550` (`+23.1%`)
  - `restricted`: pool `0.0787 <= 0.1100` (`+28.4%`), worst `0.0953 <= 0.1240` (`+23.2%`)
  - `reversed`: pool `0.0732 <= 0.0910` (`+19.5%`), worst `0.0890 <= 0.1120` (`+20.5%`)
  - `null`: pool `0.0176 <= 0.0284` (`+38.2%`), worst `0.0205 <= 0.0340` (`+39.7%`)
  - `spurious`: pool `0.0139 <= 0.0257` (`+45.7%`), worst `0.0224 <= 0.0330` (`+32.1%`)
- **Wrong-Control & Strong-Baseline Discrimination** (verified from `b-controls/result_*.json`):
  - `1_nop`: **0.0** (`8/26`)
  - `2_standalone_bypass`: **0.0** (`5/7`, caught immediately by SHA-256 `exact_bytes_bridge.py`)
  - `3_decoupled_static`: **0.0** (`14/37`, fails 6/6 regimes & 10/10 SLAs)
  - `4_strong_competent_lasso_bic` (full robust Stage 1 + joint 12D LASSO-BIC + OLS debiasing): **0.0** (`22/37`, fails 6/6 regimes & 3/10 SLAs: `shared_worst -4.3%`, `spurious_pool -33.1%`, `spurious_worst -22.8%`)
  - `5_strong_competent_unstructured_eb` (full robust Stage 1 + joint 12D unstructured spike-and-slab EB): **0.0** (`20/37`, fails 6/6 regimes & 4/10 SLAs: `shared -76.7%/-75.3%`, `reversed -103.2%/-92.0%`)
  - `6_blind_independent_solver` (independent solver built solely from `CONTRACT.md`): **1.0** (`37/37`, confirming full solvability without privileged knowledge).

---

## 5. Native Harbor 0.28.0 Receipts & Hidden-Assertion Spot-Check — PASS

### Verified Harbor 0.28.0 Artifacts (No Redundant Re-Run Required)
- **Oracle Job** (`synth/b-verify-jobs/bme-249-naturecommun-airqtl-dissects-cell-oracle/bme-249-naturecommun-airqtl-diss__hP944oj/`):
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `agent_info.name = "oracle"`, `exception_info = null`, `verifier_result.rewards.reward = 1.0`
  - `verifier/results.json`: **37 / 37 passed** across all 10 families (`integrity_and_anti_bypass` 8/8, `boundary_and_invariance` 5/5, 6 hidden regimes 12/12, `contract_12cohort_sla` 10/10, `resource_budget` 2/2).
- **Nop Job** (`synth/b-verify-jobs/bme-249-naturecommun-airqtl-dissects-cell-nop/bme-249-naturecommun-airqtl-diss__VveJJBf/`):
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `agent_info.name = "nop"`, `exception_info = null`, `verifier_result.rewards.reward = 0.0`
  - `verifier/results.json`: **8 / 26 passed** (18 failed).

### Ground-Truth Spot-Checks (`tests/verify_suite.py` & `tests/hidden_cohorts.py` vs `CONTRACT.md`)
1. **Metric Formulas & Exact Limits (`score_cohort`, `CONTRACT_LIMITS`)**: Checked line-by-line against `CONTRACT.md` Binary Evaluation section. Exact float64 RMSE over `(e0^2 + e1^2)/2` per class, exact `(e1 - e0)^2` over `shared | null` for spurious state difference, and exact pool/worst limits. Per-cohort `worst_ok` check is mathematically equivalent to `max(cohort_errors) <= worst_limit` (zero extra hidden constraint).
2. **Direct Stage-2 Isolation (`direct_stage2_isolation_recovery`)**: Invokes `bridge.worker('infer', ..., private=True)` on synthetic bridge-computed sufficient stats (`M=80, P=6, D=64`, unlinked SNPs, strong `±0.50` effects) without calling Stage 1. Gates (`shared/restricted/reversed < 0.18`, `null < 0.08`) are strictly looser than the `CONTRACT.md` worst limits (`0.155, 0.124, 0.112, 0.034`) and enforce zero cross-stage smuggling (`CONTRACT.md`: "Workers start separately... Only arguments and return values carry data").
3. **Boundary, Degeneracy, Permutation & Allele-Flip Checks (`run_boundary_and_invariance`)**: Every tested edge case (`D=32..128`, `M=36`, `counts=2..32`, `y ~ -18`, duplicate/monomorphic/single-het SNPs, within-group cell permutation invariance `<= 5e-3`, and `g -> 2 - g` sign equivariance) maps directly to explicit clauses in `CONTRACT.md`. Oracle achieves `max_abs_diff=0.0` determinism, `7.151e-16` permutation invariance, and `flip_err=0.0000` vs `same_sign_err=0.6514`.

---

## 6. Final Decision

All mandatory audit gates pass with zero defects, clean anonymity, genuine upstream biomedical kernel coupling, verified native Harbor 0.28.0 `oracle=1.0` and `nop=0.0` receipts, strong baseline rejection across all 6 hidden regimes, and `>= 19.5%` oracle headroom on every continuous SLA. Approved for **`ready_for_luna`**.
