# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1)

- **Task ID**: `bme-235-bioinformati-ascend-scalable-two-t`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (offline CPU execution: `2` CPUs, `4096 MiB` RAM, `0` GPUs)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

- **Publication Year & Metadata**: Verified `pub_year = 2026` (`Bioinformatics`, DOI `10.1093/bioinformatics/btag863`) in `seed_spec.json`.
- **Full-Text Paper Assets**:
  - `authoring/bme-235-bioinformati-ascend-scalable-two-t/paper.pdf`: Valid PDF 1.7, 33 pages, 2,336,247 bytes.
  - `authoring/bme-235-bioinformati-ascend-scalable-two-t/paper.txt`: Present on disk, **147,150 bytes** (far above the `>= 14,000` char requirement).
- **Provenance Mapping**: `PROVENANCE.md` explicitly maps concrete paper sections, algorithms, equations, and supplementary lemmas/theorems (Methods §2.1–§2.2, §3.1–§3.2, SA Algorithms 1–2, SB Lemmas 1–3 & Theorems 1–3, SD Eq (3), SE–SK) to exact file/line ranges in the upstream repository (`R/ascend.R`, `R/sim_tiers.R`, `R/eval_metrics.R`, `benchmarks/grn_multi/R/scoring.R`, `realdata/`).
- **Upstream Repo & Critical-Path Integration**:
  - `upstream-repo/` verified at exact commit `head_sha = 9bc7504d5c623857d53f11f94989481fda428377`.
  - Direct comparison of `tasks/.../environment/engine.R` against `upstream-repo/R/ascend.R` confirms substantive integration on the critical execution path: `topo_order`, `is_dag_custom`, `ci_pval`, `iamb`, `true_ancestral`, `build_S`, and the two-stage pool refresh (`alpha=0.025, cap=6` -> `alpha=0.12, cap=10`) + guarded CI eligibility mask (`p <= 0.25`) are carried into `infer(panels, arrange, estimate)` with batched `screen()` and paired prior-state residualization.
  - Stage 1 (`arrange`) irreversibly constrains Stage 2 (`estimate`) through refreshed candidate pools `pa` and the logical mask `allowed`. Both `engine.R` SHA-256 immutability (`6c92c496c230b1115509b1669ca0baf70a412305670d9cad0e42b8822b46bcb2`) and independent post-worker recomputation of `allowed` are strictly enforced; tampering/bypass and standalone bypass both score `0.0`.

---

## 2. Day-1 Anonymity, Hygiene & Container Audit

- **Anonymity & Zero Provenance Leak Scan**:
  - Case-sensitive and regex grep across the entire `tasks/bme-235-bioinformati-ascend-scalable-two-t/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **0 matches** for the paper title/method name (`ASCEND`/`ascend`), authors (`Asiedu`, `Watson`), venue (`Bioinformatics`), DOI (`10.1093`, `btag863`), arXiv ID (`2607.04527`), repository/URLs (`sparkailab`, `github.com`, `gitlab.com`, `arxiv.org`, `biorxiv`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
  - Only URLs present in `tasks/...` are the standard GNU GPL-3 notice URLs (`https://fsf.org/`, `https://www.gnu.org/licenses/...`) inside `environment/LICENSE`.
- **`task.toml` Hygiene**: `version = "1.0"`, `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `[verifier]` has `timeout_sec = 600.0` with **no** `[verifier.environment]`, `[environment]` specifies `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`.
- **`environment/Dockerfile`**: Uses authorized base image `FROM bmebench-base-compbio-gpu:arm64`, keeps default `root` user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, runs 100% offline deterministically, and stays far within the `<= 3 GiB` RAM+VRAM cap (oracle worker peak RSS = **121.22 MiB** vs `3072 MiB` budget).

---

## 3. Real-BME-Systems Authenticity, Anti-Shortcut & Fairness Gate

- **Authentic Systems Biology Computation**: Genuine finite-sample multi-cohort two-tier structural equation & delayed-feedback causal discovery (`X = (Z A + X B + H L) D_g + E` with unknown per-cohort/variable/time-point additive offsets, condition-specific target gains `D_g`, heteroscedastic innovation variances, sparse instantaneous DAG `B`, delayed persistence/feedback/cycles `L`, and multi-horizon switching state propagation `R(s, h)`), integrated directly into the upstream IAMB/guarded-CI engine. Not a JSONL puzzle, not a black-box `model.fit()` wrapper, and not self-certifiable convex KKT.
- **Zero Recipe Leakage**: `CONTRACT.md` defines the statistical model, R interfaces, graph/value invariants, resource budgets, and exact 5 metric definitions + 25 ceilings without leaking any closed-form solver algorithm (no mention of bitmask DP, triangular projection, IRLS, BIC penalty constants, or C++ compilation).
- **Oracle Cleanliness**: Inspected `solution/solve.sh`, `solution/order.R`, `solution/effects.R`, and `solution/search.cpp`. Clean, self-contained C++17 profiled heteroscedastic likelihood + exact subset-DP solver; never accesses `/tests/`, never hardcodes seeds or regimes.
- **Anti-Cheat Verifier Architecture**:
  - `gen_inputs.R` writes **only** shuffled input panels across 8 `.rds` chunks (zero ground truth on disk or in worker RAM); `grade.R` regenerates ground truth post-worker from hidden seeds.
  - `worker.R` executes `/tests/engine_ref.R` (SHA-256 identical to `/workspace/engine.R`) in a separate locked environment (`parent = asNamespace("stats")`).
  - Independent reversed-order replay determinism verified across 16 systems (`replay_worker.R`).
- **Discrimination & Round 0 -> Round 1 Progression**:
  - Verified all 9 independent wrong-control receipts in `authoring/.../b-controls/r1_runs/` match `B-REPORT.md` verbatim — **all 9 score `0.0`**:
    - `nop`: `7/32` pass (`0.0`)
    - `bypass` (tampers `engine.R` + forbidden edges): `2/32` pass (`0.0`)
    - `decoupled`, `xdivd`, `homo`, `cpp_xdivd`, `cpp_no_H_stage1`: `7/32` pass (`0.0`, failing all 25 SLAs)
    - `r0_strategy` (Round 0 winning strategy — cohort-heteroscedastic `(Z, X)` without `H`, `D_g`, `L`): `7/32` pass (`0.0`, `anc=0.4234`, `ind=0.6104`, `dir=0.7822`, `xlag=1.0`, `prop=1.0`)
    - `cpp_homosced` (ultra-strong C++ bitmask-DP with exact `D_g` and joint `(Z, X, H)` but homoscedastic likelihood): `24/32` pass (`0.0`, failing **8 SLA checks across all 5 groups** `Pooled`, `R1`, `R2`, `R3`, `R4` on `xlag`, `dir`, and `ind`).

---

## 4. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Confirmed file modification timestamps: all task files (`environment/*`, `solution/*`, `tests/*`) predate the native Harbor 0.28.0 verification runs.

- **Oracle Job** (`bme-235-bioinformati-ascend-scalable-two-t-oracle/bme-235-bioinformati-ascend-scal__y3NCvfZ`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`32/32` passed** across all 7 families (`4,012` systems: `12` boundary + `4 x 1,000` scored + `16/16` reversed-order replay), worker wall = **`43.67 s`** (`<= 480.0 s`), worker peak RSS = **`121.22 MiB`** (`<= 3072.0 MiB`), total trial duration ~87s (well below `600s` verifier timeout).
  - Oracle Headroom across all 25 continuous/graph checks: **21.2% to 82.3%** (every single check well above the `>= 15%` fair headroom requirement; binding continuous metrics sit cleanly in `21.2%–27.7%`).
- **Nop Job** (`bme-235-bioinformati-ascend-scalable-two-t-nop/bme-235-bioinformati-ascend-scal__fvMfNCQ`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **`7/32` passed, `25/32` failed** (all 25 SLA metrics = `1.0000`), worker wall = `24.72 s`, peak RSS = `116.23 MiB`.

---

## 5. Independent Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Structural Equation & Offset/Standardization Generation (`tests/generator.R` vs `CONTRACT.md`)**:
   - `X = (Z A + X B + H L) D_g + E` rearranges to `X = (Z A + H L) D_g (I_d - B D_g)^{-1} + E (I_d - B D_g)^{-1}`, matching `generator.R:40` (`(Z0 %*% A + H0 %*% L) %*% Dg %*% invM + E %*% invM`) exactly.
   - `Z0 <- scale(Z_raw, center = TRUE, scale = TRUE)` standardizes within panel with divisor `n - 1`, and independent additive offsets are added per cohort, variable, and time point (`H`, `Z`, `X`). All generated dimensions, gains `[0.2, 1.5]`, and sparsity constraints (`<=2` Z, `<=3` acyclic B, positive diag + `<=1` off-diag L) conform strictly to `CONTRACT.md`.
2. **Multi-Interval Switching Propagation Metric (`tests/grade.R:91-116` vs `CONTRACT.md`)**:
   - `F_g = V D_g (I_d - W D_g)^{-1}` matches row-vector dynamics `X_t = X_{t-1} V D_g (I_d - W D_g)^{-1}`.
   - Cyclic schedule `g = 1L + ((s + h - 2L) %% K)` starts at `g = s` for `h = 1`, carries the same state through unscored steps `h = 2, 4`, accumulates Frobenius squared errors and denominators across `s = 1..K` for `h in {1, 3, 5}`, takes `mean(sqrt(num / den))` across the 3 horizons, and averages equally across all systems in each group (and across all 4,000 systems for `Pooled`). Exact match.
3. **Ancestry / Indirect Ancestry Sets, Coefficient Errors & Ceilings (`tests/grade.R` vs `CONTRACT.md`)**:
   - `reach_sets(W)` computes unsigned transitive closure `(W != 0)` so sign-cancelling paths still count in `A(W)`, and `I(W) = A(W) & (W == 0)` excludes shortcuts.
   - `anc`, `ind`, `dir`, `xlag`, and all 25 inclusive ceilings (`Pooled`, `R1`–`R4`) match `CONTRACT.md` to exact floating-point literals with no rounding.
   - `recompute_allowed` in `grade.R` identically mirrors `engine.R`'s `Y`, `n`, `C`, `pa`, `build_S`, and `ci_pval(..., <= 0.25)` using SHA-256 verified `engine_ref.R`.

---

## 6. Conclusion

All mandatory checks (2026 full-text paper & upstream repo integration, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut & fairness, Round 1 discrimination over Round 0's winning strategy and ultra-strong C++ ablations, verified native Harbor 0.28.0 receipts, and ground-truth mathematical spot-checks) pass with **zero defects**. Approved as **`ready_for_luna`** with score **96/100**.
