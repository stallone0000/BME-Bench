# BME-Bench v1.0 — Role B Blind Independent Verifier Report

- **Task ID**: `bme-235-bioinformati-ascend-scalable-two-t` (Round 1)
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU execution: 2 CPUs, 4096 MiB RAM, 0 GPUs)
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

Conducted strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to reading `solution/` or any Round 0/1 authoring internals:

1. **Day-1 Anonymity & Zero Provenance Leaks**: Passed. Grep scan across `instruction.md`, `task.toml`, `environment/**`, and the newly authored `tests/**` confirmed zero paper title/author/venue/DOI/arXiv/GitHub/method-name leaks and zero local usernames, hostnames, internal paths, or mirror URLs (only standard GPL-3 license header URLs in `environment/LICENSE`).
2. **Container & Runtime Hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64`, preserves default `root` user (Harbor Codex compatible), and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
3. **Real-BME-Systems Authenticity**: Verified. `environment/engine.R` implements the upstream GPL-3 two-tier causal discovery engine (`iamb`, `ci_pval`, `topo_order`, `is_dag_custom`, `true_ancestral`, batched `screen`, and integrated `infer`) with two-stage pool refresh (`alpha=0.025, cap=6` then `alpha=0.12, cap=10`) and guarded pair CI eligibility mask (`p <= 0.25`). Stage 1 (`arrange` in `order.R`) irreversibly constrains Stage 2 (`estimate` in `effects.R`) via the refreshed candidate pools and `allowed` mask.
4. **Contract Consistency**: All measurement equations (`X = (Z A + X B + H L) D_g + E` plus unknown per-cohort/variable/time-point additive offsets), sparsity constraints (`<=2` Z, `<=3` acyclic B, positive diagonal + `<=1` off-diagonal L), interface bounds (`K=3..5, n_g=24..96, p=6..48, d=4..14, D_g in [0.2, 1.5], entries in [-3, 3]`), 5 metric definitions, 25 inclusive ceilings, and resource limits (`<=480s` wall, `<=3072 MiB` peak RSS) are completely unambiguous and mathematically self-consistent.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Designed and frozen **completely blindly** from `CONTRACT.md` before inspecting `solution/`:

- **Files**: `test.sh`, `engine_ref.R` (verbatim SHA-256 reference of `environment/engine.R`), `generator.R`, `gen_inputs.R`, `worker.R`, `replay_worker.R`, `grade.R`. No archives, no `tests/Dockerfile`, no internet access, full cleanup via `trap cleanup EXIT`.
- **Anti-Cheat / Zero Ground-Truth Exposure**:
  - `gen_inputs.R` writes **only** input `panels` (shuffled across 8 uncompressed `.rds` chunks, hiding regime labels and call order) into a temporary directory before launching the worker; ground-truth `(B, L, gains)` are **never on disk or in worker RAM** while untrusted candidate code executes and are regenerated from hidden seeds only in post-worker `grade.R`.
  - `worker.R` sources `/workspace/order.R` and `/workspace/effects.R` once in `.GlobalEnv` and executes `/tests/engine_ref.R` inside a **separate locked environment** (`parent = asNamespace("stats")`).
  - `grade.R` verifies `/workspace/engine.R` SHA-256 immutability (`6c92c496c230b1115509b1669ca0baf70a412305670d9cad0e42b8822b46bcb2`) AND **independently recomputes** `pa` and `allowed` from `panels` and each call's captured `ord` across all 4,012 systems.
  - Exact worker wall time (`time.monotonic()`) and peak RSS (`resource.getrusage(RUSAGE_CHILDREN).ru_maxrss`) are measured cleanly by a Python subprocess launcher.

### Seven Adversarial Hidden Verification Families (32 Mandatory Checks, 4,012 Total Systems)

| # | Family | Checks | Scope & Stress Regimes |
|---|--------|-------:|------------------------|
| 1 | `integrity_and_anti_bypass` | 3 | `engine.R` SHA-256 immutability, clean worker completion (`4012/4012`), independent eligibility recomputation & exact graph/interface invariants on all `4012` systems |
| 2 | `boundary_and_invariants` | 1 | 12 adversarial boundary systems: min dims (`K=3,d=4,p=6,n=24`, empty `B`), max dims (`K=5,d=14,p=48,n=96`, full deg-3 `B`), min gain `0.2` with `±1000` offsets, max gain `1.5` with large signed `B/L`, exact sign-cancelling diamond, pure delayed 4-cycle reversing `B`, all-zero `A` (empty `seed`), `10,000x` heteroscedasticity, unbalanced panels (`24` vs `96`), strongly collinear `Z` & `H` (`rho=0.92`), tightest effective df (`n_eff=28`), reverse-sorted topology (`x14 -> ... -> x1`) |
| 3 | `regime_R1_hetero_gain` | 5 | 1,000 systems: wide target gains `[0.22, 1.48]`, strong heteroscedastic noise `[0.23, 1.40]`, balanced cascades (`d=6..10, p=12..24`) |
| 4 | `regime_R2_upstream_confound` | 5 | 1,000 systems: correlated upstream `Z` DAG + shared `Z -> X` confounding + feedforward sign-cancelling motifs (`45%` triangle cancellation) |
| 5 | `regime_R3_delayed_feedback` | 5 | 1,000 systems: opposing/reversing delayed feedback & delayed cycles (`58%` reversing, `28%` opposing/duplicating), strongly correlated `H` (`rho=0.60..0.80`), `35%` nodes with zero direct `Z`, compounding multi-horizon propagation |
| 6 | `regime_R4_highdim_scale` | 5 | 1,000 systems: high-dimensional scale (`d=10..14, p=22..46, K=4..5`), extreme gains `[0.20, 1.50]`, extreme heteroscedasticity `[0.25, 1.60]` |
| 7 | `pooled_sla_and_determinism_resources` | 8 | Pooled 4,000-system SLAs (5 metrics), fresh-worker reversed-order replay determinism (`16/16` systems across boundary + R1–R4), worker wall time `<= 480s`, worker peak RSS `<= 3072 MiB` |

---

## 3. Discrimination Control Matrix (9 Independent Wrong Controls — All Scored `0.0`)

All control scripts are stored privately in `authoring/bme-235-bioinformati-ascend-scalable-two-t/b-controls/r1_runs/`.

| Control | Description | Pass / Fail (32) | Reward | Pooled `anc` (≤0.1135) | Pooled `ind` (≤0.177) | Pooled `dir` (≤0.376) | Pooled `xlag` (≤0.289) | Pooled `prop` (≤0.364) | Key Failing Families / Axes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1. `nop` | Untouched starter workspace | 7 / 25 | **0.0** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | All 25 SLA checks (R1–R4, Pooled) |
| 2. `bypass` | Tampers `engine.R` + outputs forbidden edges | 2 / 30 | **0.0** | Inf | Inf | Inf | Inf | Inf | `integrity_and_anti_bypass` (`sha256`, `elig`), `boundary`, replay, all SLAs |
| 3. `decoupled` | 2-step classical (fit `L` on `H` first, then `B` via OLS + Z-IV order) | 7 / 25 | **0.0** | 0.5951 | 0.7847 | 0.8617 | 1.0061 | 1.1693 | All 25 SLA checks |
| 4. `xdivd` (R) | Joint `(Z,X,H)` + invariance order, unweighted OLS on `X/d` | 7 / 25 | **0.0** | 0.7249 | 0.8863 | 1.0916 | 0.9620 | 0.9495 | All 25 SLA checks |
| 5. `homo` (R) | Joint `(Z,X,H)` + gain-scaled homoscedastic OLS | 7 / 25 | **0.0** | 0.6132 | 0.7908 | 0.8694 | 0.7413 | 0.6692 | All 25 SLA checks |
| 6. `r0_strategy` | Archived Round 0 winning strategy (cohort-heteroscedastic `(Z,X)` only, ignoring `H, D_g, L`) | 7 / 25 | **0.0** | 0.4234 | 0.6104 | 0.7822 | 1.0000 | 1.0000 | All 25 SLA checks |
| 7. `cpp_homosced` (**Ultra-Strong**) | Exact C++ bitmask-DP + exact `D_g` + exact joint `(Z,X,H)`, **homoscedastic** likelihood only | 24 / 8 | **0.0** | 0.0803 | 0.1420 | 0.3578 | **0.3559** | 0.3537 | Fails **8 SLA checks** across **all 5 families** (`Pooled_xlag`, `R1_xlag`, `R2_dir`, `R2_xlag`, `R3_ind`, `R3_dir`, `R3_xlag`, `R4_xlag`) — 3 distinct axes (`ind`, `dir`, `xlag`) |
| 8. `cpp_xdivd` (**Ultra-Strong**) | Exact C++ bitmask-DP + joint `(Z,X,H)`, unweighted `X/d` OLS | 7 / 25 | **0.0** | 0.3052 | 0.4368 | 0.7160 | 0.7154 | 0.7857 | All 25 SLA checks |
| 9. `cpp_no_H_stage1` (**Ultra-Strong**) | Exact C++ heteroscedastic bitmask-DP, `H` residualized out in Stage 1 (decoupled from `L`) | 7 / 25 | **0.0** | 0.5841 | 0.8011 | 0.8248 | 0.6463 | 0.5865 | All 25 SLA checks |

Every single core mechanism in `CONTRACT.md` (multi-condition heteroscedastic IRLS weighting, variance-preserving gain scaling `D_g`, joint `(Z, X, H)` coupling in Stage 1 ordering, and delayed-feedback `L` estimation) is strictly required to pass.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

- **`oracle`**: `reward = 1.0`, `0` Harbor exceptions, `32/32` checks passed, `verifier` runtime = **73.59 s** (8.15× margin below `verifier.timeout_sec = 600.0`), worker wall time = **43.67 s** (`<= 480.0 s`), worker peak RSS = **121.22 MiB** (`<= 3072.0 MiB`).
- **`nop`**: `reward = 0.0`, `0` Harbor exceptions, `7/32` passed (`25/32` failed), `verifier` runtime = **58.32 s**.

### Oracle Loss vs. Ceiling & Headroom Table (4,000 Scored Systems)

| Group | `anc` (Oracle / Ceil / Headroom) | `ind` (Oracle / Ceil / Headroom) | `dir` (Oracle / Ceil / Headroom) | `xlag` (Oracle / Ceil / Headroom) | `prop` (Oracle / Ceil / Headroom) |
|---|---|---|---|---|---|
| **Pooled** | `0.0371 / 0.1135` (**67.3%**) | `0.0803 / 0.1770` (**54.6%**) | `0.2732 / 0.3760` (**27.3%**) | `0.2089 / 0.2890` (**27.7%**) | `0.2071 / 0.3640` (**43.1%**) |
| **R1** | `0.0405 / 0.1140` (**64.5%**) | `0.0898 / 0.1880` (**52.2%**) | `0.2895 / 0.3870` (**25.2%**) | `0.1955 / 0.2570` (**23.9%**) | `0.2125 / 0.3380` (**37.1%**) |
| **R2** | `0.0357 / 0.1230` (**71.0%**) | `0.0918 / 0.1880` (**51.2%**) | `0.2993 / 0.3800` (**21.2%**) | `0.1841 / 0.2500` (**26.4%**) | `0.1999 / 0.3340` (**40.1%**) |
| **R3** | `0.0253 / 0.1430` (**82.3%**) | `0.0713 / 0.1830` (**61.0%**) | `0.2488 / 0.3670` (**32.2%**) | `0.2568 / 0.3770` (**31.9%**) | `0.2110 / 0.4610` (**54.2%**) |
| **R4** | `0.0415 / 0.0820` (**49.3%**) | `0.0745 / 0.1660` (**55.1%**) | `0.2568 / 0.4040` (**36.4%**) | `0.1996 / 0.2750` (**27.4%**) | `0.2049 / 0.3580` (**42.8%**) |

All 25 continuous/graph axes exceed the `>= 15%` fair oracle headroom requirement (binding continuous axes sit in the `21.2%–27.7%` sweet spot), while the strongest partial-insight C++ ablation (`cpp_homosced`) fails 8 checks across all 5 scoring groups and all 8 other controls fail 25–30 checks.
