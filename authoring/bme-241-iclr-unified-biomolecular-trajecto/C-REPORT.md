# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-241-iclr-unified-biomolecular-trajecto`

**Verdict**: **`ready_for_luna`**  
**Audit Score**: **96 / 100**  
**Defects**: **0**  
**Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU execution on `bmebench-base-compbio-gpu:arm64`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Verification (PASS)
- **Seed metadata (`seed_spec.json`)**: `pub_year = 2026`, venue `ICLR` (arXiv `2602.07588v2`), official repo `https://github.com/yaledeus/pvb` pinned to `head_sha = c08e5e3cd49d45c6d748387e78224843bd356f50`.
- **On-disk paper artifacts**:
  - `authoring/bme-241-iclr-unified-biomolecular-trajecto/paper.pdf`: exists, valid PDF 1.7 document (`%PDF-1.7`, 14 pages, 8,911,864 bytes).
  - `authoring/bme-241-iclr-unified-biomolecular-trajecto/paper.txt`: exists, **90,361 bytes** (`>= 14,000` chars), full text of *Unified Biomolecular Trajectory Generation via Pretrained Variational Bridge* (ICLR 2026).
- **Provenance mapping (`PROVENANCE.md`)**: Concrete mapping from paper sections/equations (§3.1, §3.2 Eqs. 1–7, §4.1, Appendices B.1, C.1–3, E.1, E.4, F.3–7, G.3) to upstream repo files (`module/interpolant_matcher.py`, `utils/geometry.py`, `module/model.py`, `module/graph.py`, `module/torchmd_et.py`, `eval_prot.py`, `infer_prot.py`, `eval_complex.py`, `eval_dock.py`). All 9 referenced upstream files were verified present on disk in `upstream-repo/`, and `git rev-parse HEAD` matches `c08e5e3cd49d45c6d748387e78224843bd356f50`.
- **Substantive upstream source integration on critical path**:
  - `environment/interpolant_matcher.py` directly embeds `StochasticInterpolantMatcher` from `upstream-repo/module/interpolant_matcher.py` (LF normalized, adding only the `recover` hook). Its 4,037-byte immutable prefix matches SHA-256 `bc6cecacf25d2612ba17bc616a4038637e061f3bc8380245c500898f7db97db7` pinned by `tests/run_verifier.py`.
  - `environment/geometry.py` directly embeds `kabsch_numpy` from `upstream-repo/utils/geometry.py` (SHA-256 `695534bee39978d300d2c82f2f8e60b52055e2d8a7c039bcff8f0a8c8a239a6e`).
  - `tests/run_verifier.py` enforces prefix/file immutability, singleton class identity, zero method shadowing, and cross-checks `expectation_on_den` and `drift` against an independent reference (`ctrl2_standalone_bypass` verified `0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Full-tree scan of `tasks/bme-241-iclr-unified-biomolecular-trajecto/`**:
  - **Zero** occurrences of paper title, author names (`Ziyang`, `Wenbing`, `Yang Liu`), venue (`ICLR`), arXiv ID (`2602.07588`), DOI, repo slug (`yaledeus`, `pvb`), URLs (`http://`, `https://`, `github.com`, `gitlab.com`, `arxiv`, `biorxiv`), upstream model/dataset names (`dyVAE`, `dyAdjMatch`, `mdCATH`, `MISATO`, `PDBBind`). *(Only case-insensitive substring match to `ATLAS` was the unrelated differential-geometry helper `def atlas(ref,bank)` in non-agent-visible `solution/method.py`.)*
  - **Zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, no `[verifier.environment]`, clean resource spec (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Genuine structural-biology / biomolecular dynamics inverse problem**: Conditional recovery of a 4-chain rigid α-helical assembly (`N=52` Cα atoms, `F=144` transitions at 100 ps lag, `B=256` static conformations) through the upstream stochastic interpolant bridge operator (`INTERP_MATCHER.expectation_on_den`, `INTERP_MATCHER.drift`) and Kabsch proper rigid alignment (`kabsch_numpy`). Captures curved hinged/supercoil/axial-spin collective modes, damped inertial non-stationary dynamics with stiffness/equilibrium shifts, per-record unknown $SO(3)\times\mathbb{R}^3$ poses, stochastic bridge noise, sparse encoder & intermediate outliers, transient whole-helix registration shifts, consecutive full-chain dropouts, steric clash (`>= 3.0 Å`) and Cα–Cα bond (`<= 4.19 Å`) invariants, and inter-chain `< 10 Å` contact fidelity.
- **Dockerfile & runtime compliance**:
  - Uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread BLAS/OMP/MKL/Torch caps, `PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically.
  - Peak RSS under native Harbor oracle run is **536.03 MiB** (`<= 3072 MiB` budget) and runtime is **11.948 s** (`50.2×` margin below 600 s timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)
- **Anti-shortcut & non-leakage**: Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem. `environment/CONTRACT.md` defines the physical generative process, interface, consistency checks, geometry constraints, and scoring ceilings without leaking solver algorithms (no mention of quadratic chart fitting, banded Cholesky spline penalties, leave-one-helix-out consensus, or IRLS weights).
- **Oracle cleanliness**: `solution/solve.sh` cleanly replaces only the `def recover` suffix of `/workspace/interpolant_matcher.py` with `solution/method.py` (preserving the exact 4,037-byte upstream prefix). `solution/method.py` uses only NumPy/SciPy on its call arguments, touches no files or `/tests/`, and is deterministic (`<= 1e-9` repeat diff across 119 intervening calls).
- **Baseline discrimination (`b-controls/controls_summary.json` & `B-REPORT.md`)**:
  - `ctrl1_nop`: `0.0` (`5/143`)
  - `ctrl2_standalone_bypass`: `0.0` (`5/143`, caught by anti-bypass check)
  - `ctrl3_decoupled_static_naive`: `0.0` (`126/143`, fails 5/5 pooled SLAs & 12/12 regimes)
  - `ctrl4_strong_huber_pca_rigid` (3-mode PCA + precision-weighted Huber-IRLS SE(3) + L2 spline + rigid projection): `0.0` (`126/143`, fails 5/5 pooled SLAs & 12/12 regimes)
  - `ctrl5_strong_ransac_pca` (chain-pair RANSAC + coherent shift rejection + Tukey biweight + 3-mode PCA): `0.0` (`90/143`, fails 12/12 regimes)
  - `ctrl6_strong_myopic_ewma_quad` (quadratic manifold + shift suppression + rigid projection + precision-weighted SE(3) + zero-phase EWMA): `0.0` (`136/143`, fails 2 pooled SLAs `obs_frame=0.41854>0.413`, `chain_gaps=0.18325>0.180` and 5 regimes `R06, R07, R09, R11, R12`)

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run Needed)
Inspected `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-241-iclr-unified-biomolecular-trajecto-{oracle,nop}` directly:
- **Harbor `oracle`** (`bme-241-iclr-unified-biomolecula__TRc8498`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `n_completed_trials: 1`, `n_errored_trials: 0`
  - `verifier/results.json`: `143 / 143` passed (`0` failed) across all 14 families (`integrity_and_contract` 6/6, `R01`–`R12` 11/11 each, `pooled_contract_slas` 5/5), `elapsed_sec = 11.948`, `peak_rss_mib = 536.03`.
  - **Oracle headroom** (all `>= 15%` fair margin):
    - `obs_frame`: pooled `0.28750 <= 0.413` (**30.39%**), worst regime `R07 = 0.32406 <= 0.459` (**29.40%**)
    - `internal`: pooled `0.11920 <= 0.156` (**23.59%**), worst regime `R07 = 0.12535 <= 0.165` (**24.03%**)
    - `motion`: pooled `0.15657 <= 0.201` (**22.10%**), worst regime `R07 = 0.16497 <= 0.216` (**23.62%**)
    - `contact`: pooled `0.00311 <= 0.00429` (**27.43%**), worst regime `R07 = 0.00332 <= 0.00473` (**29.88%**)
    - `chain_gaps`: pooled `0.14469 <= 0.180` (**19.61%**), worst regime `R11 = 0.15993 <= 0.195` (**17.98%**)
- **Harbor `nop`** (`bme-241-iclr-unified-biomolecula__ARJsdJi`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `n_completed_trials: 1`, `n_errored_trials: 0`
  - `verifier/results.json`: `5 / 143` passed, `138 / 143` failed, `elapsed_sec = 3.802`, `peak_rss_mib = 498.14`.

---

## 6. Ground-Truth Spot-Checks (`tests/run_verifier.py` vs `environment/CONTRACT.md`)
1. **Interpolation time bounds & drift consistency**: All 12 regimes draw `t` strictly inside `(0.09, 0.91)` (`[0.095, 0.905]` at extremes) and `sigma <= 1.0` (`0.88–0.96`). For `t in (0.09, 0.91)`, `sqrt(t*(1-t)) >= 0.2862 > 0.1`, so `stable=True` matches the exact bridge amplitude without clipping. Both `expectation_on_den` (`atol=1e-7, rtol=0`) and `drift` match `StochasticInterpolantMatcher` verbatim and cross-check against independent reference functions.
2. **Alignment & 5 metric formulas**: `score_case` aligns each frame `P[k]` and `G[k]` to `ref` via `geometry.kabsch_numpy(frame, ref)[0].astype(np.float64)` (preserving exact float32 rounding and SVD conventions as specified), computes unaligned float64 `obs_frame` RMS, aligned `internal` RMS, `E[3:] - E[:-3]` lag-3 `motion` RMS (`k=0..F-4`), strict `< 10.0 Å` unaligned unordered inter-chain `contact` disagreement (including missing sites), and full-chain gap `chain_gaps` RMS over `(k, c)` with all 13 mask entries False. All 5 pooled and regime ceilings match `CONTRACT.md` verbatim.
3. **Corruption ordering & masking**: `generate_case` applies `N(0, 0.5)` encoder noise and sparse `enc_out` perturbations to `y0` *before* drawing `yt = (1-t)y0 + tG + gamma_t * eps`, then applies `mid_out` to `yt`, applies shared single-helix translation shifts to both `y0` and `yt`, and zeroes `y0[~mask]` and `yt[~mask]` *last* — matching every word of `CONTRACT.md`.

---

## Final Decision
Zero defects found across provenance, anonymity, real-systems authenticity, fairness, baseline discrimination, and native Harbor 0.28.0 receipts. Approved as **`ready_for_luna`** with score **96 / 100**.
