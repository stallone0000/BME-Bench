# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-249-naturecommun-airqtl-dissects-cell`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only, `cpus=2`, `memory_mb=4096`, `gpus=0`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification

- **Seed metadata (`seed_spec.json`)**: `pub_year = 2025`, *Nature Communications* (`DOI 10.1038/s41467-025-66214-9`; bioRxiv full-text Jan 17, 2025, `10.1101/2025.01.15.633041`), official repo `https://github.com/grnlab/airqtl`, `head_sha = 5f75fb76f855ba6019f0a67a8a3d308990d8d47e`.
- **Full-text artifacts on disk**:
  - `authoring/bme-249-naturecommun-airqtl-dissects-cell/paper.txt`: **116,281 bytes** (`>= 14,000` chars, 5,279 lines), verified authentic Methods/AIR/LMM/simulation full text matching `PROVENANCE.md` line citations.
  - `authoring/bme-249-naturecommun-airqtl-dissects-cell/paper.pdf`: **33,813,345 bytes**, valid PDF 1.5, **44 pages** (`pdfinfo` title matches seed metadata).
- **Provenance mapping (`PROVENANCE.md`)**: Concrete mapping from Paper Methods sections & Equations (`AIR`, `LMM Eq. 2`, `State specificity Eq. 1`, `Simulation Eqs. 3–4`, `Statistical performance Eq. 6`, `cGRN`) to exact `upstream-repo/src/airqtl/` modules (`kinship.py`, `heritability.py`, `association.py`, `sim.py`, `op.py`, `air.py`).
- **Upstream repository & critical-path integration**:
  - `upstream-repo/` `git rev-parse HEAD` == `5f75fb76f855ba6019f0a67a8a3d308990d8d47e` (exact match).
  - Protected prefix of `environment/kinship.py` (`def eigen(...)`) is a **verbatim substring** of `upstream-repo/src/airqtl/kinship.py`.
  - Protected prefix of `environment/heritability.py` (`def prod(...)`) is a **verbatim substring** of `upstream-repo/src/airqtl/heritability.py`.
  - Both upstream kernels execute on the critical path inside `environment/bridge.py` (`kinship.eigen` count-rescaled reduced kinship SVD + `heritability.prod` Woodbury precision inverse `(k + diag(1/counts))^{-1}`), verified via SHA-256 prefix checks and runtime call-count instrumentation in `tests/verify.py` (`2_standalone_bypass` rejected `0.0` at `integrity_and_staging`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- Full recursive case-insensitive scan of `tasks/bme-249-naturecommun-airqtl-dissects-cell/` for paper title (`airqtl`), author (`lingfei`), org/repo (`grnlab`, `github`, `gitlab`), venue (`nature commun`), DOIs/IDs (`10.1038`, `s41467`, `10.1101`, `633041`, `biorxiv`, `arxiv`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal paths/groups (`labdata`, `/data/shared`), and mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **ZERO matches**.
- `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and has **no `[verifier.environment]`**.
- No task-root `README.md` or stray authoring files exist inside `tasks/bme-249-naturecommun-airqtl-dissects-cell/`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic BME computation**: Genuine paired-state single-cell cis-eQTL mixed-model statistical genomics problem built directly around the upstream `airqtl` repeated-observation LMM linear algebra kernels (`kinship.eigen` and `heritability.prod`). Solving the task requires coupled single-cell technical burst filtering, smooth nonlinear gene/state quality denoising, paired-state donor manifest permutation reconciliation (both independent and correlated sample-sheet errors) via residual donor covariance + local cis-genetic fingerprints, broad expression program extraction, heteroscedastic paired covariance adaptation against the fixed input-count diagonal noise term, and bivariate multi-variant sparse cis-eQTL estimation from sufficient statistics `(gram, cross, energy, df)`.
- **Container hygiene (`environment/Dockerfile`)**:
  - Uses authorized `bmebench-base-compbio-gpu:arm64` base image.
  - Keeps default `root` user (required for Harbor Codex and unprivileged `uid/gid 65534` worker isolation in `bridge.py`).
  - Pins 2 CPU threads (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), runs 100% offline deterministically, CPU-only (`gpus=0`, no `docker-compose.yaml` needed).
  - Oracle peak RSS is `270.44 MiB` (`verifier=270.44 MiB`, `child=244.95 MiB`), well below both the `384 MiB` verifier limit and the `3 GiB` benchmark cap.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Anti-shortcut & recipe hygiene**: `CONTRACT.md` clearly defines the scientific targets, data geometry, bounds, invariance tests, and scoring metrics without leaking algorithmic recipes (no closed-form Huber schedule, assignment solver, leave-one-donor-out cis matching, whitened SVD, `10*cov - diag(1/counts)` scaling, or slab-and-spike bivariate quadrature recipe).
- **100% fairness & headroom**: Every tested requirement, bound, invariance tolerance, metric formula, regime/pool/worst limit, wall budget (`400s`), and RSS budget (`384 MiB`) in `tests/verify.py` matches `instruction.md` + `environment/CONTRACT.md`. All 12 continuous accuracy thresholds maintain **`15.2%–36.5%`** fair oracle headroom (`15.2%–25.9%` on Pool limits, `19.5%–36.5%` on Worst-regime limits).
- **Oracle cleanliness (`solution/`)**: `solve.sh` only strips below `# --- extension ---` and appends `prepare.py` and `infer.py` into `/workspace/kinship.py` and `/workspace/heritability.py`. Zero `/tests/` access, zero side channels, deterministic.
- **Wrong-control discrimination (`b-controls-v2/summary.json`)**: All **7** wrong controls scored **`0.0`** against the frozen verifier:
  - `1_nop` (`3/52`), `2_standalone_bypass` (`0/1` at `integrity_and_staging`), `3_decoupled_static` (`10/52`, fails 7 families).
  - Three genuinely competent baselines fail `0.0` across `3–7` hidden families: `4_strong_competent_per_state_bma` (`24/52`, 7 families), `5_strong_competent_indep_align_biv_bma` (`19/52`, 7 families), and `7_strong_competent_joint_align_homosced_k_biv_bma` (`48/52`, fails `asymmetric_recovery`, `variable_precision`, and `pool_restricted`).
  - Round-0 winning strategy `6_r0_sol62m_winner` decisively fails **`0.0`** (`19/52`, failing all 6 hidden regimes + pooled accuracy).

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts

Verified directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (and confirmed `tests/test.sh` `sha256: 21c226b8...` and `tests/verify.py` `sha256: 0f1efef8...` mtimes strictly precede both Harbor trial completion timestamps):

| Run | Harbor `reward.txt` | `exception_info` | Checks Passed | Wall Time | Peak RSS |
|---|---:|---|---:|---:|---:|
| `oracle` (`__fNc6DNN`) | **`1.0`** | `null` (`0` errors) | `52 / 52` (all 10 families) | `183.271s / 400.0s` | `270.44 MiB / 384.0 MiB` |
| `nop` (`__cQhs3eN`) | **`0.0`** | `null` (`0` errors) | `3 / 52` (`49` failed) | `1.983s / 400.0s` | `65.12 MiB / 384.0 MiB` |

Oracle invariance/determinism probe readings from `verifier/results.json`: `probe_stage2_isolated` repeat diff `0.000e+00`, `probe_determinism` `0.000e+00` (`<= 1e-9`), `probe_cell_permutation` RMS `0.000000` (`<= 0.005`), `probe_allele_flip` RMS `0.000000` (`<= 0.005`).

---

## 6. Ground-Truth Spot-Check (`tests/verify.py` vs `environment/CONTRACT.md`)

1. **Protected kernel & covariance contract (`InstrumentedBridge`, `verify.py` lines 105–183)**: Verifies exact SHA-256 of `bridge.py` (`73ec1f58...`), `kinship.py` prefix (`1369c517...`), and `heritability.py` prefix (`7b6bdda9...`) — all three hashes independently recomputed and confirmed against `environment/`. Verifies `kinship.eigen` and `heritability.prod` each execute exactly once per `evaluate()`, and checks `eigvalsh(k, UPLO="L") in [1e-5, 50.0]`, `|k - k.T| <= 1e-9`, `|z|, |c| <= 100.0`, `|beta| <= 1.5`. Matches `CONTRACT.md` verbatim.
2. **Allele-flip equivariance probe (`probe_allele_flip`, `verify.py` lines 805–820)**: Recodes `g_flip = (2 - dosage).astype(np.int8)`, evaluates both, masks to `nz_mask = beta_true != 0.0`, and asserts `sqrt(mean((b_orig[nz_mask] + b_flip[nz_mask])**2)) <= 0.005`. Exact match with `CONTRACT.md`.
3. **Cohort error metrics & regime/pool/worst aggregation (`score_cohort` & main loop, `verify.py` lines 527–554, 862–931)**: Subtracts `mu_latent` from unprojected `z`, row-centers over donors per gene-state, and computes RMS over `M x 2 x D`; computes `sqrt(mean(0.5*(e0^2 + e1^2)))` separately over exact truth classes (`shared`, `restricted`, `reversed`, `null`); computes `sqrt(mean((e1 - e0)^2))` over `m_shared | m_null`; averages cohort square-root errors per regime (`<= WORST_LIMITS`) and averages the 6 regime means for `pool` (`<= POOL_LIMITS`) with inclusive `<=` bounds. Exact match with `CONTRACT.md`.

---

## Verdict

All hard gates pass with zero defects. Approved as **`ready_for_luna`** (`score: 96`).
