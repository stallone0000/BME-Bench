# Role C — Independent Engineering, Real-Systems & Anonymity Audit Report

**Task ID**: `bme-244-neurips-sctrilemma-balancing-ident` (`T05_CSB`, `compbio-gpu`, Round 1)  
**Verdict**: **`ready_for_luna`**  
**Score**: **`96 / 100`**  
**Defects**: **0**

---

## 1. Iron Law — 2025–2026 Full-Text Paper & Official Repo Verification

- **Seed & Paper Grounding**:
  - [`seed_spec.json`](file:///data/shared/benchmarks/bme-bench/authoring/bme-244-neurips-sctrilemma-balancing-ident/seed_spec.json): `pub_year = 2026` (valid in `{2025, 2026}`), NeurIPS 2026 (`scTrilemma: Balancing Identity, Invariance, and Fidelity in Single-Cell Representation Learning`).
  - [`paper.pdf`](file:///data/shared/benchmarks/bme-bench/authoring/bme-244-neurips-sctrilemma-balancing-ident/paper.pdf): Exists on disk (`1,842,184` bytes), valid PDF header (`%PDF-1.7`).
  - [`paper.txt`](file:///data/shared/benchmarks/bme-bench/authoring/bme-244-neurips-sctrilemma-balancing-ident/paper.txt): Exists on disk (`156,082` chars `>= 14,000`, `5,223` lines).
  - [`PROVENANCE.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-244-neurips-sctrilemma-balancing-ident/PROVENANCE.md): Maps 7 concrete paper sections/equations/algorithms (`§§3.1–3.2`, `§4.1 Eq (2)`, `§4.2 Eq (3)`, `§3.2 Eq (1)`, `§4.3 Eq (4) / B.3 Eq (5)`, `§§5.1–5.3 Fig 4`, `§5 RQ2–4`) to 13 upstream repository files — all 13 verified present on disk.
- **Official Repo & Critical-Path Source Integration**:
  - `upstream-repo/` exists with exact `HEAD` commit `cf906e7ee3b721e850d87ef2bec154324b526993`.
  - Direct sequence-similarity audit confirms substantive upstream source integration (anonymized, not re-skinned stubs):
    - [`environment/panel/vae.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/environment/panel/vae.py) vs `src/sctrilemma/model/vae.py`: `527 / 531` lines (`97.7%` match).
    - [`environment/panel/modules.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/environment/panel/modules.py) vs `src/sctrilemma/model/modules.py`: `51 / 51` lines (`98.0%` match).
    - [`environment/panel/loss.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/environment/panel/loss.py) vs `src/sctrilemma/model/loss.py`: `137 / 214` lines (`77.5%` match, retaining the `ZINBLoss` class).
  - Critical execution path proved non-bypassable: `PanelVAE` (`encode_panel` + `readout`) drives both candidate posterior-token optimization (`H`) and verifier evaluation across all 5 metrics; Role B's `c2c_standalone_zero_H_bypass` (oracle-grade `P` with `H = 0`) fails all 5 Expression ceilings (`0.3492 > 0.325` pooled; reward `0.0`), and `c2b_raw_counts_bypass` fails all 25/25 SLAs (`0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- Full recursive regex audit over [`tasks/bme-244-neurips-sctrilemma-balancing-ident/`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident) (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **0 matches** for paper title, author names, venue, arXiv/bioRxiv IDs, DOIs, GitHub/GitLab URLs, HTTP/HTTPS URLs, institution names, task IDs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Zero hidden or stray files in the task directory.
  - Both binary archives (`environment/panel/panel.npz` and `environment/panel/weights.npz`) have normalized `(1980, 1, 1, 0, 0, 0)` zip timestamps and empty archive comments.
  - [`task.toml`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/task.toml) has `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, and no `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Environment Gate

- **Authentic Computational & Systems Biology Problem**: Joint recovery of clean single-cell RNA-seq cellular compositions `P` (72-gene targeted panel across 6 related lineages and 3 continuous transcriptional programs) under confounded linear ambient RNA mixing, block-specific gene efficiencies, continuous technical exposure, unrecorded 2×2 binary processing effects (bead lot × RNA preservation state with cohort, condition, specimen-shared, and interaction profiles), NB overdispersion, probe failures, and excess zeros, coupled with bounded zero-token-mean posterior memory intervention `H` (`RMS <= 0.25`, `|mean_tokens| <= 1e-5`) evaluated through a frozen cross-attention Transformer VAE (`PanelVAE`).
- **Docker & Runtime Hygiene**:
  - [`environment/Dockerfile`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/environment/Dockerfile) uses authorized base image `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, and runs 100% offline deterministically on CPU (`gpus = 0`, no `docker-compose.yaml` needed).
  - Oracle peak RSS is `807.05 MiB` (`<= 3072 MiB` budget, `0` VRAM) and wall time is `55.258 s` (`10.13×` margin inside the `560 s` inner timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Anti-Shortcut**: Non-convex, confounded count deconvolution + neural Transformer VAE decoder memory optimization; not a self-fuzzable exact-output or convex KKT puzzle. [`environment/CONTRACT.md`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/environment/CONTRACT.md) clearly defines the generative domain, interface, constraints, formulas, and thresholds without leaking closed-form recipes.
- **Oracle Integrity**: Full review of [`solution/solve.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident/solution/solve.sh) confirms it patches only the body of `PanelVAE.intervene` in `/workspace/panel/vae.py`, uses pure NumPy/SciPy/PyTorch estimation + zero-token-mean Adam optimization of `H`, never accesses `/tests/`, and performs no external I/O.
- **Wrong-Control Discrimination (Verified Against `b-controls/r1_*_results.json`)**:
  - All 8 wrong controls documented in [`B-REPORT.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-244-neurips-sctrilemma-balancing-ident/B-REPORT.md) independently confirmed `reward = 0.0`:
    - `c1_nop` (11/12 pass, fails F2)
    - `c2a_prefix_bypass` (10/11 pass, fails F1 prefix hash lock)
    - `c2b_raw_counts_bypass` (39/64 pass, fails 25/25 SLAs)
    - `c2c_standalone_zero_H_bypass` (59/64 pass, fails 5/5 Expression SLAs)
    - `c3_decoupled_naive` (39/64 pass, fails 25/25 SLAs)
    - `c4_r0_sol62_winner` (Round-0 archived winner: 39/64 pass, fails all 25/25 SLAs across all 4 regimes + Pooled)
    - `c5_b_strong_competent` (48/64 pass, fails 16/25 SLAs across all 4 regimes + Pooled)
    - `c6_a_strong_competent` (49/64 pass, fails 15/25 SLAs across all 4 regimes + Pooled)
- **Oracle Headroom**: Minimum oracle headroom across all 25 continuous SLA gates is **`16.05%`** (`Ambient Expression: 0.2812 vs 0.335`), with all 25 gates strictly `>= 15%` (`16.05%–32.28%`). Zero flaky host-load microbenchmarks.

---

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks

### Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)
- **Oracle** (`synth/b-verify-jobs/bme-244-neurips-sctrilemma-balancing-ident-oracle/bme-244-neurips-sctrilemma-balan__6rbk845`):
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `n_errors = 0`.
  - `verifier/results.json`: `64/64` passed across all 7 families (`F1`–`F7`) and 24 hidden cohorts (`+` boundary Call 0 and repeat determinism Call 25), `elapsed_sec = 55.258`, `peak_rss_mib = 807.05`.
- **Nop** (`synth/b-verify-jobs/bme-244-neurips-sctrilemma-balancing-ident-nop/bme-244-neurips-sctrilemma-balan__DdCCVKf`):
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `n_errors = 0`.
  - `verifier/results.json`: `11/12` passed (`F1` passes, `F2` fails cleanly on `NotImplementedError`).

### Direct Ground-Truth Spot-Checks (`tests/run_eval.py` vs `environment/CONTRACT.md`)
1. **Immutable File Hashes & Exact Prefix Lock (`run_eval.py` lines 23–36, 152–191)**: Independently recomputed SHA-256 digests for all 7 fixed files and the `20,908`-byte prefix of `environment/panel/vae.py`; all 8 hashes match byte-for-byte, with byte `20,908` ending immediately after the `def intervene(...):\n` signature line.
2. **Context Metric Formula (`run_eval.py` lines 802–810 vs `CONTRACT.md` #3)**: Verified algebraic equivalence between cell-count-weighted group RMS of 24-dim mean `E` vectors and `sum_g ||sum_{i in g} E_i||_2 / (N * sqrt(24))`, grouped by `(block, z1, z2)`. Exact match.
3. **Expression & Readout Pipeline (`run_eval.py` lines 768–779, 812–817 vs `CONTRACT.md` #4)**: Confirmed `encode_panel` runs on `[P; Y]` in `float32`, `Q0` is decoded from unadjusted `z[:N]`, `H` is added in `float32` to `z[:N]` only, readouts convert to `float64`, and `sqrt(L(Q,Y)/(2N)) + 0.25 * L(Q,P)/max(L(Q0,P), 1e-12)` uses unrescaled `P.astype(np.float64)`. Exact match.
4. **Contrast Metric & Block Mapping (`run_eval.py` lines 819–832 vs `CONTRACT.md` #5)**: Confirmed `donor = block // 4`, `cond = (block % 4) // 2`, equal-cell-weight pooling across replicate sublibraries within each `(donor, cond, lineage)` with `>= 4` cells per condition (`>= 8` eligible pairs enforced), and unweighted RMS across eligible `(donor, lineage) × gene` entries on `D = log1p(10000*Q) - log1p(10000*Y)`. Exact match.
5. **All 25 SLA Ceilings & Generative Regime Bounds (`run_eval.py` lines 53–90, 297–617 vs `CONTRACT.md`)**: Every single ceiling matches the `CONTRACT.md` table verbatim (inclusive unrounded `float64` `<=`), and all regime generative scales (`u_coh`, `u_cond`, `u_spec`, `u12`, `w` clip `±2.3`, `bio_eps` SD `0.08`, `track` SD `0.32`, `tracer` SD `0.045` clipped to `[0, 0.65]`) lie strictly within documented specifications.
