# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

**Task ID:** `bme-170-cvpr-tell2adapt-a-unified-framewor`  
**Theme / Stack:** `T03_MIC` / `imaging-gpu` (CPU execution: `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)  
**Verdict:** **`ready_for_luna`**  
**Audit Score:** **`96 / 100`**  
**Real Defects:** `0`

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **Seed Metadata (`seed_spec.json`):** `pub_year = 2026` (CVPR 2026, `arXiv:2603.05012v1`), official repo `https://github.com/derekshiii/tell2adapt`, pinned `head_sha = e2f1b56a6717cb34218a70d31f615bded27f851b`.
- **Full-Text Paper Artifacts:**
  - `authoring/bme-170-cvpr-tell2adapt-a-unified-framewor/paper.txt`: exists on disk, **74,337 characters** (`>= 14,000` chars).
  - `authoring/bme-170-cvpr-tell2adapt-a-unified-framewor/paper.pdf`: exists on disk, valid PDF 1.7 document (**6,902,227 bytes**, 9 pages).
- **Provenance Mapping (`PROVENANCE.md`):** Explicitly maps paper sections (§3, §3.1, §3.2, §3.3 Eqs. 1–4, §4.1–4.2 Tables 2–6 & 12, Appendix B–C) to upstream repo files (`vpr.py`, `assets/target_dist.json`, `apply_vpr.py`, `inference.py`, `Inference_metrics.py`, `tests/test_vpr.py`) and clearly separates the upstream cardiac component engine from the Round 1 three-plane cine extension.
- **Official Upstream Repo & Critical-Path Execution:**
  - `upstream-repo/` verified at exact `git rev-parse HEAD = e2f1b56a6717cb34218a70d31f615bded27f851b`.
  - `environment/component.py` (prefix through `# === CINE EXTENSION ===`) shares **217 / 238 (91.2%)** exact non-empty lines with `upstream-repo/vpr.py` (exact image normalization, 26-neighborhood connected-component labeling, 4-feature Beta log-density scoring, and shifted population-SD thresholding).
  - `environment/cardiac.json` matches `upstream-repo/assets/target_dist.json` (`MRI-Cardiac`: `left heart ventricle` and `myocardium`) bit-for-bit.
  - `environment/cine.py` loads `cardiac.json` via `ComponentRefiner.from_file` and runs `model.refine(...)` on all `3*T` frames prior to `associate` and `delineate`.
  - `tests/evaluate.py` enforces exact SHA-256 digests of all 6 immutable workspace files and the `component.py` prefix up through `# === CINE EXTENSION ===`, plus a runtime execution-path spy confirming exact call counts and ordering (`3*T` calls to `refine`, `1` to `associate`, `1` to `delineate`). Role B proved `standalone_bypass == 0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`):** Regex scan for paper title, authors, venue, arXiv/DOI, GitHub/GitLab URLs, upstream filenames (`vpr.py`, `target_dist`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs returned **0 matches**. `LICENSE` and neutral `NOTICE` are clean.
- **Entire Task Tree (`tasks/bme-170-cvpr-tell2adapt-a-unified-framewor/`):** Zero local username, hostname, group, shared-path, mirror, or provenance leaks across `environment/`, `solution/`, and `tests/`.
- **`task.toml` Compliance:** `author_name = "BME-Bench"`, `category = "T03_MIC"`, `verifier.timeout_sec = 600.0`, `environment.gpus = 0`, `cpus = 2`, `memory_mb = 4096`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Medical Image Computing:** Genuine simultaneous 3-plane short-axis cardiac cine MR slab reconstruction problem extending the pinned source-free cardiac Beta-prior component engine (`component.py` + `cardiac.json`). Solvers must jointly disambiguate LV vs pulsating mimics across 3 layers and `T` cardiac phases, invert calibrated symmetric tridiagonal SMS slice cross-talk (`u = mixing[t] S`) under Rician magnitude noise, recover subpixel nested endocardial/epicardial contours across spatial gain variation, dark intraluminal papillary bundles, moving low-contrast bands, and single-plane sector dropout, and strictly satisfy physical slab myocardial tissue-volume conservation (`<= 0.001`) under longitudinal navigator shortening `h[t]`.
- **Container & Offline Determinism:**
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, retains default root user, sets single-threaded BLAS/OMP env vars (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), and runs 100% offline deterministically (`gpus = 0`, so no GPU `docker-compose.yaml` is required).
  - Oracle peak RSS in Harbor is **554.14 MiB** (`<< 3072 MiB` / 3 GiB limit).
- **Clean Oracle Solution:** Inspected `solution/solve.sh` and `solution/extension.inc` in full (167 lines). Only appends below `# === CINE EXTENSION ===` in `component.py`; zero reads of `/tests/`, zero I/O or hardcoded secrets; implements a clean closed-cycle 3-layer Viterbi DP, exact `inv(mixing)` SMS unmixing, polar resampling, 2D+Z+T spectral regularization, concentric chart re-centering, iteratively reweighted tissue-plateau Gauss-Newton edge fitting, and exact opposite-shift myocardial volume conservation.

---

## 4. Fairness, Anti-Shortcut & Ground-Truth Spot-Check (PASS)

- **Anti-Shortcut & Non-Leakage:** `CONTRACT.md` specifies the physical observation model, exact indexing (`f = zT + t`), ray conventions, mandatory hard constraints, metric definitions, and acceptance ceilings without leaking closed-form algorithmic recipes. Not a tiny self-fuzzable or self-certifiable convex KKT puzzle.
- **Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`):**
  1. **Coordinate & Periodic Linear Rasterization (`tests/metrics.py` L149–180):** Verified offset `(r sin θ, r cos θ)` clockwise from right matches `atan2(dy, dx)`, origin `dist = 0 < r_in` is always LV, periodic linear interpolation between rays `j0` and `(j0 + 1) % 72`, strict `<` LV/wall partitioning, symmetric-difference Dice loss `|pred ^ true| / (|pred| + |true|)`, and bit-exact bounding box padding (`pad = ceil(r_max) + 1`).
  2. **Continuous Conservation & Biomechanical Metrics (`tests/metrics.py` L69–76, L183–201):** Verified `A = pi * s^2 * mean(R^2)`, `V[t] = h[t] * sum_z A[z,t,0]`, `M[t] = h[t] * sum_z (A[z,t,1] - A[z,t,0])`, `max_t |M[t]/mean(M) - 1| <= 0.001`, cyclic emptying-rate difference `(dV[(t+1)%T] - dV[t]) / (dt * mean(V_true))`, 6 sectors of 12 rays (`12k..12k+11`), and through-plane slope `(Q[z+1] - Q[z]) / h[t]` for `z = 0, 1`. All 5 pooled and 5 per-regime unrounded thresholds match `CONTRACT.md` exactly.
  3. **Simulator & Association Consistency (`tests/physics_gen.py` & `tests/evaluate.py`):** Verified `mixing[t]` is nonnegative, symmetric, tridiagonal, row-stochastic with off-diagonals `<= 0.25`, applied prior to Rician magnitude formation `rint(hypot(u + n1, n2))`; verified every study guarantees exact unique LV target within `<= 6 px` (`matches == 1`, mimics `>= 14 px` away), fair slab-level Beta identifiability under `cardiac.json`, and valid target geometry/conservation (`max_cons <= 4e-4`).
  4. **SHA-256 Digest Consistency:** Recomputed SHA-256 of all 6 immutable files (`cine.py`, `cardiac.json`, `CONTRACT.md`, `LICENSE`, `NOTICE`, `smoke.py`) and the `component.py` prefix; 7/7 match `tests/evaluate.py` exactly.
- **Fair Oracle Headroom (`>= 15%` across all 10 continuous gates, zero flaky timing checks):**
  - Pooled headrooms: LV `+24.42%`, Wall `+16.81%`, Emptying rate `+22.03%`, Sector thickness `+24.34%`, Through-plane slope `+34.56%`.
  - Worst-regime headrooms: LV `+22.37%`, Wall `+18.54%`, Emptying rate `+25.66%`, Sector thickness `+22.94%`, Through-plane slope `+39.52%`.
  - Verifier timeout (`600 s`) is `5.49x` actual oracle verification time (`109.362 s`).
- **Adversarial Wrong-Control Discrimination (`b-controls/r1/logs_final/`):** Verified **6/6** controls fail `0.0`:
  - `control1_nop`: `0.0` (`9/20`, `NotImplementedError`).
  - `control2_standalone_bypass`: `0.0` (`12/244`, fails prefix SHA-256 + association + conservation across 6/6 regimes).
  - `control3_decoupled_naive`: `0.0` (`12/244`, fails association + conservation across 6/6 regimes).
  - `control4_strong_competent`: `0.0` (`237/244`, genuinely competent 3D+T cyclic Viterbi DP + exact `inv(mixing)` + subpixel gradient + Fourier smoothing + exact conservation; fails **5/5** pooled metrics & **6/6** regimes).
  - `control5_r0_winner`: `0.0` (`12/244`, Round 0 winning solver fails hard myocardial volume conservation across **6/6** regimes).
  - `control6_a_strong_baseline`: `0.0` (`237/244`, upgraded Round 0 winner fails emptying-rate error `0.10204` vs `0.0448` pooled / `0.0526` regime across **6/6** regimes).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (all timestamps strictly post-date the latest task file edit at `2026-12-30 13:45:29 +0800`):

- **`bme-170-cvpr-tell2adapt-a-unified-framewor-oracle`** (`13:45:39`–`13:47:48`, trial `bme-170-cvpr-tell2adapt-a-unifie__Qs2dfQ8`):
  - `result.json`: `n_completed_trials = 1`, `n_errored_trials = 0`, `exception_info = null`.
  - `verifier/reward.txt`: `1.0`.
  - `verifier/results.json`: `244/244` cases passed across all 11 families (`integrity_antibypass` 10/10, `determinism_readonly` 2/2, `boundary_stability` 8/8, 6 regimes × 36 studies + 6 SLA gates, `pooled_sla` 5/5, `resource_budget` 1/1 at `554.14 MiB`), `elapsed_sec = 109.362 s`, max conservation error `1.110e-15`.
- **`bme-170-cvpr-tell2adapt-a-unified-framewor-nop`** (`13:47:57`–`13:48:19`, trial `bme-170-cvpr-tell2adapt-a-unifie__J35J54u`):
  - `result.json`: `n_completed_trials = 1`, `n_errored_trials = 0`, `exception_info = null`.
  - `verifier/reward.txt`: `0.0`.
  - `verifier/results.json`: `9/20` passed (`NotImplementedError` cleanly trapped), `elapsed_sec = 0.304 s`.

---

## 6. Final Decision

All hard-reject gates pass with zero defects and strong margin. Approved as **`ready_for_luna`** (`score = 96`).
