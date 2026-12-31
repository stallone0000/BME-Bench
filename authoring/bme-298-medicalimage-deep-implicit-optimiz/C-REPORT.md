# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-298-medicalimage-deep-implicit-optimiz`

## Verdict: `ready_for_luna` — Score: **96 / 100**

Zero real defects found across paper/repository grounding, Day-1 anonymity hygiene, real-BME-systems authenticity, `CONTRACT.md`–verifier alignment, anti-shortcut discrimination, and native Harbor 0.28.0 receipts.

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

- **Publication Year & Full Text**:
  - `seed_spec.json`: `pub_year = 2025` (*Medical Image Analysis*, 2025, DOI `10.1016/j.media.2025.103577`, arXiv `2406.07361v4`, 3 May 2025).
  - `authoring/bme-298-medicalimage-deep-implicit-optimiz/paper.txt`: exists on disk (137,797 chars, well above the 14,000-char minimum).
  - `authoring/bme-298-medicalimage-deep-implicit-optimiz/paper.pdf`: exists on disk (13 MiB, valid `PDF document, version 1.5`, 36 pages).
- **Provenance Mapping (`PROVENANCE.md`)**:
  - Explicitly maps paper sections, equations, figures, and algorithms (§3.1 Eq 1, §3.2 Eq 4, Fig 2, §3.5, Appendix A.2 Alg 2; §§3.3–3.4 Eqs 5–16, §§3.6.1–2, §4.8, Alg 3; Eqs 2–3, §3.5, §3.6.3, Fig A.18; §§4.2–4.7 Tables 1–3 & A.5) to exact files in `upstream-repo/`.
- **Official Upstream Repository (`upstream-repo/`)**:
  - Exists on disk; `git rev-parse HEAD` verified as `4dddc40f16a35d6a63ff1e059d4a39b97a14f4ed` (exact match to `seed_spec.json` and `PROVENANCE.md`).
  - Substantive source-code integration on the critical execution path:
    - `environment/solver/diffeo.py`: 31/74 (41.9%) non-empty lines shared verbatim with `upstream-repo/solver/diffeo.py` (`IFTLayer` implicit differentiation VJP backward pass, `multi_scale_warp_solver`, separable gradient/warp filtering).
    - `environment/solver/sampling.py`: 36/40 (90.0%) non-empty lines shared verbatim with `upstream-repo/solver/naive_grid_sample.py` (`bilinear_grid_sampling` for second-order IFT gradients).
    - `environment/solver/utils.py`: 104/105 (99.0%) non-empty lines shared verbatim with `upstream-repo/solver/utils.py` (`v2img_2d`, `img2v_2d`, `gaussian_1d`, `separable_filtering`).
    - `environment/models/lku2d.py`: 33/42 (78.6%) non-empty lines shared verbatim with `upstream-repo/models/lku2d.py` (`LK_encoder`).
  - Critical-path lock: `tests/verify_main.py` verifies exact SHA-256 digests of all four `solver/*.py` files, rejects any extra `.py` files under `solver/`, runs `FeatureBank` in an isolated worker (`tests/extract_worker.py`) returning only dense float32 feature tensors, and executes `solver.diffeo.register(features, marks)` for scoring (`ctrl2_bypass = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- Full recursive case-insensitive scan across the entire `tasks/bme-298-medicalimage-deep-implicit-optimiz/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **0 matches** for:
  - Paper title, authors (`Jena`, `Chaudhari`, `Chuadhari`, `Gee`, `Rohit`, `Pratik`), venue (`Medical Image Analysis`), repo (`rohitrango`), DOI (`10.1016`, `103577`), arXiv/bioRxiv IDs (`2406.07361`), or any `http://`/`https://`/`github.com`/`gitlab.com` URLs.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `task.toml` specifies `author_name = "BME-Bench"`, `category = "T03_MIC"`, `difficulty = "hard"`, and has no `[verifier.environment]` block.
- All 11 SHA-256 digests in `PUBLIC-HANDOFF.md` verified `OK` against the current `tasks/bme-298-medicalimage-deep-implicit-optimiz/` files.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Engineering Computation**:
  - Paired short-axis cardiac tagged MR myocardial motion & finite-strain recovery (`q(p) = p + u(p)`, Green-Lagrange finite strain `E(V) = (J^T J - I)/2`, area change `det J(V)`, complex harmonic phase transport with smooth `B0`/gradient drift `||grad b|| < 0.05`, spatially fading amplitudes, transmural signal dropout `W`, superposed tissue ghost interference, and up to 1/3 corrupted sparse landmarks) coupled directly to the upstream two-scale implicit-differentiation registration backend (`solver.diffeo.register`).
  - Not a synthetic JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, keeps the default `root` user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, and runs 100% offline deterministically on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
  - Combined worker + verifier peak RSS is `1082.79 MiB` (`<= 3072 MiB` / `3 GiB` limit).
  - `solution/solve.sh` and `solution/material.py` perform clean physics-grounded estimation with zero test inspection, zero hardcoding, and zero bypasses.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

- **No Algorithm Leakage / Non-Triviality**:
  - `environment/CONTRACT.md` specifies the physical acquisition model, API, coordinate conventions, exact downstream registration engine, and metric definitions without leaking any solver recipe (no mention of polar Fourier modes, 3-track consensus seeding, phase-increment slope reconciliation, or spatial consistency weighting).
  - Not self-fuzzable and not a self-certifiable convex KKT problem.
- **Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)**:
  1. *Jacobian, Green-Lagrange strain `E(V)`, and 4-neighbor interior `I`* (`tests/verify_main.py:124-149`): Centered differences `0.5*(V[+1] - V[-1])` use full-frame values including boundary neighbors outside `M` (safe because `generate_cases.py` keeps `>= 5` px border clearance); `J = I + DV` has rows in component order `(x, y)` and columns in derivative order `(x, y)`; `E = 0.5*(J^T J - I)`; all evaluated in `float64`. Matches `CONTRACT.md` exactly.
  2. *Unclipped continuous tag mismatch over `M \ W` & Laplacian roughness* (`tests/verify_main.py:153-171`): Evaluates the analytic noise-free phase field `eval_phase` directly at `p + U` and `q(p)` without coordinate clipping over `M & (~W)`, computes `2 |sin((theta(p+U) - theta(q(p)))/2)|` averaged across both directions, and computes 4-neighbor discrete Laplacian norm over `I`. Matches `CONTRACT.md` exactly.
  3. *Generator physical invariants & thresholds* (`tests/generate_cases.py`, `tests/verify_main.py`, `tests/extract_worker.py`): Verified `pitch in [4, 9]`, `||grad b_j|| < 0.049 < 0.05`, additive noise `sigma <= 0.30`, principal amplitude `<= 1.2`, true `||u|| < 16.0 < 17.0`, `12 <= K <= 32`, outliers `<= floor(K/3)`, discrete bounds (`det J >= 0.39`, `||U|| <= 17.0`), determinism (`<= 1e-5` on reversed `[71, 35, 0]`), and all 5 pooled + 5 per-regime limits match `CONTRACT.md` verbatim.
- **Headroom & Competent-Baseline Discrimination**:
  - Pooled oracle headroom: `22.32%` (`wall_mm`), `23.71%` (`area_err`), `23.42%` (`strain_err`), `23.03%` (`tag_mis`), `23.86%` (`rough`) — all comfortably `>= 15%`. Worst-regime headroom is `>= 22.23%`. Unseen-seed holdouts (`98765432`, `20270107`, `20270108`) also pass `73/73` with `>= 21.7%` pooled headroom.
  - Verified Role B's `b-controls/` implementations and discrimination results: `nop = 0.0` (6/73), `standalone-bypass = 0.0` (4/73), `ctrl3_wrapped_tags = 0.0` (7/73), `ctrl3b_marks_only = 0.0` (20/73), plus **two genuinely competent heuristic baselines** failing `0.0`:
    - `ctrl4_strong_competent.py` (demodulated classical HARP + RANSAC-affine + exact thin-plate biharmonic): `0.0` (23/73, fails all 12 hidden regimes + pooled + `max_norm`).
    - `probe_solvable.py` / `ctrl5_strong_polar_harp` (polar Fourier + quadratic radial modes + RANSAC-affine + joint IRLS without spatial ghost consistency or slope reconciliation): `0.0` (69/73, fails `R07` and pooled `wall_mm`/`strain_err`).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run Needed)

Inspected directly under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle trial** (`bme-298-medicalimage-deep-implicit-optimiz-oracle/bme-298-medicalimage-deep-implic__mvZUCS7`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `exception_info = null`, `reward_valid = true`, `task_checksum = e11e9af81163e3d6e948424b1deef8175426896624739d2b10619d8b2122add7`
  - `verifier/results.json`: `73/73` pass (`0` fail), 72 pairs across 12 regimes, `total_elapsed_sec = 20.996s` (`9.62s` extract + `7.682s` register), `combined_peak_rss_mib = 1082.79 MiB`.
- **Nop trial** (`bme-298-medicalimage-deep-implicit-optimiz-nop/bme-298-medicalimage-deep-implic__MWQv585`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `exception_info = null`, `reward_valid = true`, identical `task_checksum = e11e9af81163e3d6e948424b1deef8175426896624739d2b10619d8b2122add7`
  - `verifier/results.json`: `6/73` pass (`67` fail), `total_elapsed_sec = 19.893s`, `combined_peak_rss_mib = 1084.12 MiB`.
- **Freshness check**: Latest mtime in `tasks/bme-298-medicalimage-deep-implicit-optimiz/` is `2026-12-31 18:58:13 +0800`, preceding Harbor trial start (`2026-12-31 19:03:33 +0800`), confirming receipts match the exact current task tree.

---

## Summary

All hard-reject gates, authenticity checks, anonymity checks, ground-truth spot-checks, and native Harbor 0.28.0 receipts pass cleanly with zero defects. Approved as `ready_for_luna`.
