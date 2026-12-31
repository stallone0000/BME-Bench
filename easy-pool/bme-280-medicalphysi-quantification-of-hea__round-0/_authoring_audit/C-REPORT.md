# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-280-medicalphysi-quantification-of-hea`

**Verdict**: **`ready_for_luna`** | **Score**: **`96 / 100`** | **Defects**: **`0`**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Upstream Repo Verification — PASS
- **Publication Metadata**: `seed_spec.json` records `pub_year = 2026` (JACMP 2026, 27(1), `e70465`, DOI `10.1002/acm2.70465`; full-text preprint `arXiv:2507.13630v1`, typeset Sep 2025).
- **Full-Text Artifacts on Disk**:
  - `authoring/.../paper.txt`: Present (symlink to prefetched), **77,777 bytes** / 3,212 lines (`>= 14,000` chars required).
  - `authoring/.../paper.pdf`: Present (symlink to prefetched), valid **PDF 1.7, 26 pages, 6.24 MB** (`pdfinfo` verified).
  - `authoring/.../PROVENANCE.md`: Explicitly maps concrete paper sections, figures, and tables (`II.C & Fig 2A`, `II.C.1 & Fig 2B & IV`, `II.D.1–2 & Table 1`, `II.D.3 & Table 1`, `II.D.4–6`, `II.E.1–2, II.F, III, IV, Fig 4, Tables D–F`) to upstream repository scripts and line ranges (`scripts/treatment_mask_contouring.py`, `scripts/helpers.py`, `scripts/pipeline_*.py`, `scripts/get_slopes.py`).
- **Official Upstream Repo & Critical-Path Integration**:
  - `authoring/.../upstream-repo/`: Present, `git rev-parse HEAD` verified as exact `0a713611d45b26b6a870a9d952e42c3a951edaa7`.
  - `tasks/.../environment/helpers.py` (3,951 bytes, SHA-256 `9763bd467ccd0f0a5d2568e11e80107c299b40092fb53215b9c073ed4f1a69bf`) and `tasks/.../environment/get_slopes.py` integrate substantive GPL-3.0 measurement code adapted directly from `upstream-repo/scripts/helpers.py` (`get_contour_z_spacing`, `trim_contours_to_match_z`, `get_min_mandible_slice`, `trim_contours_to_match_zs_neck`, `get_dist_mask_body`, `get_distances_of_points_from_cloud`, `get_distances_from_contours`) and `upstream-repo/scripts/get_slopes.py` (`get_domain_from_keys`, `get_patient_slope_for_num_fx`).
  - Both `control2a_standalone_bypass` and `control2b_monkeypatch` fail cleanly (`reward = 0.0`) under `IsolatedRunner` (suffix-only isolated `PYTHONPATH` + pre/post bytecode signature verification on all 10 upstream functions).

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS
- Scanned all files under `tasks/bme-280-medicalphysi-quantification-of-hea/` (`instruction.md`, `task.toml`, `environment/**`, `solution/solve.sh`, `tests/**`):
  - **Zero leaks** of paper title, author names, affiliations, venue names, DOI, arXiv/bioRxiv IDs, or GitHub/GitLab URLs.
  - **Zero leaks** of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
  - `environment/LICENSE.txt` contains only the verbatim FSF GPLv3 text with zero provenance/local leaks.
  - `task.toml` has `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and no `[verifier.environment]`.

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS
- **Authentic BME Physics & Clinical Geometry**: Solves a genuine adaptive head-and-neck radiotherapy CBCT inverse problem—recovering planning-frame skin surfaces across longitudinal fractions under yielding thermoplastic shell contact, residual xy setup translation with correlated bony landmark outliers, absolute-radius multi-frequency concentric ring artifacts, oscillatory streaks, finite Gaussian PSF blur, shading, and truncated-FOV missing sectors—feeding directly into upstream radiotherapy metrics (signed bilateral 3D PTV clearance, 8-sector mask looseness gap, mandible-referenced neck area percentage change, and longitudinal trend).
- **Dockerfile & Runtime**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64` (verified present locally), keeps default `root` user, pins 2 CPU threads (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), runs 100% offline deterministically, and stays far within the `3 GiB` RAM limit (oracle peak RSS: `204.77 MiB`).

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit — PASS
- **Non-Trivial & Recipe-Free**: `CONTRACT.md` defines geometry, acquisition physics, input/output schemas, metric formulas, and acceptance criteria completely and fairly without leaking closed-form solver recipes. The coupled nonlinear inverse problem is neither self-fuzzable nor a trivial convex KKT check.
- **Oracle Integrity (`solution/solve.sh`)**: Audited all 249 lines—pure NumPy/SciPy/Numba physics solver (FFT absolute-radius harmonic ring removal, dual contact/gap Gaussian-convolved profile deblending, IRLS bony translation + Catmull-Rom inverse polar resampling, and thin-plate spatiotemporal regularization/inpainting). Zero `/tests/` reads, zero cheating.
- **Fair Headroom**:
  - Pooled oracle headrooms: Skin `43.09%`, Detail `42.25%`, Target `43.85%`, Mask `34.71%`, Area `29.20%`, Trend `39.26%`.
  - Worst individual regime headroom: **`21.87%`** (`R02_tight_contact_shell` Area `0.1719 <= 0.220`), exceeding the `>= 15%` requirement across all 12 regimes × 6 metrics.
  - Pointwise safeguards: `max|D| = 1.3987 <= 4.5 mm` (`68.92%` headroom), `max protrusion underestimate = 1.3987 <= 3.5 mm` (`60.04%` headroom).
  - Runtime margin: `25.567 s` oracle verify time vs `600 s` timeout (`23.5×` margin); no host-load microbenchmarks.
- **Strong Competent Baseline Discrimination (`b-controls/`)**:
  - Audited `control4_strong_baseline_suffix.py` (174 lines): genuinely competent, bug-free classical solver combining robust IRLS bone shift estimation, per-ray shell-aware Huber Gauss-Newton fitting, exact inverse ray-polygon resampling, and iterative spatiotemporal Gaussian inpainting (omitting joint absolute-radius concentric ring separation).
  - Verified against frozen hidden verifier: scores **`0.0`**, failing **12 / 12 hidden regimes** and **6 / 6 pooled SLAs** (Skin `0.3322`, Detail `0.1756`, Target `0.3256`, Mask `0.4553`, Area `0.2620`, Trend `0.2800`).
  - All 5 private wrong controls (`nop`, `standalone_bypass`, `monkeypatch`, `decoupled_naive`, `strong_competent_baseline`) score `0.0`.

## 5. Native Harbor 0.28.0 Receipts Verification — PASS
Inspected Role B's native Harbor 0.28.0 artifacts directly (no redundant `harbor run` needed):
- **Oracle** (`synth/b-verify-jobs/bme-280-medicalphysi-quantification-of-hea-oracle/bme-280-medicalphysi-quantificat__ZCR2HYS`):
  - `verifier/reward.txt` = **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`30 / 30`** cases passed (`0` failed), full 12 regimes × 12 courses (144 courses) + 4 boundary stress cases + integrity/determinism/memory gates, `runtime_sec = 25.567`, `peak_rss_mib = 204.77`.
- **Nop** (`synth/b-verify-jobs/bme-280-medicalphysi-quantification-of-hea-nop/bme-280-medicalphysi-quantificat__PpX6zmD`):
  - `verifier/reward.txt` = **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `1 / 2` cases passed (`integrity_suffix_nonempty` fails cleanly).

## 6. Independent Ground-Truth Spot-Checks Against `CONTRACT.md` — PASS
1. **Metric Parity (`tests/ref_metrics.py` vs `environment/pipeline.py` + `helpers.py` + `get_slopes.py`)**: Executed independent parity verification inside `bmebench-base-physics-robotics:arm64` across regimes `R01`, `R04`, and `R11`. Maximum absolute discrepancy across `(ptv, gaps, delta, trend)` was **`0.0` (exact bit-for-bit match)**. Verified plane trimming (`4..Z-5` for PTV, `|cos theta| > 0.60`; `3..jaw-1` for neck), 8-block mask sector max-min 3D KDTree distances, signed polygon area, and `(0, 0)`-anchored OLS slope match `CONTRACT.md` identically.
2. **Forward Physics (`tests/generator.py` vs `CONTRACT.md`)**: Verified exact 2D ray-polygon intersection (`translate_and_intersect`), star-shapedness check, non-interpenetrating yielding shell (`r_shell_in = max(mask + shell_off, r_scan)`), exact `erfc` Gaussian PSF convolution identity for both tissue step and shell slab, absolute-radius concentric ring periods (`3.2–12.0 mm`), and `(Z in 16..22, A in {64,72,80,88}, |dx|,|dy| <= 2.5 mm)` grid/shift bounds.
3. **Safeguards & Detail Formula (`tests/ref_metrics.py` & `tests/grader.py` vs `CONTRACT.md`)**: Verified `detail = mean(|D - roll(D, 1, axis=2)|)` matches `|D[t,i,j] - D[t,i,(j-1) mod A]|`, `protrusion = max(min(C(R),0) - min(C(Y),0))`, boundary cases `B01..B04` gate only the global pointwise safeguards (`4.5 mm`, `3.5 mm`) without distorting the 12-regime averages, and determinism/statelessness is checked via exact replay of `B01` after `B02..B04`.

---

## Final Verdict
All mandatory gates pass with zero defects (`score = 96 / 100`). Approved as **`ready_for_luna`**.
