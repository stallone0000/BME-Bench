# Role C Independent Audit Report — `bme-254-ieeejbhi-togs-gaussian-splatting-w`

- **Task ID**: `bme-254-ieeejbhi-togs-gaussian-splatting-w`
- **Theme / Stack**: `T02_BIIP_TECH` / `imaging-gpu` (CPU execution: `gpus = 0`, 2 CPU cores, `bmebench-base-imaging-gpu:arm64`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding Audit — **PASS**

- **Seed metadata (`seed_spec.json`)**:
  - Publication year: `2025` (`in (2025, 2026)` — verified).
  - Venue / DOI: IEEE JBHI, `10.1109/jbhi.2025.3575613`.
  - Upstream repository: `https://github.com/hustvl/togs`, pinned `head_sha = 7eae4d54bbee5e5a2d85fd70606f1e0fc9c5f0e1`.
- **On-disk primary sources**:
  - `authoring/bme-254-ieeejbhi-togs-gaussian-splatting-w/paper.txt`: exists (`60,599` bytes, well above the `14,000`-char minimum).
  - `authoring/bme-254-ieeejbhi-togs-gaussian-splatting-w/paper.pdf`: exists and verified via `pdfinfo` as a valid 12-page PDF 1.5 document (`3,199,690` bytes).
  - `authoring/bme-254-ieeejbhi-togs-gaussian-splatting-w/upstream-repo/`: exists and `git rev-parse HEAD` matches `7eae4d54bbee5e5a2d85fd70606f1e0fc9c5f0e1` verbatim.
- **Provenance mapping (`PROVENANCE.md`)**:
  - Maps Paper Sections III.A (Eqs. 1–5), IV.A–D (Eqs. 6–11), V.A–F, VI–VII directly to concrete upstream files (`utils/general_utils.py`, `scene/gaussian_model.py`, `gaussian_renderer/__init__.py`, `submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu`, `utils/loss_utils.py`, `train.py`, `processing_data/get_json.py`).
- **Substantive upstream source-code integration on critical execution path**:
  - `environment/utils/general_utils.py`: direct float64 NumPy port of upstream `build_rotation` and `build_scaling_rotation`.
  - `environment/scene/gaussian_model.py`: direct port of upstream `GaussianModel` (`setup_functions`, `build_covariance_from_scaling_rotation`, `get_xyz`, `get_opacity`, `get_time_opacity`, `get_covariance`) extended with `fit(self, state)`.
  - `environment/gaussian_renderer/__init__.py`: direct port of upstream temporal opacity linear interpolation (`opacity_at` from `render()` lines 65–88, generalized to variable knot count with exact endpoints) plus anisotropic pinhole covariance projection (`project`) and `prepare(scan, uv, axial, radial)`.
  - `driver.py` executes `GaussianModel(scan)` → `prepare(scan, *project(...))` → `model.fit(state)`. Role B's `ctrl2_bypass` proved standalone bypass gets `0.0` (failing `required_files_modified`, `protected_files_unchanged`, `call_chain_anti_bypass`, and accuracy).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**

- Full recursive regex scan across all 18 files in `tasks/bme-254-ieeejbhi-togs-gaussian-splatting-w/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **Zero** target paper title, author names, venue (`IEEE JBHI`), DOI (`10.1109/jbhi.2025.3575613`), arXiv/bioRxiv ID (`2403.19586`), or GitHub/GitLab URLs (`github.com/hustvl/togs`).
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Third-party upstream Inria 3D Gaussian Splatting (2023) `LICENSE.md` and copyright headers are properly retained for license compliance (not target-paper authors, as recorded in `PROVENANCE.md`).
  - No task-root `README.md`.
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T02_BIIP_TECH"`.
  - No `[verifier.environment]` section.
  - Resources: `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit — **PASS**

- **Domain authenticity**: Authentic 4D sparse-view rotational digital subtraction angiography (DSA) inverse reconstruction built directly on 3D/4D Gaussian Splatting primitives: anisotropic 3D→2D pinhole covariance projection with split axial/radial terms, piecewise-linear temporal opacity offset interpolation, exact front-to-back unit-emissivity transmittance compositing (`q <= 25`), and coupled estimation of bolus contrast dynamics (`P`), per-branch vessel lumen width ratios (`R`), per-frame detector translation shifts (`D`), and residual subtraction nuisance fields/streaks. Not an offline JSONL puzzle and not a generic ML wrapper.
- **Container & resource budget**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and snapshots untouched reference APIs to `/opt/reference_api`.
  - CPU-only execution (`gpus = 0`), peak RSS `79.61 MiB` (`<= 3072 MiB` budget), total verifier runtime `27.013 s` (`22.2×` headroom under `600 s`), `stdout_bytes = 0`, 100% offline and bit-exact deterministic (`max_diff = 0.0` on repeat study after 120 studies).
- **Oracle cleanliness (`solution/solve.sh`)**:
  - Cleanly writes `/workspace/adjoint.cpp` and extends `gaussian_renderer/__init__.py` and `scene/gaussian_model.py` using an exact C++ adjoint, 11×11 bilinear background model, pseudo-Huber continuation, L-BFGS-B, and branchwise hemodynamic variable projection. Does not read `/tests/`, cheat, or emit stdout.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit — **PASS**

- **No shortcut / no recipe leak**: Nonlinear coupled 4D sparse-view tomographic inverse problem with unknown lumen widths, abrupt detector jumps, overlapping bifurcations, smooth residual backgrounds, and signed streak artifacts; not self-fuzzable or trivially KKT-certifiable. `CONTRACT.md` defines physics, interfaces, and grading metrics cleanly without leaking any optimization or regularization recipe.
- **100% fairness**: Every tested constraint, array dtype/shape/inclusive bound, camera/projection/compositing formula, 14-view held-out grading trajectory, 6-metric formula, and pooled/per-regime limit (including `F < 18` vs `F >= 18`) is explicitly specified in `instruction.md` + `environment/CONTRACT.md`.
- **Oracle headroom (`>= 15%` required on all continuous metrics)**:
  - Pooled SLA headrooms: `view_err +26.21%`, `thin_err +16.22%`, `diff_err +15.73%`, `width_err +31.05%`, `shift_err +19.95%`, `spurious_err +15.83%`.
  - Per-regime headrooms across all 12 regimes × 6 metrics (72 checks): minimum headroom is `+23.03%` (`R12_sparse_views_17_combined_stress_thin_err`).
- **Wrong-control discrimination (`authoring/.../b-controls/`)**:
  - `ctrl1_nop`: `reward = 0.0` (`4/8` passed, aborted at smoke).
  - `ctrl2_bypass`: `reward = 0.0` (`18/86` passed; fails `required_files_modified`, `protected_files_unchanged`, `call_chain_anti_bypass`, 5/6 pooled axes, 12/12 regimes).
  - `ctrl3_decoupled`: `reward = 0.0` (`8/86` passed; fails 6/6 pooled axes, 12/12 regimes).
  - `ctrl4_strong_baseline` (genuinely competent joint nonlinear L-BFGS-B solver with exact C++ adjoint, 9×9 bilinear background, pseudo-Huber continuation, and spatial/temporal Tikhonov regularization): `reward = 0.0` (`57/86` passed; passes `width_err` at `+30.45%` and `shift_err` at `+15.16%`, yet fails 4/6 pooled axes [`view_err`, `thin_err`, `diff_err`, `spurious_err`] and `12/12` hidden regimes).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check — **PASS**

- **Receipt integrity & timestamp check**:
  - Latest task file mtime: `2026-12-31 14:30:28 +0800` (`06:30:28 UTC`).
  - Harbor `oracle` trial (`bme-254-ieeejbhi-togs-gaussian-s__3dbYaqz`): ran `06:31:50Z–06:32:33Z`, `task_checksum = 2b1b31c37acfeb9e784ad21d30e9a7ad6724db4a14e98c59b0b69483a81119ba`, `exception_info = null`, `reward_valid = true`, `verifier/reward.txt = 1.0`, `verifier/results.json`: `86/86` checks passed across all 15 families (`runtime_sec = 27.013`, `peak_rss_mb = 79.61`, `stdout_bytes = 0`).
  - Harbor `nop` trial (`bme-254-ieeejbhi-togs-gaussian-s__4bMvyMx`): ran `06:32:37Z–06:32:53Z`, identical `task_checksum`, `exception_info = null`, `reward_valid = true`, `verifier/reward.txt = 0.0`, `verifier/results.json`: `4/8` passed (`4` failed).
- **Direct ground-truth spot-checks (`tests/` vs `CONTRACT.md`)**:
  1. **Forward compositing & covariance (`tests/render_core.cpp` + `FastRenderer.render`)**: Verified exact `Sigma = axial + R[b]^2 * radial`, `h = (col - (u + dx), row - (v + dy))`, quadratic form `q = (s11*hx^2 - 2*s01*hx*hy + s00*hy^2) / det`, conservative bounding box `5*sqrt(s00)+1e-6` / `5*sqrt(s11)+1e-6`, `q <= 25.0` cutoff, front-to-back input-order transmittance `1 - prod(1 - alpha_i * exp(-q/2))`, and rendering through untouched `/opt/reference_api`. Exact match to `CONTRACT.md`.
  2. **14-view grading trajectory (`tests/phantom_gen.py:grading_cameras`)**: Verified `t = (j + 0.5) / 14` (`j = 0..13`), `a = 2.3 - 4.6*t`, `b = 0.24*cos(7*t)`, exact 4×4 camera matrix rows with `z_dist = 150`, `f = 150`, rendered at zero detector shift (`zero_D`). Exact match to `CONTRACT.md`.
  3. **All 6 error metrics & limits (`tests/verifier.py:_compute_study_metrics`, `POOLED_LIMITS`, `REGIME_LIMITS_GE18`, `REGIME_LIMITS_LT18`)**: Verified exact relative-L2 definitions (`view_err`, `thin_err` for `scale[:, 1] < 0.75`, `diff_err` on `P[:, 1:] - P[:, :-1]`), `width_err = sqrt(sum((R_pred-R_true)^2)/B)`, `shift_err = sqrt(sum((D_pred-D_true)^2)/F)` (summed over both coordinates, divided by `F`), `spurious_err = sqrt(mean(max(P_pred - P_true, 0)^2))` on `P_true < 0.02`, and exact threshold constants including `F < 18` (`R08`, `R12`) geometric caps (`0.0516`, `0.092`). Exact match to `CONTRACT.md`.
  4. **Protocol & determinism guards (`tests/worker.py`, `tests/verifier.py`)**: Verified OS-level FD 1 stdout capture, pre/post input array immutability checks, inclusive bound checks with zero numerical grace, `/opt/reference_api` fidelity check (`rtol=1e-12, atol=1e-12`), call-chain spy (`project=1, prepare=1, fit=1`), and post-suite repeat determinism check (`max_diff = 0.0 <= 1e-9`).

---

## 6. Conclusion

Zero defects found across paper/repo grounding, anonymity, real-BME-systems authenticity, fairness, baseline discrimination, and native Harbor 0.28.0 verification receipts. Approved as **`ready_for_luna`** with score **96 / 100**.
