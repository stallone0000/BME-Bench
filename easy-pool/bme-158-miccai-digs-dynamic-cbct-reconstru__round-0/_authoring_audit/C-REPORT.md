# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-158-miccai-digs-dynamic-cbct-reconstru`

**Verdict**: **`ready_for_luna`**  
**Audit Score**: **96 / 100**  
**Real Defects Found**: **0**

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding Verification

| Check | Status | Verified Evidence |
|---|---|---|
| Publication Year | **PASS** | `pub_year = 2025` (MICCAI 2025, `arXiv:2506.22280v1`, 27 Jun 2025) in `seed_spec.json` |
| `paper.pdf` Validity | **PASS** | Valid 11-page PDF 1.5 (`1,243,879` bytes, verified via `pdfinfo`), matches title & authors |
| `paper.txt` Full Text | **PASS** | `26,649` characters (`>= 14,000` minimum), full extracted text present |
| `PROVENANCE.md` Mapping | **PASS** | Maps Paper Sections 3.1–3.3, 4.1–4.3, 5 and Equations (1)–(11) directly to upstream repo files and task workspace modules |
| `upstream-repo/` Exact SHA | **PASS** | `git rev-parse HEAD` = `575539cdb5b36592a2f1a26dceabebb723b02996` (exact match to `seed_spec.json` & `PROVENANCE.md`) |
| Critical-Path Code Integration | **PASS** | Upstream CUDA C++ extension (`xray_gaussian_rasterization_voxelization`) and `cbct4d` package (`GaussianModel`, `TemporalBSpline`, `render_query`, `dataset_readers`, `cameras`, `graphics_utils`) are compiled natively for `sm_121` CUDA 13.0 and invoked directly on the critical execution path; Role B's `standalone-bypass` control fails (`0.0`, `3/18`, caught by `FFD.forward` probe on all 12 regimes) |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- Full recursive regex audit across `tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/` (`instruction.md`, `task.toml`, `environment/**`, `solution/solve.sh`, `tests/**`):
  - **Zero** paper title (`DIGS`), author names (`Yuliang Huang`, `Imraj Singh`, `Thomas Joyce`, `Kris Thielemans`, `Jamie McClelland`), institutions (`UCL`, `Hawkes`, `Elekta`), venue (`MICCAI`), arXiv/bioRxiv IDs (`2506.22280`), DOIs, or GitHub/GitLab URLs.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Upstream license/header comments in `environment/cuda_ext/` were verified scrubbed of author/institution metadata.
  - `task.toml` specifies `author_name = "BME-Bench"` and contains **no** `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Biomedical Engineering Computation**: Executes genuine GPU-accelerated 4D dynamic Cone-Beam CT reconstruction via differentiable CUDA X-ray Gaussian splatting (`GaussianRasterizer` with analytical `deformJacobians` transport $\boldsymbol{\Sigma}_t = \mathbf{K}\boldsymbol{\Sigma}_0\mathbf{K}^T$ and `GaussianVoxelizer`), 64-point 3D cubic B-spline Free-Form Deformation (`cbct4d.ffd.FFD`), 1D cubic B-spline temporal basis (`TemporalBSpline`), cone-beam geometry with displaced half-fan detector offsets (`offDetector`), and Beer-Lambert quantum Poisson + electronic noise modeling across 12 clinical thoracic/upper-abdominal motion regimes. Not a toy stdin/stdout puzzle or black-box ML wrapper.
- **Container & Offline Runtime**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user intact for Harbor 0.28.0, installs `libglm-dev` headers at build time, and compiles `xray_gaussian_rasterization_voxelization` offline from local sources with `TORCH_CUDA_ARCH_LIST="12.1"`.
  - `environment/docker-compose.yaml` properly reserves 1 NVIDIA GPU.
  - Runtime execution is 100% offline deterministic (`solution/solve.sh` and `tests/` make zero network calls).
  - Memory budget verified well within limits: peak subprocess RSS `2.177 GiB` + eval peak GPU VRAM `0.567 GiB` = `2.744 GiB <= 3.0 GiB` (VRAM `<= 2.0 GiB`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **No Recipe Leakage / Anti-Shortcut**: `CONTRACT.md` specifies exact physical coordinates, mathematical FFD/Jacobian definitions, API signatures, output schema, hard invariants, and dual-lock thresholds without leaking the solver optimization recipe (despiking, FBP seeding, coarse-to-fine multi-stage optimization, Jacobian barrier, adaptive splitting/pruning).
- **Solution Integrity**: Audited `solution/solve.sh` line by line — strictly implements `/workspace/cbct4d/ffd.py` and `/workspace/cbct4d/reconstruct.py` with zero `/tests/` references or shortcuts.
- **Wrong-Control Discrimination** (verified from `B-REPORT.md` and `authoring/.../b-controls/results/*/results.json`):
  - `nop`: **0.0** (`0/18`, failed 9/9 families)
  - `standalone-bypass`: **0.0** (`3/18`, failed 8/9 families; caught by `FFD.forward` anti-bypass probe)
  - `static-decoupled`: **0.0** (`5/18`, failed 7/9 families)
  - `strong-competent-baseline`: **0.0** (`12/18`, genuinely competent FBP-seeded CUDA 4D-GS + FFD + `TemporalBSpline` rank-1 solver failing **5/9 families**: `biomech_shear_compression`, `geometry_halffan_shortscan`, `sparse_nonuniform_acquisition`, `lowdose_defective_detector`, `pooled_clinical_sla` — failing all 6 pooled SLAs and diffeomorphic safety on `R07`)
- **Oracle Headroom**:
  - Pooled means: **+28.8% to +39.1%** headroom across all 6 continuous metrics (`>= 15%` required).
  - Per-regime worst cases: **+26.3% to +53.5%** headroom across all 6 metrics.
  - Verifier runtime: `204.96 s` vs `900.0 s` timeout (`4.39x` headroom).

---

## 5. Native Harbor 0.28.0 Receipts Verification (No Redundant Re-Run)

Directly inspected Role B's native Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-158-miccai-digs-dynamic-cbct-reconstru-oracle`, trial `bme-158-miccai-digs-dynamic-cbct__t4WrfT7`)**:
  - `verifier/reward.txt` = `1.0`
  - `result.json` (job & trial): `exception_info: null`, `n_errors: 0`
  - `verifier/results.json`: `18/18` passed across all 9 families (`total_elapsed_sec = 204.96`)
- **Nop (`bme-158-miccai-digs-dynamic-cbct-reconstru-nop`, trial `bme-158-miccai-digs-dynamic-cbct__nYwQWfz`)**:
  - `verifier/reward.txt` = `0.0`
  - `result.json` (job & trial): `exception_info: null`, `n_errors: 0`
  - `verifier/results.json`: `0/18` passed across all 9 families (`total_elapsed_sec = 45.84`)

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Exact 64-Point Cubic B-Spline & Clamping (`verify_suite.py::_ref_cubic_bspline_np` vs `CONTRACT.md` Sec. 3.1)**:
   - Verified `grid_dim = ceil(nv/sp) + 3`, `origin_min = offOrigin - 0.5*nv*dv`, `h = sp*dv`, clamping to `[1.0, G_a - 2.0 - 1e-5]`, zero boundary derivative on clamped axes, and analytical Jacobian `K = I + du/dx` match `CONTRACT.md` identically.
2. **ROI Masks, 3D Moving DSSIM & Dual-Lock Thresholds (`phantom_gen.py` & `verify_suite.py` vs `CONTRACT.md` Sec. 5.1–5.2)**:
   - Verified `omega_fov` (`x^2 + y^2 <= 0.82^2`), `omega_mov` (`ref_vol > 0.002` and `max_disp > 0.035`), 8 evenly spaced `t_eval`, 6 held-out views, axial $5\times 5$ local SSIM with $L = \max_{\Omega_{\text{mov}}} \phi^{\text{gt}}_t$, diffeomorphic safety bounds (`det K in [0.30, 2.50]`, `0.0%` folded), zero-temporal-mean gauge (`<= 0.25 mm`), analytical Jacobian FD check (`<= 5e-3`), and all 12 pooled/worst-case thresholds match `CONTRACT.md` verbatim.
3. **Permutation-Invariant Determinism Check (`verify_suite.py::run_family8_determinism_edges_resources`)**:
   - Verified that determinism checks physical equivalence (reconstructed 3D volume RMSE `<= 0.65`, displacement diff `<= 0.008`, `|det K|` diff `<= 0.012`) rather than brittle bitwise Gaussian-array equality, fairly accommodating CUDA `atomicAdd` floating-point non-determinism (oracle achieved `vol_diff_e3 = 0.1545`, `mean_disp_diff = 0.00228`, `mean_jac_det_diff = 0.00808`).
