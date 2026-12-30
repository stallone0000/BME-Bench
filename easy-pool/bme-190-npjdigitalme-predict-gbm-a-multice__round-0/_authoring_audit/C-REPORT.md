# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-190-npjdigitalme-predict-gbm-a-multice`

**Verdict**: `ready_for_luna`
**Audit Score**: `96 / 100`
**Real Defects**: `0`

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)
- **Metadata (`seed_spec.json`)**: `pub_year = 2026`, venue `npj Digital Medicine`, DOI `10.1038/s41746-026-03194-0`, `paper_url = https://arxiv.org/pdf/2509.13360.pdf`, `repo_url = https://github.com/brainlesion/predictgbm`, `head_sha = e845f0f70563339743600a264725391673761d39`.
- **Full-Text Paper Assets**:
  - `authoring/bme-190-npjdigitalme-predict-gbm-a-multice/paper.txt`: exists on disk, **80,647 bytes** (`>= 14,000` chars), matches arXiv:2509.13360v2 full text.
  - `authoring/bme-190-npjdigitalme-predict-gbm-a-multice/paper.pdf`: exists on disk, valid PDF 1.7 (**17 pages**, 4.94 MB, verified via `pdfinfo`).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/figure/equation-to-source mapping covering §2 (Fig. 2, Table 1, Fig. 5), §3, and §4 (Fig. 6, Image preprocessing, Radiation plans, Recurrence definitions & `Coverage = TP/(TP+FN)`) mapped to `predict_gbm/pipeline.py`, `preprocessing/norm_ss_coregistration.py`, `preprocessing/dirac.py`, `evaluation/evaluate.py`, `evaluation/metrics.py`, and `utils/utils.py`.
- **Official Upstream Repo & Critical-Path Integration**:
  - `authoring/.../upstream-repo/` exists with exact `git rev-parse HEAD == e845f0f70563339743600a264725391673761d39`.
  - Verified directly via `diff -u` that `environment/evaluation/evaluate.py` (`create_standard_plan`, `topk_plan`, `generate_distance_fade_mask`, `evaluate_tumor_model`), `environment/evaluation/metrics.py` (`is_binary_array`, `recurrence_coverage`), `environment/preprocessing/norm_ss_coregistration.py` (`affine_pre_to_post_mm`, `register_recurrence`), and `environment/pipeline.py` are substantively adapted from upstream on the critical execution path, with upstream Apache 2.0 `environment/LICENCE` preserved intact.
  - Role B verified `ctrl2_bypass == 0.0` via module-global call interception across all 5 contracted functions.

## 2. Day-1 Anonymity & Zero Provenance / Infra Leaks (PASS)
- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**: Regex scan for paper title, all 11 author surnames, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, and generic `http(s)://` returned **zero leaks** (only standard Apache 2.0 license URLs inside `environment/LICENCE`).
- **Full task directory (`tasks/bme-190-npjdigitalme-predict-gbm-a-multice/**`)**: Regex scan for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **zero matches**.
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]` block.

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Authentic Biomedical Engineering System**: Genuine coupled two-stage longitudinal neuro-oncology radiotherapy target audit pipeline:
  1. Bidirectional inverse-consistent diffeomorphic 3D bimodal (T1c/T2) nonlinear registration across surgical resection cavity collapse, affine misalignment, receive-coil bias, intensity drift, ghosting, slice attenuation, and noise.
  2. Physical-space anisotropic 3D radiotherapy target generation (15 mm Euclidean CTV margin, equal-volume iso-volumetric top-K infiltration risk target with full-grid distance-fade fallback and deterministic tie-breaking) and fractional subvoxel recurrence coverage quantification.
- **Container & Runtime Hygiene (`environment/Dockerfile`)**: Uses authorized `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets deterministic 2-thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), runs 100% offline on CPU within `<= 3 GiB` RAM (oracle peak RSS = **163.6 MiB**).
- **Oracle Solution Audit (`solution/solve.sh`, `solution/refine.py`, `solution/interp.cpp`)**: Compiles a clean C++17 cubic B-spline interpolator/gradient library (`interp.so`), runs a 2-stage spectral DCT L-BFGS-B joint displacement + receive-gain optimization with Pseudo-Huber loss and fixed-point trilinear inversion, and fixes anisotropic `sampling=spacing` in `evaluation/evaluate.py`. Zero cheating, zero `/tests/` access, zero hardcoded values.

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)
- **Anti-Shortcut**: Non-convex 3D multimodal deformable registration + anisotropic clinical target planning; neither a tiny exact-output puzzle nor a self-certifiable convex KKT problem. `CONTRACT.md` specifies acquisition physics and evaluation geometry without leaking closed-form solver recipes.
- **100% Fairness & Headroom**: Every tested requirement, physical coordinate convention, formula, tie-breaker, safeguard, and SLA limit is explicitly specified in `instruction.md` + `environment/CONTRACT.md`. Verified directly from oracle `verifier/results.json`: all 52 continuous SLAs (4 pooled + 48 per-regime) pass with **>= 16.55% headroom** (minimum: `R12_high_noise_compound_stress_log_vol` at 16.55%; pooled headrooms: 28.5%, 23.0%, 19.2%, 22.2%). No flaky host-load microbenchmarks (41.06 s vs 600 s timeout).
- **Strong Baseline Failure Verified (`b-controls/`)**: Inspected Role B's control implementations and output receipts:
  - `ctrl1_nop`: `0.0` (15/144)
  - `ctrl2_bypass`: `0.0` (13/140)
  - `ctrl3_decoupled`: `0.0` (67/144)
  - `ctrl4_strong_demons` (exact planning + 2-ch Gauss-Newton affine + multi-scale active Demons + exact trilinear inverse): `0.0` (82/144; fails 48/48 per-regime SLAs)
  - `ctrl4b_strong_lbfgs_ffd` (exact planning + PyTorch multi-res 3D FFD + joint gain + Huber + L-BFGS + exact trilinear inverse): `0.0` (88/144; fails 45/48 per-regime SLAs)

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check (PASS)
- **Harbor Oracle Receipt (`synth/b-verify-jobs/bme-190-npjdigitalme-predict-gbm-a-multice-oracle`)**:
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `n_errors: 0`.
  - `verifier/results.json` confirms full hidden-suite execution: **144/144 passed** across all 8 verification families in **41.061 s**, peak RSS **163.6 MiB**.
- **Harbor Nop Receipt (`synth/b-verify-jobs/bme-190-npjdigitalme-predict-gbm-a-multice-nop`)**:
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, `n_errors: 0`.
  - `verifier/results.json` confirms **15/144 passed** (129 failed) in **23.348 s**.
- **Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)**:
  1. *Jacobian determinant (`b_metrics.py::jacobian_det`)*: Centred interior differences divided by `2 * spacing[b]` and first-order one-sided differences at faces `0` and `-1`, `M[..., a, b] = du_a / dx_b + delta_ab`, evaluated at all voxels including exterior against `[0.30, 2.85]`. Exact match to `CONTRACT.md`.
  2. *Bidirectional physical round-trip RMS (`b_metrics.py::round_trip_rms`, `trilinear_sample_vector`)*: `f(x) + g(x + f(x))` on `brain` and `g(y) + f(y + g(y))` on `post[0] > 0`, componentwise float64 trilinear sampling with `mode="nearest"` clamping, squared Euclidean norm (no `/3`), equally weighted average of the two within-mask MSEs. Exact match to `CONTRACT.md`.
  3. *Plan 1 distance-fade fallback & tie-breaking (`b_metrics.py::reference_plans`, `b_phantom_gen.py::U2`)*: Full-grid `D = max(d)` computed over entire grid (not restricted to `brain`), `float32(1 - d/D)`, `fade[pos_mask] = 1.0`, `np.argsort(rank_cand, kind="stable")[-K:]` over ascending C-order `candidates = np.flatnonzero(brain)` so ties strictly favor larger C-order flat index. Exact match to `CONTRACT.md`.
  4. *Integrity SHA-256 hashes (`b_grader.py`)*: All 4 immutable file hashes (`pipeline.py`, `evaluation/metrics.py`, both `__init__.py`) and both starter modifiable file hashes verified bit-for-bit against `tasks/.../environment/`.

## 6. Score Breakdown
- Paper & official upstream repo grounding + authenticity: **25/25**
- Anonymity & infrastructure cleanliness: **20/20**
- Contract fairness, mathematical precision & headroom: **20/20**
- Hidden verifier discrimination & strong baseline coverage: **18/20** (minor note: oracle runtime is very fast at 41 s; strong baselines fail cleanly across nearly all regimes)
- Harbor 0.28.0 receipts & runtime hygiene: **13/15** (no issues; `paper.pdf` `file` heuristic prints 9 pages due to incremental XRef though `pdfinfo` confirms all 17 pages valid)
- **Total**: **96 / 100** → **APPROVED (`ready_for_luna`)**
