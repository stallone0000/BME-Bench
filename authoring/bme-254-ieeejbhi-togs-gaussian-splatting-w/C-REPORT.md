# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 2)

- **Task ID**: `bme-254-ieeejbhi-togs-gaussian-splatting-w` (`T02_BIIP_TECH`, `imaging-gpu` base, CPU-only 2-core container)
- **Verdict**: **`ready_for_luna`**
- **Score**: **`98 / 100`** (`0` defects)
- **Verified Harbor 0.28.0 Receipts**: `oracle = 1.0` (`46/46` checks, `192/192` studies, `106.47 s`, `99.02 MiB` peak RSS, `0` exceptions), `nop = 0.0` (`10/46` checks, `0` exceptions)

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

- **Seed & Paper Artifacts**:
  - `seed_spec.json` confirms `pub_year = 2025` (IEEE JBHI, DOI `10.1109/jbhi.2025.3575613`), `head_sha = 7eae4d54bbee5e5a2d85fd70606f1e0fc9c5f0e1`.
  - `authoring/bme-254-ieeejbhi-togs-gaussian-splatting-w/paper.pdf` exists on disk (`3,199,690` bytes, valid unencrypted 12-page PDF 1.5 verified via `pdfinfo`).
  - `authoring/bme-254-ieeejbhi-togs-gaussian-splatting-w/paper.txt` exists on disk (`60,599` bytes `>= 14,000` chars).
  - `PROVENANCE.md` explicitly maps concrete paper sections and equations (Sections III A Eqs. 1–5, IV A–D Eqs. 6–11, V A–F) to exact upstream repo files (`utils/general_utils.py`, `scene/gaussian_model.py`, `gaussian_renderer/__init__.py`, `submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu`, `utils/loss_utils.py`, `train.py`) and transparently documents all Round 1 and Round 2 synthetic engineering stressors.
- **Official Repo & Critical-Path Integration**:
  - `authoring/bme-254-ieeejbhi-togs-gaussian-splatting-w/upstream-repo/` exists and `git rev-parse HEAD` matches `7eae4d54bbee5e5a2d85fd70606f1e0fc9c5f0e1` exactly.
  - Spot-checked upstream `gaussian_renderer/__init__.py` and `scene/gaussian_model.py` against workspace `environment/gaussian_renderer/__init__.py`, `environment/scene/gaussian_model.py`, and `environment/utils/general_utils.py`: direct CPU NumPy adaptations of quaternion rotation/scaling covariance (`build_rotation`, `build_scaling_rotation`, `get_covariance`), perspective Jacobian projection with `+0.3 px^2` detector variance (`project`), and piecewise-linear temporal opacity offset interpolation (`opacity_at`, `get_opacity`, `get_time_opacity`).
  - Critical execution path `driver.reconstruct -> project -> prepare -> GaussianModel.fit` is enforced by byte-level protection of `driver.py`, `scene/__init__.py`, `utils/`, exact call-order & state-identity tracing in `worker_host.py`, `1e-12` original API parity checks, and independent re-rendering in `verifier_main.py`. Role B confirmed `ctrl2_standalone_bypass` fails (`reward = 0.0`, `13/46` checks).

---

## 2. Day-1 Anonymity, Zero Provenance Leaks & Integrity (PASS)

- **Zero Paper/Repo Leaks**: Recursive case-insensitive grep across `instruction.md`, `task.toml`, `environment/**`, `tests/**`, and `solution/**` found **0** leaks of paper title, authors, venue, DOI, arXiv/bioRxiv ID, or GitHub/GitLab URLs. Required upstream third-party Inria 3DGS copyright/license notices (`LICENSE.md` and file headers; not target paper authors) are properly retained.
- **Zero Local Infrastructure / Mirror Leaks**: Recursive grep across the entire `tasks/bme-254-ieeejbhi-togs-gaussian-splatting-w/` tree found **0** references to local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` & Public Handoff**: `task.toml` sets `author_name = "BME-Bench"`, has no `[verifier.environment]`, and allocates `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`. All `12/12` public files match `PUBLIC-HANDOFF.md` SHA-256 checksums (`sha256sum -c` OK). Both `tests/test.sh` and `solution/solve.sh` are executable (`0755`).

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic Biomedical Inverse-Imaging Problem**: Genuine 4D dynamic rotational cerebral DSA reconstruction requiring coupled nonlinear estimation of per-primitive temporal contrast curves `P (168, 10)`, per-branch transverse lumen multipliers `R (14,)`, absolute detector translations `D (F, 2)`, unobserved per-frame similarity flex `(g_f, h_f)` with slips/saturation, two-bank interleaved opposite-direction 3-tap readout trails `a[f,r]` and recursive temporal persistence `b[f,r]` with abrupt independent mode switches, smooth subtraction backgrounds, and signed streaks.
- **Dockerfile & Offline Determinism**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, enforces 2-thread CPU hygiene (`OMP_WAIT_POLICY=PASSIVE`, `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`), and snapshots untouched reference APIs to `/opt/reference_api/`. Runs 100% offline, deterministically (`repeat_max_diff = 0.0`), at `99.02 MiB` peak RSS (`<= 3072 MiB`).
- **Oracle Cleanliness**: `solution/solve.sh` implements a genuine C++17 sparse conic adjoint (`adjoint.cpp`), 4-stage L-BFGS-B optimization, branchwise variable projection (`passage()`), and SVD coherent residual-front extraction inside `gaussian_renderer.prepare` and `GaussianModel.fit`. Zero `/tests/` references or shortcuts.

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination (PASS)

- **No Algorithm Leaks / No Self-Certifiable Shortcuts**: `CONTRACT.md` specifies the physical forward model, conventions, interfaces, and grading metrics cleanly without prescribing closed-form solver recipes or regularization architectures.
- **Fair Headroom**: Across all 30 continuous SLAs (6 pooled + 24 regime-level ceilings), Role B's verified oracle run achieves **`+20.94%` to `+47.67%`** headroom (all `>= 15%`), with `106.47 s` elapsed time (`5.5x` under the `585 s` internal wall budget and `5.64x` under the `600 s` Harbor timeout).
- **Wrong-Control Suite (`7/7` Failed at `reward = 0.0`)**: Independently verified from `authoring/.../b-controls/v2_controls/out/*/results.json`:
  - `ctrl1_nop`: `reward = 0.0` (`10/46`, `0/192` studies)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`13/46`, `12/192`, early reject `Motion`)
  - `ctrl3_decoupled_no_channel_no_flex`: `reward = 0.0` (`15/46`, `20/192`, early reject `Width`)
  - `ctrl4_archived_r1_winner_no_flex_single_bank` (Round-1 winning strategy): `reward = 0.0` (`15/46`, `31/192`, early reject `Motion`)
  - `ctrl5_strong_competent_no_flex_two_bank_switches`: `reward = 0.0` (`15/46`, `31/192`, early reject `Motion`)
  - `ctrl6_strong_competent_flex_static_ab`: `reward = 0.0` (`15/46`, `80/192`, early reject `Motion`)
  - `ctrl7_ultra_oracle_ablation_static_ab`: `reward = 0.0` (`15/46`, `123/192`, early reject `Motion`)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

All files under `tasks/bme-254-ieeejbhi-togs-gaussian-splatting-w/` have latest mtime `2026-12-31 18:14:30 +0800`, strictly preceding both Harbor trials:

- **Oracle (`bme-254-ieeejbhi-togs-gaussian-s__j2TKaQ2`, finished `18:24:15 +0800`)**:
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `verifier_result = {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `46/46` passed across all 8 families (`F01`–`F08`), `completed_studies = 192/192`, `early_rejected = false`, `elapsed_sec = 106.469`, `peak_rss_mib = 99.02`, `repeat_max_diff = 0.0`, `stdout_bytes = 0`.
- **Nop (`bme-254-ieeejbhi-togs-gaussian-s__TBKqaAn`, finished `18:24:41 +0800`)**:
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `verifier_result = {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `10/46` passed (`36` failed), `completed_studies = 0/192`, `elapsed_sec = 0.506`, `peak_rss_mib = 31.12`.

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Unobserved Similarity Transform & Covariance Pushforward (`phantom_gen.py:889–901` vs `CONTRACT.md:107–120`)**: Verified exact `M_f = [[1+g_f, -h_f], [h_f, 1+g_f]]`, principal point `o = (29.5, 29.5)`, `center = o + M_f(uv - o) + D[f]`, and `cov = M_f(C0 - 0.3 I_2)M_f^T + 0.3 I_2` with Einstein contractions `"fij,fnj->fni"` and `"fij,fnjk,flk->fnil"`, clipped to `|g| <= 0.075`, `|h| <= 0.12`, `D in [-2, 2]^2`. Exact match.
2. **Two-Bank Interleaved Acquisition Channel (`phantom_gen.py:696–733` vs `CONTRACT.md:131–150`)**: Verified bank 0 even rows (`0::2`, `d=+1`, taps `u-1, u-2, u-3` weighted `0.45, 0.33, 0.22`) and bank 1 odd rows (`1::2`, `d=-1`, taps `u+1, u+2, u+3`), zero-padded outside the row, followed by `S_f = (1 - a[f,r]) I_f + a[f,r] T_f` and `Y_f = (1 - b[f,r]) S_f + b[f,r] Y_{f-1}` with `Y_{-1} = 0` and `a, b in [0.02, 0.46]`. Exact match.
3. **Exact Splatting Kernel & Support Bounds (`fast_splat.cpp:17–93` vs `CONTRACT.md:122–128`)**: Verified float64 conic evaluation `q = d^T Sigma^-1 d`, `coverage = alpha * exp(-q/2)` for `q <= 25.0`, ordered transmittance `1 - prod(1 - coverage)`, and Cauchy-Schwarz exact bounding box `sqrt(25 * s_ii) + 1.0`. Exact match.
4. **Grading Cameras, 6 Metric Formulas, 30 Ceilings & Early-Rejection Rule (`phantom_gen.py:29–73,130–148,966–1022` & `verifier_main.py:473–478` vs `CONTRACT.md:163–222`)**: Verified exact 14-view grading camera rows, exact strict inequalities (`scale[:,1] < 0.75` for `Thin`, `P_true < 0.065` for `Quiet`), bitwise agreement of all 30 ceiling constants, and exact early-rejection criterion (`all(regime_sums[rf][m] > 48 * CEILINGS[rf][m])` on the same metric across all 4 regimes with optimistic zero lower bounds). Exact match.
